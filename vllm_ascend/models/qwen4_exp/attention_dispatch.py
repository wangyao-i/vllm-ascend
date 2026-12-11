# SPDX-License-Identifier: Apache-2.0
"""Request dispatch for Qwen4Exp: bounded FIA prefill and GBSA fallback."""

import os
from dataclasses import dataclass

import torch

from .fia import prepare_qsa_fia_paged_kv, qsa_fia_attention
from .gbsa import qsa_gbsa_attention

QSA_FIA_MAX_LOGICAL_KV_LENGTH = 24 * 1024


@dataclass(frozen=True)
class QSARequest:
    request_index: int
    query_start: int
    query_end: int
    kv_length: int
    is_prefill: bool
    force_native_prefill: bool = False

    @property
    def use_paged_kv(self) -> bool:
        return self.kv_length != self.query_end - self.query_start

    @property
    def use_fia(self) -> bool:
        """Whether this Prefill chunk starts below the FIA KV limit."""
        return self.fia_query_end > self.query_start

    @property
    def fia_query_end(self) -> int:
        """Keep a chunk crossing 24K on FIA; switch subsequent chunks."""
        if not self.is_prefill or self.force_native_prefill:
            return self.query_start
        query_length = self.query_end - self.query_start
        # Scheduler seq_lens already includes the current query chunk.
        total_logical_kv_length = self.kv_length
        fits_fia_limit = total_logical_kv_length <= QSA_FIA_MAX_LOGICAL_KV_LENGTH
        crosses_fia_limit = (
            total_logical_kv_length > QSA_FIA_MAX_LOGICAL_KV_LENGTH
            and total_logical_kv_length - query_length < QSA_FIA_MAX_LOGICAL_KV_LENGTH
        )
        if fits_fia_limit or crosses_fia_limit:
            return self.query_end
        return self.query_start

    @property
    def gbsa_query_start(self) -> int:
        """First row routed to GBSA; Decode starts at the request boundary."""
        return self.fia_query_end


@dataclass(frozen=True)
class QSARequestPlan:
    """Precomputed operator routing shared by every QSA layer in one step."""

    requests: tuple[QSARequest, ...]
    fia_requests: tuple[QSARequest, ...]
    gbsa_spans: tuple[tuple[int, int], ...]

    def __getitem__(self, index: int) -> QSARequest:
        return self.requests[index]

    def __iter__(self):
        return iter(self.requests)

    def __len__(self) -> int:
        return len(self.requests)


def build_qsa_request_plan(
    query_start_loc_cpu: torch.Tensor,
    seq_lens_cpu: torch.Tensor,
    num_actual_tokens: int,
    is_prefilling_cpu: torch.Tensor,
) -> QSARequestPlan:
    """Classify mixed-batch rows once for reuse by every QSA layer."""
    if any(t.device.type != "cpu" for t in (query_start_loc_cpu, seq_lens_cpu, is_prefilling_cpu)):
        raise ValueError("QSA dispatch requires scheduler CPU metadata")
    force_native_prefill = os.environ.get("VLLM_ASCEND_QSA_A6_GBSA_FORCE_PREFILL") == "1"
    starts = query_start_loc_cpu.tolist()
    lengths = seq_lens_cpu.tolist()
    phases = is_prefilling_cpu.tolist()
    if len(lengths) < len(starts) - 1 or len(phases) < len(starts) - 1:
        raise ValueError("QSA phase and KV metadata must cover every request")
    requests: list[QSARequest] = []
    for request_index, (start, end) in enumerate(zip(starts, starts[1:])):
        start = min(max(start, 0), num_actual_tokens)
        end = min(max(end, start), num_actual_tokens)
        if end > start:
            requests.append(
                QSARequest(
                    request_index,
                    start,
                    end,
                    int(lengths[request_index]),
                    bool(phases[request_index]),
                    force_native_prefill,
                )
            )
    requests_tuple = tuple(requests)
    fia_requests = tuple(request for request in requests_tuple if request.use_fia)
    gbsa_spans: list[tuple[int, int]] = []
    for request in requests_tuple:
        start = request.gbsa_query_start
        if start >= request.query_end:
            continue
        if gbsa_spans and gbsa_spans[-1][1] == start:
            gbsa_spans[-1] = (gbsa_spans[-1][0], request.query_end)
        else:
            gbsa_spans.append((start, request.query_end))
    return QSARequestPlan(requests_tuple, fia_requests, tuple(gbsa_spans))


def dispatch_qsa_attention(
    query: torch.Tensor,
    key: torch.Tensor | None,
    value: torch.Tensor | None,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    compact_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    logical_positions: torch.Tensor,
    seq_lens: torch.Tensor,
    output: torch.Tensor,
    request_plan: QSARequestPlan | None,
) -> torch.Tensor:
    # None is the decode-only metadata sentinel, including graph capture.
    # This branch contains no host length decisions or FIA launches; device KV
    # lengths, positions and page tables may change between graph replays.
    if request_plan is None:
        return qsa_gbsa_attention(
            query,
            key_cache,
            value_cache,
            compact_indices,
            block_table,
            token_to_req,
            logical_positions,
            seq_lens,
            output,
        )

    for request in request_plan.fia_requests:
        rows = slice(request.query_start, request.fia_query_end)
        fia_kv_length = request.kv_length
        visible_lens = torch.minimum(
            logical_positions[rows].add(1).clamp_min(0),
            seq_lens[request.request_index].clamp_max(fia_kv_length),
        )
        # Callers whose ABI does not carry the freshly projected K/V pass None;
        # the rows were already stored, so gather them from the paged cache.
        if request.use_paged_kv or key is None or value is None:
            keys, values, table, _ = prepare_qsa_fia_paged_kv(
                key_cache,
                value_cache,
                block_table[request.request_index : request.request_index + 1],
                fia_kv_length,
            )
        else:
            keys, values, table = key[rows], value[rows], None
        qsa_fia_attention(
            query[rows],
            keys,
            values,
            compact_indices[rows],
            visible_lens,
            fia_kv_length,
            output[rows],
            block_table=table,
        )

    # Every Decode row and each Prefill chunk starting at/above the logical-KV
    # limit uses GBSA. Coalesce consecutive rows without gathering/copying K/V or
    # changing the original request IDs used to address block tables and lengths.
    gbsa_attention = qsa_gbsa_attention
    if request_plan.gbsa_spans and os.environ.get("VLLM_ASCEND_QSA_A6_GBSA") == "1":
        from vllm.logger import logger

        from vllm_ascend.ops.triton.qwen4_exp.gbsa_a6 import qsa_a6_gbsa

        logger.info_once("QSA Prefill uses the A6 Triton GBSA backend for GBSA spans.")
        gbsa_attention = qsa_a6_gbsa
    native_prefill = (
        os.environ.get("VLLM_ASCEND_QSA_A6_GBSA_NATIVE") == "1"
        or os.environ.get("VLLM_ASCEND_QSA_A6_GBSA_FORCE_PREFILL") == "1"
    )
    native_decode = os.environ.get("VLLM_ASCEND_QSA_A6_GBSA_NATIVE_DECODE") == "1"
    if native_prefill or native_decode:
        from vllm.logger import logger

        from vllm_ascend import envs

        from .gbsa_a6_native import eligible, run_native, run_native_decode, timed_gbsa
        from .selected_decode import selected_decode

        for request in request_plan.requests:
            start, end = request.gbsa_query_start, request.query_end
            if start >= end:
                continue
            rows = slice(start, end)
            table = block_table[request.request_index]
            native_args = (query[rows], key_cache, value_cache, compact_indices[rows], table, output[rows])
            if native_prefill and request.is_prefill and eligible(*native_args):
                if request.force_native_prefill:
                    logger.info_once("QSA Prefill uses forced Ascend C GBSA from the first chunk.")
                timed_gbsa(
                    "ascendc",
                    end - start,
                    request.kv_length,
                    run_native,
                    *native_args[:-1],
                    request.kv_length,
                    native_args[-1],
                )
                continue
            if request.is_prefill and request.force_native_prefill:
                layout = tuple((tuple(t.shape), t.stride(), str(t.dtype)) for t in native_args)
                raise ValueError(f"Forced Ascend C GBSA Prefill received unsupported layout {layout}")
            if native_prefill and request.is_prefill:
                logger.warning_once(
                    "Ascend C A6 GBSA skipped for Prefill tensor layout %s",
                    tuple((tuple(t.shape), t.stride(), str(t.dtype)) for t in native_args),
                )
            fallback = (
                query[rows],
                key_cache,
                value_cache,
                compact_indices[rows],
                block_table,
                token_to_req[rows],
                logical_positions[rows],
                seq_lens,
                output[rows],
            )
            if native_decode and not request.is_prefill:
                run_native_decode(*fallback)
            elif not request.is_prefill and envs.VLLM_ASCEND_QSA_GATHER_DECODE:
                logger.info_once("QSA mixed-batch decode uses gathered selected-token GQA.")
                selected_decode(*fallback)
            else:
                timed_gbsa("fallback", end - start, request.kv_length, gbsa_attention, *fallback)
        return output

    for start, end in request_plan.gbsa_spans:
        rows = slice(start, end)
        args = (
            query[rows],
            key_cache,
            value_cache,
            compact_indices[rows],
            block_table,
            token_to_req[rows],
            logical_positions[rows],
            seq_lens,
            output[rows],
        )
        if os.environ.get("VLLM_ASCEND_QSA_GBSA_TIMING_FILE"):
            from .gbsa_a6_native import timed_gbsa

            timed_gbsa(
                "triton" if gbsa_attention is not qsa_gbsa_attention else "default",
                end - start,
                None,
                gbsa_attention,
                *args,
            )
        else:
            gbsa_attention(*args)
    return output
