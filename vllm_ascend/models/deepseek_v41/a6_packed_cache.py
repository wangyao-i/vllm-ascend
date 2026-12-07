"""A6 fp8 packed cache ops (608 B/token, PA_BBND).

Per-token layout proven on A6 (d0, 2026-12-02):
    [rope(64 bf16 = 128 B) | nope(448 fp8) | scale(7 bf16 = 14 B) | pad(18 B)]

Validated end to end: ``kv_compress_epilog(quant_mode="fp8_bf16", group=64)``
writes the page and ``mixed_quant_sparse_flash_mla_fp8`` reads it back; with the
sink suppressed the op returns V bit-for-bit (ratio 1.0000).

Enabled only for an fp8 ``--kv-cache-dtype`` so the A5 packed path and the A6 bf16 path
stay untouched by default.
"""

from __future__ import annotations

import torch

from vllm_ascend import envs
from vllm_ascend.models.deepseek_v41.mixed_quant_attention import (
    MixedQuantPackedCacheOps,
)

_ROPE_HEAD_DIM = int(envs.V41_ROPE_HEAD_DIM)  # DSv4 家族 qk_rope_head_dim，默认 64


def _page_view_fp8(t: torch.Tensor | None) -> torch.Tensor | None:
    """608 字节页按位重解释成 FP8_E4M3FN（交付包算子要求 oriKv/cmpKv 为 fp8，见 EZ1009 支持表）。"""
    if t is not None and t.dtype in (torch.uint8, torch.int8):
        return t.view(torch.float8_e4m3fn)
    return t


def _sparse_indices_3d(t: torch.Tensor | None) -> torch.Tensor | None:
    """SMLA 的 sparse indices 必须是 [T, 1, topk]；二维输入自动补一维（EZ0011）。"""
    return t.unsqueeze(1) if t is not None and t.dim() == 2 else t


def _derive_topk_lengths(indices: torch.Tensor | None) -> torch.Tensor | None:
    """可见条数：indices 里 >=0 的个数；给 pad 过的 [T, 1, topk] 当 topk_length 用。"""
    if indices is None:
        return None
    flat = indices if indices.dim() == 2 else indices.squeeze(1)
    return (flat >= 0).sum(dim=-1, dtype=torch.int32)


def _topk_lengths_2d(t: torch.Tensor | None) -> torch.Tensor | None:
    """layout_q="TND" 下 ori_topk_length 必须是 [T, 1]；一维输入自动补一维（EZ0012）。"""
    return t.unsqueeze(-1) if t is not None and t.dim() == 1 else t


A6_PAGE_BYTES = 608
A6_HEAD_DIM = 512
A6_ROPE_DIM = 64
A6_QUANT_GROUP = 64


class A6PackedCacheOps(MixedQuantPackedCacheOps):
    """The A5 backend surface, re-pointed at the A6 608-byte fp8 contract."""

    IS_A6_FP8 = True

    # ------------------------------------------------------------------ write
    @staticmethod
    def write_attention_cache(cache, flat_slot_mapping, value, kind="win", **kwargs):
        # Both the window plane and the compressed plane are 608-byte pages on
        # A6 (the compressed row already carries its RoPE slice), so one packed
        # epilog write serves both. Anything narrower is not a packed page and
        # keeps the stride-aware byte store.
        if cache.ndim == 4 and cache.shape[2] == 1 and cache.shape[-1] == A6_PAGE_BYTES:
            from vllm_ascend.device.delivered_op import delivered_op

            delivered_op("kv_compress_epilog")(
                cache=cache.view(torch.uint8),
                x=value.reshape(-1, A6_HEAD_DIM),
                slot_mapping=flat_slot_mapping,
                quant_group_size=A6_QUANT_GROUP,
                quant_mode="fp8_bf16",
                round_scale=True,
                x_scale=1.0,
            )
            return
        from vllm_ascend.attention.dsa_v41 import scatter_cache_sk

        scatter_cache_sk(cache, flat_slot_mapping, value)

    # --------------------------------------------------------------- metadata
    @staticmethod
    def mixed_quant_sparse_flash_mla_metadata(**kwargs):
        """Build A6 fp8 task metadata with the packaged operator's own names."""
        from vllm_ascend.attention.mixed_quant_sparse_flash_mla import (
            _get_mixed_quant_sparse_flash_mla_ops,
        )

        _, meta_op = _get_mixed_quant_sparse_flash_mla_ops()
        return meta_op(**kwargs)

    # -------------------------------------------------------------- attention
    @staticmethod
    def qsmla(
        q,
        ori_kv,
        cmp_kv,
        metadata,
        compressed_indices,
        *,
        window_size,
        sinks,
        softmax_scale,
        compressed_lengths=None,
        compress_ratio=1,
        index_topk=0,
        has_cmp_kv=None,
        **kwargs,
    ):
        """Run the packaged fp8 mixed-quant SparseFlashMla over 608-byte pages.

        The argument set mirrors the in-tree A6 attention call: window mask via
        ``ori_mask_mode``/``ori_win_*``, compressed branch via
        ``cmp_*`` with ``cmp_mask_mode=3`` and ``cmp_ratio`` carrying the
        compression factor.
        """
        from vllm_ascend.attention.mixed_quant_sparse_flash_mla import (
            _get_mixed_quant_sparse_flash_mla_ops,
        )

        attention_op, _ = _get_mixed_quant_sparse_flash_mla_ops()
        swa = metadata.swa
        if has_cmp_kv is None:
            # No request-level answer from the metadata builder: keep the old rule,
            # but never enter the cmp branch without a usable top-k.
            has_compressed = compress_ratio in (1, 2) and int(index_topk) > 0
        else:
            has_compressed = bool(has_cmp_kv)
        ratio = compress_ratio if has_compressed else 1
        num_reqs = int(swa.num_reqs)

        cmp_indices = None
        cmp_block_table = None
        cmp_seq_lens = None
        cmp_residual = None
        if has_compressed:
            from vllm_ascend.attention.dsa_v41 import pad_sparse_indices

            cmp_block_table = metadata.attention.block_table[:num_reqs]
            cmp_seq_lens = metadata.attention.cache_seq_lens[:num_reqs]
            cmp_residual = metadata.attention.cmp_residual
            cmp_indices = pad_sparse_indices(compressed_indices, int(index_topk))

        rope_head_dim = int(kwargs.get("rope_head_dim") or _ROPE_HEAD_DIM)
        q_in = q if q.dtype == torch.bfloat16 else q.to(torch.bfloat16)
        out, _ = attention_op(
            q_in,
            quant_mode=1,
            ori_kv=_page_view_fp8(ori_kv),
            cmp_kv=_page_view_fp8(cmp_kv) if has_compressed else None,
            ori_sparse_indices=_sparse_indices_3d(swa.ori_sparse_indices),
            # pad_sparse_indices pins invalid slots to 0; the kernel must see the
            # visible count, or it attends slot 0 for every padded entry.
            ori_topk_length=_topk_lengths_2d(
                swa.ori_topk_length if swa.ori_topk_length is not None else _derive_topk_lengths(swa.ori_sparse_indices)
            ),
            cmp_sparse_indices=_sparse_indices_3d(cmp_indices),
            # compressed_lengths was accepted but never forwarded; without this the
            # padded slots are visible and the kernel attends slot 0 for them.
            cmp_topk_length=_topk_lengths_2d(
                compressed_lengths if compressed_lengths is not None else _derive_topk_lengths(compressed_indices)
            ),
            ori_block_table=swa.block_table[:num_reqs],
            cmp_block_table=cmp_block_table,
            cu_seqlens_q=swa.query_start_loc[: num_reqs + 1],
            seqused_ori_kv=swa.seq_lens[:num_reqs],
            seqused_cmp_kv=cmp_seq_lens,
            cmp_residual_kv=cmp_residual,
            sinks=sinks.detach().float().contiguous(),
            metadata=swa.smla_metadata,
            softmax_scale=softmax_scale,
            cmp_ratio=ratio,
            ori_mask_mode=swa.ori_mask_mode,
            cmp_mask_mode=3 if has_compressed else 0,
            ori_win_left=swa.ori_win_left,
            ori_win_right=swa.ori_win_right,
            layout_q="TND",
            layout_kv="PA_BBND",
            topk_value_mode=1,
            return_softmax_lse=False,
            rope_head_dim=rope_head_dim,
        )
        return out
