# SPDX-License-Identifier: Apache-2.0
"""Triton kernels for BF16 QSA block-sparse attention on Ascend A6."""

import torch
import triton
import triton.language as tl


@triton.jit
def _expand_selection(
    Compact,
    TokenToRequest,
    Position,
    Lengths,
    Selected,
    Requests,
    C0: tl.constexpr,
    NUM_REQUESTS: tl.constexpr,
    GROUPS: tl.constexpr,
    G_TILE: tl.constexpr,
):
    row = tl.program_id(0)
    group_slot = tl.arange(0, G_TILE)
    lane = tl.arange(0, 4)
    request = tl.load(TokenToRequest + row).to(tl.int32)
    live = (request >= 0) & (request < NUM_REQUESTS)
    safe_request = tl.where(live, request, 0)
    length = tl.load(Lengths + safe_request, live, 0).to(tl.int32)
    position = tl.load(Position + row).to(tl.int32)
    visible = tl.maximum(tl.minimum(position + 1, length), 0)
    full_groups = visible // 4
    group = tl.load(Compact + row * C0 + group_slot, group_slot < GROUPS, -1).to(tl.int32)
    valid = (group >= 0) & (group < full_groups)
    if GROUPS >= 512:
        capacity = GROUPS - (visible % 4 != 0).to(tl.int32)
        valid = valid & (tl.cumsum(valid.to(tl.int32), axis=0) <= capacity)
    base = Selected + row * (4 * GROUPS + 3)
    tokens = group[:, None] * 4 + lane[None, :]
    tl.store(
        base + group_slot[:, None] * 4 + lane[None, :],
        tl.where(valid[:, None], tokens, -1),
        group_slot[:, None] < GROUPS,
    )
    tail = full_groups * 4 + lane
    tl.store(base + GROUPS * 4 + lane, tl.where(tail < visible, tail, -1), lane < 3)
    tl.store(Requests + row, safe_request)


@triton.jit
def _gather_attention_tile(
    Query,
    Key,
    Value,
    Indices,
    Requests,
    Table,
    Partial,
    Maxima,
    Sums,
    Q0: tl.constexpr,
    Q1: tl.constexpr,
    K0: tl.constexpr,
    K1: tl.constexpr,
    K2: tl.constexpr,
    V0: tl.constexpr,
    V1: tl.constexpr,
    V2: tl.constexpr,
    I0: tl.constexpr,
    T0: tl.constexpr,
    TOKENS: tl.constexpr,
    TABLE_PAGES: tl.constexpr,
    PAGES: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    GROUP: tl.constexpr,
    Q_TILE: tl.constexpr,
    KV_TILE: tl.constexpr,
    D: tl.constexpr,
    SPLITS: tl.constexpr,
    SCALE: tl.constexpr,
):
    row = tl.program_id(0)
    head = tl.program_id(1)
    split = tl.program_id(2)
    query_head = tl.arange(0, Q_TILE)
    token = tl.arange(0, KV_TILE)
    dim = tl.arange(0, D)
    sparse_slot = split * KV_TILE + token
    logical = tl.load(Indices + row * I0 + sparse_slot, sparse_slot < TOKENS, -1).to(tl.int32)
    column = tl.maximum(logical, 0) // PAGE_SIZE
    slot = tl.maximum(logical, 0) % PAGE_SIZE
    request = tl.load(Requests + row).to(tl.int32)
    valid = (logical >= 0) & (column < TABLE_PAGES)
    page = tl.load(Table + request * T0 + column, valid, -1).to(tl.int32)
    valid = valid & (page >= 0) & (page < PAGES)
    safe_page = tl.maximum(page, 0)

    h = head * GROUP + query_head
    q = tl.load(Query + row * Q0 + h[:, None] * Q1 + dim[None, :], query_head[:, None] < GROUP, 0)
    k_offset = safe_page * K0 + slot * K1 + head * K2
    k = tl.load(Key + k_offset[None, :] + dim[:, None], valid[None, :], 0)
    scores = tl.dot(q, k) * SCALE
    scores = tl.where(valid[None, :], scores, -1.0e30)
    max_value = tl.max(scores, axis=1)
    probability = tl.where(valid[None, :], tl.exp(scores - max_value[:, None]), 0.0)
    sigma = tl.sum(probability, axis=1)

    v_offset = safe_page * V0 + slot * V1 + head * V2
    v = tl.load(Value + v_offset[:, None] + dim[None, :], valid[:, None], 0)
    numerator = tl.dot(probability.to(v.dtype), v)

    stat_offset = (row * HEADS + h) * SPLITS + split
    tl.store(Maxima + stat_offset, max_value, query_head < GROUP)
    tl.store(Sums + stat_offset, sigma, query_head < GROUP)
    tl.store(Partial + stat_offset[:, None] * D + dim[None, :], numerator, query_head[:, None] < GROUP)


@triton.jit
def _merge_attention_tiles(
    Partial,
    Maxima,
    Sums,
    Output,
    HEADS: tl.constexpr,
    D: tl.constexpr,
    SPLITS: tl.constexpr,
    S_TILE: tl.constexpr,
    O0: tl.constexpr,
    O1: tl.constexpr,
):
    row_head = tl.program_id(0)
    split = tl.arange(0, S_TILE)
    dim = tl.arange(0, D)
    base = row_head * SPLITS + split
    maxima = tl.load(Maxima + base, split < SPLITS, -1.0e30)
    sums = tl.load(Sums + base, split < SPLITS, 0.0)
    scale = tl.exp(maxima - tl.max(maxima, axis=0))
    denom = tl.maximum(tl.sum(scale * sums, axis=0), 1.0)
    grouped = tl.load(Partial + base[:, None] * D + dim[None, :], split[:, None] < SPLITS, 0.0)
    result = tl.sum(grouped * scale[:, None], axis=0) / denom
    row, head = row_head // HEADS, row_head % HEADS
    tl.store(Output + row * O0 + head * O1 + dim, result)


def paged_sparse_attention(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    selected_tokens: torch.Tensor,
    requests: torch.Tensor,
    block_table: torch.Tensor,
    output: torch.Tensor,
) -> torch.Tensor:
    """Accumulate paged KV tiles and merge them using FP32 softmax statistics.

    Query is [rows, query_heads, head_dim]. The K/V caches are [pages,
    page_size, kv_heads, head_dim], with independent page strides. Invalid
    selected tokens must be marked -1 and request IDs must be in table range.
    """
    rows, heads, head_dim = query.shape
    pages, page_size, kv_heads, _ = key_cache.shape
    if rows == 0:
        return output
    tile = 32
    splits = triton.cdiv(selected_tokens.shape[1], tile)
    group = heads // kv_heads
    partial = torch.empty((rows, heads, splits, head_dim), dtype=torch.float32, device=query.device)
    maxima = torch.empty((rows, heads, splits), dtype=torch.float32, device=query.device)
    sums = torch.empty_like(maxima)
    _gather_attention_tile[(rows, kv_heads, splits)](
        query,
        key_cache,
        value_cache,
        selected_tokens,
        requests,
        block_table,
        partial,
        maxima,
        sums,
        *query.stride()[:2],
        *key_cache.stride()[:3],
        *value_cache.stride()[:3],
        selected_tokens.stride(0),
        block_table.stride(0),
        selected_tokens.shape[1],
        block_table.shape[1],
        pages,
        page_size,
        heads,
        kv_heads,
        group,
        max(16, triton.next_power_of_2(group)),
        tile,
        head_dim,
        splits,
        head_dim**-0.5,
        num_warps=1,
    )
    _merge_attention_tiles[(rows * heads,)](
        partial,
        maxima,
        sums,
        output,
        heads,
        head_dim,
        splits,
        triton.next_power_of_2(splits),
        output.stride(0),
        output.stride(1),
        num_warps=1,
    )
    return output


def qsa_a6_gbsa(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    compact_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    logical_positions: torch.Tensor,
    seq_lens: torch.Tensor,
    output: torch.Tensor,
) -> torch.Tensor:
    """Qwen QSA BF16 selected-block attention with a four-token sparse group."""
    rows, heads, head_dim = query.shape
    if rows == 0:
        return output
    if (
        head_dim != 256
        or key_cache.ndim != 4
        or key_cache.shape != value_cache.shape
        or key_cache.shape[1] != 128
        or key_cache.shape[-1] != head_dim
        or key_cache.shape[2] == 0
        or heads % key_cache.shape[2]
        or output.numel() != query.numel()
        or any(t.dtype != torch.bfloat16 or t.stride(-1) != 1 for t in (query, key_cache, value_cache, output))
    ):
        raise ValueError("A6 GBSA expects contiguous innermost BF16 dimensions, 256 channels and 128-token KV pages.")
    groups = compact_indices.shape[1] - 3
    if groups <= 0 or seq_lens.numel() == 0 or block_table.shape[1] == 0:
        raise ValueError("A6 GBSA requires compact selections, request lengths and a nonempty page table.")
    if any(t.stride(-1) != 1 for t in (compact_indices, token_to_req, logical_positions, seq_lens, block_table)):
        raise ValueError("A6 GBSA requires contiguous innermost metadata dimensions.")

    result = output.view_as(query)
    # Keep split accumulators bounded even when the prefill planner emits a long span.
    for start in range(0, rows, 64):
        span = slice(start, min(start + 64, rows))
        count = span.stop - span.start
        selected = torch.empty((count, 4 * groups + 3), dtype=torch.int32, device=query.device)
        requests = torch.empty((count,), dtype=torch.int32, device=query.device)
        _expand_selection[(count,)](
            compact_indices[span],
            token_to_req[span],
            logical_positions[span],
            seq_lens,
            selected,
            requests,
            compact_indices.stride(0),
            seq_lens.shape[0],
            groups,
            triton.next_power_of_2(groups),
            num_warps=1,
        )
        paged_sparse_attention(query[span], key_cache, value_cache, selected, requests, block_table, result[span])
    return output
