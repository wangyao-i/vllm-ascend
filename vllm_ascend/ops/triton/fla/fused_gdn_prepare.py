# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Packed GDN input preparation for the v0.32 A6 runtime."""

import torch
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

_BLOCK_SIZE = 1024


@triton.jit(do_not_specialize=["num_tokens"])
def fused_gdn_prepare_kernel(
    mixed_qkv_ptr,
    b_ptr,
    a_ptr,
    core_attn_out_ptr,
    mixed_qkvz_ptr,
    mixed_ba_ptr,
    num_tokens,
    QKVZ_ROW_STRIDE: tl.constexpr,
    BA_ROW_STRIDE: tl.constexpr,
    QKV_WIDTH: tl.constexpr,
    BA_WIDTH: tl.constexpr,
    CORE_WIDTH: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
    BLOCK_CORE: tl.constexpr,
    BLOCK_HEADS: tl.constexpr,
):
    MAX_INT32: tl.constexpr = 2**31 - 1
    row_start = tl.program_id(0).to(tl.int64) * BLOCK_ROWS
    local_rows = tl.arange(0, BLOCK_ROWS)
    if BLOCK_ROWS * max(QKVZ_ROW_STRIDE, BA_ROW_STRIDE, QKV_WIDTH, CORE_WIDTH, 2 * BA_WIDTH) > MAX_INT32:
        local_rows = local_rows.to(tl.int64)
    block = tl.program_id(1)
    cols = block * BLOCK_COLS + tl.arange(0, BLOCK_COLS)
    # Reuse the int64 row base so the tail mask cannot wrap at 2**31.
    valid_rows = local_rows[:, None] < num_tokens - row_start
    qkv_mask = valid_rows & (cols[None, :] < QKV_WIDTH)
    qkv = tl.load(
        mixed_qkvz_ptr + row_start * QKVZ_ROW_STRIDE + local_rows[:, None] * QKVZ_ROW_STRIDE + cols[None, :],
        qkv_mask,
    )
    tl.store(mixed_qkv_ptr + row_start * QKV_WIDTH + local_rows[:, None] * QKV_WIDTH + cols[None, :], qkv, qkv_mask)
    core_cols = block * BLOCK_COLS + tl.arange(0, BLOCK_CORE)
    core_mask = valid_rows & (core_cols[None, :] < CORE_WIDTH)
    tl.store(
        core_attn_out_ptr + row_start * CORE_WIDTH + local_rows[:, None] * CORE_WIDTH + core_cols[None, :],
        0.0,
        core_mask,
    )
    heads = tl.arange(0, BLOCK_HEADS)
    ba_mask = valid_rows & (heads[None, :] < BA_WIDTH) & (block == 0)
    b_data = tl.load(
        mixed_ba_ptr + row_start * BA_ROW_STRIDE + local_rows[:, None] * BA_ROW_STRIDE + heads[None, :], ba_mask
    )
    tl.store(b_ptr + row_start * BA_WIDTH + local_rows[:, None] * BA_WIDTH + heads[None, :], b_data, ba_mask)
    a_data = tl.load(
        mixed_ba_ptr + row_start * BA_ROW_STRIDE + local_rows[:, None] * BA_ROW_STRIDE + BA_WIDTH + heads[None, :],
        ba_mask,
    )
    tl.store(a_ptr + row_start * BA_WIDTH + local_rows[:, None] * BA_WIDTH + heads[None, :], a_data, ba_mask)


def supports_gdn_prepare(mixed_qkvz, mixed_ba, qkv_width, num_v_heads, head_v_dim):
    """Accept packed, TP-local projections with unit column strides."""
    return (
        mixed_qkvz.ndim == 2
        and mixed_ba.ndim == 2
        and mixed_qkvz.shape[0] == mixed_ba.shape[0]
        and mixed_qkvz.device == mixed_ba.device
        and mixed_qkvz.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and mixed_ba.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and mixed_qkvz.stride(1) == mixed_ba.stride(1) == 1
        and qkv_width > 0
        and head_v_dim > 0
        and 0 < num_v_heads <= _BLOCK_SIZE
        and mixed_qkvz.shape[1] == qkv_width + num_v_heads * head_v_dim
        and mixed_ba.shape[1] == 2 * num_v_heads
    )


def _prepare_fake(mixed_qkvz, mixed_ba, qkv_width, num_v_heads, head_v_dim):
    tokens = mixed_qkvz.shape[0]
    return (
        mixed_qkvz.new_empty((tokens, qkv_width)),
        mixed_ba.new_empty((tokens, num_v_heads)),
        mixed_ba.new_empty((tokens, num_v_heads)),
        mixed_qkvz.new_empty((tokens, num_v_heads, head_v_dim)),
    )


def _prepare(
    mixed_qkvz: torch.Tensor,
    mixed_ba: torch.Tensor,
    qkv_width: int,
    num_v_heads: int,
    head_v_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if not supports_gdn_prepare(mixed_qkvz, mixed_ba, qkv_width, num_v_heads, head_v_dim):
        raise ValueError("Unsupported packed GDN projection shape, dtype or stride")
    # Keep fresh allocation and writes inside one functional custom op, avoiding
    # AOT clones of empty output buffers before the Triton launch.
    mixed_qkv, b, a, core_attn_out = _prepare_fake(mixed_qkvz, mixed_ba, qkv_width, num_v_heads, head_v_dim)
    tokens = mixed_qkvz.shape[0]
    core_width = num_v_heads * head_v_dim
    if tokens > 0:
        block_cols = _BLOCK_SIZE
        grid = (tokens, triton.cdiv(max(qkv_width, core_width), block_cols))
        fused_gdn_prepare_kernel[grid](
            mixed_qkv,
            b,
            a,
            core_attn_out,
            mixed_qkvz,
            mixed_ba,
            tokens,
            mixed_qkvz.stride(0),
            mixed_ba.stride(0),
            qkv_width,
            num_v_heads,
            core_width,
            1,
            block_cols,
            block_cols,
            triton.next_power_of_2(num_v_heads),
        )
    return mixed_qkv, b, a, core_attn_out


direct_register_custom_op(
    op_name="ascend_fused_gdn_prepare",
    op_func=_prepare,
    fake_impl=_prepare_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)


def fused_gdn_prepare(mixed_qkvz, mixed_ba, qkv_width, num_v_heads, head_v_dim):
    """Copy QKV/B/A and zero the full output in one Triton launch.

    Z remains a view. No normalization, gate activation or state update occurs.
    Callers must keep their existing path when the support predicate is false.
    """
    mixed_qkv, b, a, core = torch.ops.vllm.ascend_fused_gdn_prepare(
        mixed_qkvz, mixed_ba, qkv_width, num_v_heads, head_v_dim
    )
    z = mixed_qkvz[:, qkv_width:].reshape(mixed_qkvz.shape[0], num_v_heads, head_v_dim)
    return mixed_qkv, z, b, a, core
