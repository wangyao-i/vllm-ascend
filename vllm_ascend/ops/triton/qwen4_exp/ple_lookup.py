# SPDX-License-Identifier: Apache-2.0
"""Gather BF16 PLE rows from registered host memory."""

from vllm.triton_utils import tl, triton


@triton.jit
def _lookup(
    ptrs,
    ids,
    out,
    start,
    end,
    WIDTH: tl.constexpr,
    CHUNK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    index = tl.load(ids + row).to(tl.int64)
    owned = (index >= start) & (index < end)
    local = tl.where(owned, index - start, 0)
    base = tl.load(ptrs + local // CHUNK).to(tl.pointer_type(tl.bfloat16))
    col = tl.arange(0, BLOCK)
    value = tl.load(base + (local % CHUNK) * WIDTH + col, mask=owned & (col < WIDTH), other=0)
    tl.store(out + row * WIDTH + col, value, mask=col < WIDTH)


def lookup(ptrs, ids, output, start, end, chunk):
    if ids.numel() == 0:
        return
    ids = ids.contiguous()
    width = output.shape[-1]
    _lookup[(ids.numel(),)](ptrs, ids, output, start, end, width, chunk, triton.next_power_of_2(width))


@triton.jit
def _lookup_mxfp8(
    ids,
    table,
    scales,
    value_lut,
    scale_lut,
    out,
    ORG_START: tl.constexpr,
    ORG_END: tl.constexpr,
    ORG_PADDING: tl.constexpr,
    ADDED_START: tl.constexpr,
    ADDED_END: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    index = tl.load(ids + row)
    original = (index >= ORG_START) & (index < ORG_END)
    added = (index >= ADDED_START) & (index < ADDED_END)
    owned = original | added
    added_offset = ADDED_START - (ORG_END - ORG_START) - ORG_PADDING
    local = tl.where(original, index - ORG_START, index - added_offset).to(tl.int64)
    local = tl.where(owned, local, 0)

    col = tl.arange(0, BLOCK)
    active = owned & (col < WIDTH)
    byte = tl.load(table + local * WIDTH + col, active, other=0).to(tl.int32)
    scale_byte = tl.load(scales + local * (WIDTH // 32) + col // 32, active, other=0).to(tl.int32)
    value = tl.load(value_lut + byte, active, other=0.0)
    scale = tl.load(scale_lut + scale_byte, active, other=0.0)
    tl.store(out + row * WIDTH + col, value * scale, col < WIDTH)


def lookup_mxfp8(ids, table, scales, value_lut, scale_lut, output_dtype, shard):
    width = table.shape[1]
    output = table.new_empty((*ids.shape, width), dtype=output_dtype)
    if ids.numel() > 0:
        _lookup_mxfp8[(ids.numel(),)](
            ids,
            table,
            scales,
            value_lut,
            scale_lut,
            output,
            shard.org_vocab_start_index,
            shard.org_vocab_end_index,
            shard.num_org_vocab_padding,
            shard.added_vocab_start_index,
            shard.added_vocab_end_index,
            width,
            triton.next_power_of_2(width),
        )
    return output
