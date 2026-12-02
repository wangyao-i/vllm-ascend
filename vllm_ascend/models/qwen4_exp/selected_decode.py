# SPDX-License-Identifier: Apache-2.0
"""Paged selected-token GQA for A6 installations without the CANN GBSA binary."""

import torch

from .fia import expand_qsa_selected_tokens


def selected_decode(
    query, key_cache, value_cache, compact_indices, block_table, token_to_req, logical_positions, seq_lens, output
):
    live = (token_to_req >= 0) & (token_to_req < seq_lens.shape[0])
    requests = torch.where(live, token_to_req, 0).long()
    visible = torch.where(live, torch.minimum(logical_positions + 1, seq_lens[requests]), 0)
    indices = expand_qsa_selected_tokens(compact_indices, visible)
    page_size = key_cache.shape[1]
    kv_heads = key_cache.shape[2]
    head_dim = query.shape[-1]
    result = output.view_as(query)
    # Fixed-size row tiles bound gather workspace for graph capture.
    for start in range(0, query.shape[0], 4):
        end = min(start + 4, query.shape[0])
        logical = indices[start:end].long()
        valid = logical >= 0
        safe = logical.clamp_min(0)
        page = block_table[requests[start:end, None], safe // page_size].long().clamp_min(0)
        slot = safe % page_size
        keys = key_cache[page, slot].transpose(1, 2)
        values = value_cache[page, slot].transpose(1, 2)
        values = values.masked_fill(~valid[:, None, :, None], 0)
        q = query[start:end].reshape(end - start, kv_heads, -1, head_dim)
        scores = (q @ keys.transpose(-1, -2)).float() * (head_dim**-0.5)
        mask = valid[:, None, None, :]
        weights = torch.softmax(scores.masked_fill(~mask, -1.0e30), dim=-1).masked_fill(~mask, 0).to(values.dtype)
        result[start:end].copy_((weights @ values).reshape_as(result[start:end]))
    return output
