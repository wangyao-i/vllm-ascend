# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.models.qwen4_exp.ple_mxfp8 import MXFP8EmbeddingMethod, has_mxfp8_shards, load_mxfp8_shards
from vllm_ascend.models.qwen4_exp.selected_decode import selected_decode


def test_mxfp8_split_load():
    layer = torch.nn.Module()
    layer.supports_prefetch = False
    layer.org_vocab_size = 3
    layer.allocate_embedding_weight = lambda rows, width, dtype: torch.empty(rows, width, dtype=dtype)

    def copy(param, shard, checkpoint_start):
        param.data[checkpoint_start : checkpoint_start + len(shard)].copy_(shard)

    method = MXFP8EmbeddingMethod()
    method.create_weights(layer, 64, [3], 64, 3, torch.bfloat16, weight_loader=copy)
    owner = SimpleNamespace(ngram_embedding=layer, split_ngram_parts=2)

    def original(_, weights):
        return {name for name, value in weights}

    values = torch.arange(192).reshape(3, 64).to(torch.float8_e4m3fn)
    scales = torch.tensor([[125, 126], [127, 128], [129, 130]], dtype=torch.uint8)
    for kind, source in (("weight_scale", scales), ("weight", values)):
        for shard, tensor in enumerate(source.split(2)):
            name = f"ngram_embedding.shard_{shard}.{kind}"
            assert load_mxfp8_shards(owner, [(name, tensor)], original) == {"ngram_embedding." + kind}
        if kind == "weight_scale":
            with pytest.raises(ValueError, match="Incomplete"):
                method.process_weights_after_loading(layer)
    method.process_weights_after_loading(layer)
    ids = torch.tensor([2, 0, 1])
    expected = values.float() * scales.view(torch.float8_e8m0fnu).float().repeat_interleave(32, dim=1)
    torch.testing.assert_close(method.embedding(layer, ids), expected[ids].bfloat16(), rtol=0, atol=0)
    desc = {"ple.shard_0." + k: "W8A8_MXFP8" for k in ("weight", "weight_scale")}
    assert has_mxfp8_shards(desc, "ple")
    assert not has_mxfp8_shards(desc, "other")
    del desc["ple.shard_0.weight_scale"]
    with pytest.raises(ValueError):
        has_mxfp8_shards(desc, "ple")


def test_selected_decode_paged_gqa():
    gen = torch.Generator().manual_seed(123)
    q = torch.randn(4, 4, 8, generator=gen)
    k = torch.randn(3, 128, 2, 8, generator=gen)
    v = torch.randn(k.shape, generator=gen)
    table = torch.tensor([[2, 0]])
    groups = torch.full((4, 515), -1, dtype=torch.int32)
    groups[:, :2] = torch.tensor([0, 31])
    positions = torch.tensor([128, 129, 130, 0])
    result = selected_decode(
        q, k, v, groups, table, torch.tensor([0, 0, 0, -1]), positions, torch.tensor([131]), torch.empty_like(q)
    )
    for row in range(3):
        tokens = torch.tensor([0, 1, 2, 3, 124, 125, 126, 127] + list(range(128, 129 + row)))
        pages, slots = table[0, tokens // 128], tokens % 128
        keys = k[pages, slots].repeat_interleave(2, dim=1)
        values = v[pages, slots].repeat_interleave(2, dim=1)
        probabilities = ((q[row] * keys).sum(-1) / 8**0.5).softmax(0)
        torch.testing.assert_close(result[row], (probabilities.unsqueeze(-1) * values).sum(0))
    assert torch.count_nonzero(result[3]) == 0
