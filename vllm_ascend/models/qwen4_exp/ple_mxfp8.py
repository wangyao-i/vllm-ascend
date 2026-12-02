# SPDX-License-Identifier: Apache-2.0
"""Load ModelSlim E4M3 PLE rows and their per-group E8M0 scales."""

import re

import torch
from torch import nn
from vllm.model_executor.utils import set_weight_attrs
from vllm.models.qwen4_exp.common.ngram_embedding import Qwen4ExpPLEUnquantizedEmbeddingMethod

_GROUP_SIZE = 32
_SHARD = re.compile(r"shard_(\d+)\.(weight|weight_scale)")


def has_mxfp8_shards(descriptions, prefix):
    shard_prefix = prefix + "."
    entries = {
        key[len(shard_prefix) :]: value
        for key, value in descriptions.items()
        if key.startswith(shard_prefix) and _SHARD.fullmatch(key[len(shard_prefix) :])
    }
    if "W8A8_MXFP8" not in entries.values():
        return False
    weights = {key for key in entries if key.endswith(".weight")}
    if set(entries) != weights | {key + "_scale" for key in weights} or set(entries.values()) != {"W8A8_MXFP8"}:
        raise ValueError(f"Incomplete or inconsistent MXFP8 PLE description for {prefix}")
    return True


class MXFP8EmbeddingMethod(Qwen4ExpPLEUnquantizedEmbeddingMethod):
    def create_weights(
        self, layer, input_size_per_partition, output_partition_sizes, input_size, output_size, params_dtype, **attrs
    ):
        if layer.supports_prefetch:
            raise NotImplementedError("Disable Engram CPU offload for MXFP8 PLE")
        width = input_size_per_partition
        if width % _GROUP_SIZE:
            raise ValueError(f"Invalid MXFP8 PLE width {width}")
        for name, columns in (("weight", width), ("weight_scale", width // _GROUP_SIZE)):
            table = nn.Parameter(
                layer.allocate_embedding_weight(sum(output_partition_sizes), columns, torch.uint8), requires_grad=False
            )
            set_weight_attrs(table, {"input_dim": 1, "output_dim": 0})
            set_weight_attrs(table, attrs)
            layer.register_parameter(name, table)
        layer.ple_output_dtype = params_dtype
        for name, dtype in (("value_lut", torch.float8_e4m3fn), ("scale_lut", torch.float8_e8m0fnu)):
            lut = torch.arange(256, device="cpu").to(torch.uint8).view(dtype).float().to(layer.weight.device)
            layer.register_buffer(name, lut, persistent=False)

    def embedding(self, layer, input_):
        ids = input_.long()
        values = layer.value_lut[layer.weight[ids].long()]
        scales = layer.scale_lut[layer.weight_scale[ids].long()]
        return (values.unflatten(-1, (-1, _GROUP_SIZE)) * scales.unsqueeze(-1)).flatten(-2).to(layer.ple_output_dtype)

    def process_weights_after_loading(self, layer):
        if not getattr(layer, "_mx_expected", None) or layer._mx_seen != layer._mx_expected:
            raise ValueError("Incomplete MXFP8 PLE table")


def load_mxfp8_shards(module, weights, original_load_weights):
    embedding = module.ngram_embedding
    parts = module.split_ngram_parts
    if not hasattr(embedding, "_mx_seen"):
        embedding._mx_seen = set()
        embedding._mx_expected = {(i, k) for i in range(parts) for k in ("weight", "weight_scale")}
    shard_size = (embedding.org_vocab_size + parts - 1) // parts
    loaded = set()

    def remaining():
        for name, tensor in weights:
            prefix = "ngram_embedding."
            match = _SHARD.fullmatch(name[len(prefix) :]) if name.startswith(prefix) else None
            if match is None:
                yield name, tensor
                continue
            shard, kind = int(match[1]), match[2]
            key = (shard, kind)
            if key not in embedding._mx_expected or key in embedding._mx_seen:
                raise ValueError(f"Unexpected or duplicate MXFP8 PLE shard {name}")
            start = shard * shard_size
            rows = max(0, min(shard_size, embedding.org_vocab_size - start))
            param = getattr(embedding, kind)
            dtype = torch.float8_e4m3fn if kind == "weight" else torch.uint8
            if tensor.shape != (rows, param.shape[1]) or tensor.dtype != dtype:
                raise ValueError(f"Invalid MXFP8 PLE shard {name}: {tensor.shape}, {tensor.dtype}")
            param.weight_loader(param, tensor.view(torch.uint8), checkpoint_start=start)
            embedding._mx_seen.add(key)
            loaded.add(prefix + kind)

    other = original_load_weights(module, remaining())
    return other | loaded
