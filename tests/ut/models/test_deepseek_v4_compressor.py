# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from vllm_ascend.attention import dsa_attn_kv_plan
from vllm_ascend.models.deepseek_v4.compressor import (
    AscendCompressorMetadata,
    AscendCompressorStateCache,
    Compressor,
    _compressor_op,
)
from vllm_ascend.worker.device_metadata import DeviceMetadataStage


class TestCompressorMetadata:
    def test_compute_metadata_waits_for_precomputed_output(self):
        compressor = Compressor.__new__(Compressor)
        torch.nn.Module.__init__(compressor)
        outputs = (torch.ones(1), torch.zeros(1), torch.zeros(1, dtype=torch.int32))
        metadata = SimpleNamespace(
            compressor_metadata=outputs,
            compressor_metadata_group_id=11,
        )

        with patch("vllm_ascend.models.deepseek_v4.compressor.wait_for_device_metadata") as wait:
            assert compressor._compute_metadata(metadata) is outputs

        wait.assert_called_once_with(DeviceMetadataStage.COMPRESSOR, 11)

    def test_compute_metadata_flattens_rotary_inputs(self):
        compressor = Compressor.__new__(Compressor)
        torch.nn.Module.__init__(compressor)
        compressor.compress_ratio = 4
        compressor.vllm_config = SimpleNamespace()
        full_cos = torch.arange(8).view(2, 1, 1, 4)
        full_sin = -full_cos
        query_start_loc = torch.tensor([0, 2, 4], dtype=torch.int32)
        start_pos = torch.tensor([1, 3], dtype=torch.int32)
        block_table = torch.tensor([[0], [1]], dtype=torch.int32)
        metadata = SimpleNamespace(
            cache_group_key="model.layers.0.self_attn.attn",
            full_compress_cos=full_cos,
            full_compress_sin=full_sin,
            query_start_loc=query_start_loc,
            start_pos=start_pos,
            block_table=block_table,
            storage_block_size=128,
            num_compressed_tokens=3,
            num_actual_reqs=2,
        )
        result_cos = torch.ones((3, 4))
        result_sin = torch.zeros((3, 4))
        slot_mapping = torch.tensor([[0, 1]], dtype=torch.int32)
        plan = SimpleNamespace(get_dsa_compressor_slot_mapping_format=MagicMock(return_value=7))

        with (
            patch.object(
                dsa_attn_kv_plan,
                "get_dsa_attn_kv_plan",
                return_value=plan,
            ),
            patch(
                "vllm_ascend.attention.dsa_v1.get_dsa_attn_kv_plan",
                return_value=plan,
            ),
            patch(
                "vllm_ascend.attention.dsa_v1.get_forward_context",
                return_value=SimpleNamespace(additional_kwargs={}),
            ),
            patch.object(
                torch.ops._C_ascend,
                "compressor_metadata",
                create=True,
                return_value=(result_cos, result_sin, slot_mapping),
            ) as metadata_op,
        ):
            actual = compressor._compute_metadata(metadata)

        assert actual[0] is result_cos
        assert actual[1] is result_sin
        assert actual[2] is slot_mapping
        plan.get_dsa_compressor_slot_mapping_format.assert_called_once_with()
        args = metadata_op.call_args.args
        assert torch.equal(args[0], full_cos.view(2, 4))
        assert torch.equal(args[1], full_sin.view(2, 4))
        assert args[2] is query_start_loc
        assert args[3] is start_pos
        assert args[4] is block_table
        assert args[5:] == (128, 7, 4, 3, 2)


class TestCompressorForward:
    @pytest.mark.parametrize(
        ("compress_ratio", "overlap", "expected_coff"),
        [(4, True, 2), (128, False, 1)],
    )
    @pytest.mark.parametrize(
        ("slots", "expected_slots"),
        [
            ([0, 0, -1, 31, 32, 33], [-1, -1, -1, -1, 32, 33]),
            ([[0, 0], [0, 31], [-1, 31], [1, 0], [1, 1]], [[-1, -1], [-1, -1], [-1, 31], [1, 0], [1, 1]]),
        ],
        ids=["flat", "block-offset"],
    )
    def test_routes_metadata_and_skips_null_block_writes(
        self,
        compress_ratio: int,
        overlap: bool,
        expected_coff: int,
        slots: list[int] | list[list[int]],
        expected_slots: list[int] | list[list[int]],
    ):
        compressor = Compressor.__new__(Compressor)
        torch.nn.Module.__init__(compressor)
        compressor.overlap = overlap
        compressor.compress_ratio = compress_ratio
        compressor.rope_head_dim = 2
        compressor.norm_eps = 1e-6
        compressor.ape = torch.ones((compress_ratio, 4))
        compressor.wkv = SimpleNamespace(weight=torch.ones((4, 4)))
        compressor.wgate = SimpleNamespace(weight=torch.ones((4, 4)))
        compressor.norm = SimpleNamespace(weight=torch.ones(4))
        cache_req_metadata = SimpleNamespace(
            storage_block_size=32,
            query_start_loc=torch.tensor([0, 2], dtype=torch.int32),
            start_pos=torch.tensor([1], dtype=torch.int32),
        )
        state_req_metadata = SimpleNamespace(block_table=torch.tensor([[3]], dtype=torch.int32))
        metadata = AscendCompressorMetadata(
            cache=SimpleNamespace(req_metadata=cache_req_metadata),
            state=SimpleNamespace(req_metadata=state_req_metadata),
        )
        hidden_states = torch.ones((2, 4))
        state_cache = torch.ones((1, 2, 1, 4))
        compress_cos = torch.ones((len(slots), 1, 2))
        compress_sin = torch.zeros_like(compress_cos)
        slot_mapping = torch.tensor(slots, dtype=torch.int32)
        compressed_kv = torch.ones((len(slots), 1, 4))
        compute_metadata = MagicMock(return_value=(compress_cos, compress_sin, slot_mapping))
        compressor._compute_metadata = compute_metadata

        with patch(
            "vllm_ascend.models.deepseek_v4.compressor._compressor_op", return_value=compressed_kv
        ) as compressor_op:
            actual_kv, actual_slot_mapping = compressor(
                hidden_states=hidden_states,
                state_cache=state_cache,
                metadata=metadata,
            )

        assert actual_kv is compressed_kv
        torch.testing.assert_close(actual_slot_mapping, torch.tensor(expected_slots, dtype=slot_mapping.dtype))
        torch.testing.assert_close(slot_mapping, torch.tensor(slots, dtype=slot_mapping.dtype))
        compute_metadata.assert_called_once_with(cache_req_metadata)
        call = compressor_op.call_args
        assert call.args[0] is hidden_states
        assert torch.equal(call.args[3], state_cache.squeeze(-2))
        assert call.kwargs["state_block_table"] is state_req_metadata.block_table
        assert call.kwargs["cu_seqlens"] is cache_req_metadata.query_start_loc
        assert call.kwargs["start_pos"] is cache_req_metadata.start_pos
        assert call.kwargs["cmp_ratio"] == compress_ratio
        assert call.kwargs["coff"] == expected_coff


class TestCompressorOp:
    def test_calls_the_in_tree_compressor(self):
        x = torch.empty((2, 4))
        wkv = torch.empty((4, 4))
        wgate = torch.empty((4, 4))
        state_cache = torch.empty((1, 2, 4))
        ape = torch.empty((4, 4))
        norm_weight = torch.empty(4)
        rope_sin = torch.empty((2, 2))
        rope_cos = torch.empty((2, 2))
        state_block_table = torch.tensor([[1]], dtype=torch.int32)
        cu_seqlens = torch.tensor([0, 2], dtype=torch.int32)
        start_pos = torch.tensor([0], dtype=torch.int32)
        sentinel = object()

        with patch.object(torch.ops._C_ascend, "compressor", create=True, return_value=sentinel) as op:
            result = _compressor_op(
                x,
                wkv,
                wgate,
                state_cache,
                ape,
                norm_weight,
                rope_sin,
                rope_cos,
                state_block_table=state_block_table,
                cu_seqlens=cu_seqlens,
                seqused=None,
                start_pos=start_pos,
                rope_head_dim=2,
                cmp_ratio=4,
                coff=2,
                norm_eps=1e-6,
                rotary_mode=2,
                cache_mode=1,
            )

        assert result is sentinel
        args = op.call_args.args
        assert args[0] is x
        assert args[3] is state_cache
        assert args[5] is norm_weight
        assert args[6] is rope_sin
        assert op.call_args.kwargs["state_block_table"] is state_block_table
        assert op.call_args.kwargs["start_pos"] is start_pos
        assert op.call_args.kwargs["cmp_ratio"] == 4
        assert op.call_args.kwargs["cache_mode"] == 1


class TestCompressorStateCache:
    @pytest.mark.parametrize(
        ("state_dim", "compress_ratio", "padding_index"),
        [(2 * 256, 4, 0), (2 * 1024, 4, 1), (2 * 512, 128, 1)],
    )
    def test_cache_spec_selects_expected_page_padding(
        self,
        state_dim: int,
        compress_ratio: int,
        padding_index: int,
    ):
        from vllm_ascend.models.layer.attention.layer import DSV4_BLOCK_SIZES

        cache = AscendCompressorStateCache.__new__(AscendCompressorStateCache)
        cache.state_dim = state_dim
        cache.compress_ratio = compress_ratio
        cache.block_size = 8
        cache.dtype = torch.float32
        cache.sliding_window = 64
        vllm_config = SimpleNamespace(
            cache_config=SimpleNamespace(block_size=128, cache_dtype="auto"),
        )

        spec = cache.get_kv_cache_spec(vllm_config)

        assert spec.block_size == 8
        assert spec.head_size == state_dim
        assert spec.sliding_window == 64
        assert spec.page_size_padded == DSV4_BLOCK_SIZES[128][1][padding_index]
