# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E402

from unittest.mock import MagicMock, patch

import pytest

pytest.importorskip(
    "vllm.transformers_utils.configs.deepseek_v41",
    reason="DeepSeek V4.1 is unavailable on this vLLM release",
)

import torch

from tests.deepseek_v41_utils import hc_mixes_reference, hc_post_reference
from vllm_ascend.models.deepseek_v41 import model as deepseek_v41_module
from vllm_ascend.models.deepseek_v41.model import DeepseekV41DecoderLayer


def _layer() -> DeepseekV41DecoderLayer:
    layer = DeepseekV41DecoderLayer.__new__(DeepseekV41DecoderLayer)
    torch.nn.Module.__init__(layer)
    layer.hc_mult = 4
    layer.hc_sinkhorn_iters = 3
    layer.norm_eps = 1e-6
    layer.hc_eps = 1e-6
    return layer


def test_v41_hc_pre_dispatches_fused_operator_with_pre_mix():
    layer = _layer()
    x = torch.randn(2, 4, 8, dtype=torch.bfloat16)
    hc_fn = torch.randn(24, 32, dtype=torch.float32)
    hc_scale = torch.randn(3, dtype=torch.float32)
    hc_base = torch.randn(24, dtype=torch.float32)
    pre_mix = torch.randn(2, 4, dtype=torch.float32)
    expected = (
        torch.randn(2, 8, dtype=torch.bfloat16),
        torch.randn(2, 4),
        torch.randn(2, 4, 4),
        torch.randn(2, 4),
    )

    with patch.object(
        torch.ops._C_ascend,
        "npu_hc_pre_v3",
        create=True,
        return_value=expected,
    ) as op:
        actual = layer.hc_pre(x, hc_fn, hc_scale, hc_base, pre_mix)

    assert actual is expected
    op.assert_called_once_with(
        x,
        hc_fn,
        hc_scale,
        hc_base,
        pre_mix,
        hc_mult=4,
        hc_sinkhorn_iters=3,
        norm_eps=1e-6,
        hc_eps=1e-6,
    )


def test_v41_a6_hc_pre_folds_the_padded_weight_and_collapses_with_the_handoff_mix():
    """The A6 path pads to 4096/7168, folds ``rstd`` into the weight, and keeps ``y``.

    The delivered ``mhc_pre_sinkhorn`` takes its RMS over the width it is handed, so
    the padded width widens the denominator and the folded weight carries the
    reciprocal. It also collapses with its own ``pre``, while V4.1 collapses with the
    layer-to-layer ``pre_mix`` handoff, so ``y`` is built from ``pre_mix``.
    """
    layer = _layer()
    layer.hc_pre_width_alignment = 4096
    dim, pad = 4090, 6
    x = torch.randn(2, 4, dim, dtype=torch.bfloat16)
    hc_fn = torch.randn(24, 4 * dim, dtype=torch.float32)
    hc_scale = torch.randn(3, dtype=torch.float32)
    hc_base = torch.randn(24, dtype=torch.float32)
    pre_mix = torch.randn(2, 4, dtype=torch.float32)
    op_y = torch.randn(2, 4096, dtype=torch.bfloat16)
    post = torch.randn(2, 4)
    h_res = torch.randn(2, 16)
    h_pre = torch.randn(2, 4)
    fake_op = MagicMock(return_value=(op_y, post, h_res, h_pre))

    with patch.object(deepseek_v41_module, "delivered_op", return_value=fake_op) as resolve:
        y, got_post, got_comb, got_pre = layer.hc_pre(x, hc_fn, hc_scale, hc_base, pre_mix)

    resolve.assert_called_once_with("mhc_pre_sinkhorn")
    padded_x, weight, scale_arg, base_arg, mult_arg, iters_arg, eps_arg, norm_arg, out_flag = fake_op.call_args.args
    assert padded_x.shape == (2, 4, dim + pad)
    torch.testing.assert_close(padded_x[..., :dim], x)
    assert torch.count_nonzero(padded_x[..., dim:]) == 0
    expected_weight = torch.nn.functional.pad(hc_fn.view(24, 4, dim), (0, pad)).reshape(24, 4 * (dim + pad))
    torch.testing.assert_close(weight, expected_weight * ((dim / (dim + pad)) ** 0.5), rtol=1e-6, atol=1e-6)
    assert scale_arg is hc_scale and base_arg is hc_base
    assert (mult_arg, iters_arg, eps_arg, norm_arg, out_flag) == (4, 20, 1e-6, 1e-6, True)
    # ``y`` is the handoff collapse, not the operator's own ``pre`` collapse.
    torch.testing.assert_close(y, (pre_mix.unsqueeze(-1) * x.float()).sum(-2).to(x.dtype))
    torch.testing.assert_close(got_post, post)
    torch.testing.assert_close(got_comb, h_res.reshape(-1, 4, 4))
    torch.testing.assert_close(got_pre, h_pre)


def test_v41_a6_hc_pre_uses_the_operator_collapse_when_no_mix_is_given(monkeypatch):
    monkeypatch.setattr(DeepseekV41DecoderLayer, "_HC_PRE_DELIVERED_WIDTHS", (16,))
    layer = _layer()
    layer.hc_pre_width_alignment = 16
    x = torch.randn(2, 4, 16, dtype=torch.bfloat16)
    hc_fn = torch.randn(24, 64, dtype=torch.float32)
    hc_scale = torch.randn(3, dtype=torch.float32)
    hc_base = torch.randn(24, dtype=torch.float32)
    op_y = torch.randn(2, 16, dtype=torch.bfloat16)
    fake_op = MagicMock(return_value=(op_y, torch.randn(2, 4), torch.randn(2, 16), torch.randn(2, 4)))

    with patch.object(deepseek_v41_module, "delivered_op", return_value=fake_op):
        y, _, _, _ = layer.hc_pre(x, hc_fn, hc_scale, hc_base)

    padded_x, weight = fake_op.call_args.args[:2]
    # The width is already served: neither input nor weight is copied or rescaled.
    assert padded_x is x and weight is hc_fn
    torch.testing.assert_close(y, op_y)


def test_v41_a6_hc_pre_falls_back_to_the_torch_reference(monkeypatch):
    monkeypatch.setattr(DeepseekV41DecoderLayer, "_HC_PRE_DELIVERED_WIDTHS", (16,))
    layer = _layer()
    layer.hc_pre_width_alignment = 16
    x = torch.randn(3, 4, 8, dtype=torch.bfloat16)
    hc_fn = torch.randn(24, 32, dtype=torch.float32)
    hc_scale = torch.randn(3, dtype=torch.float32)
    hc_base = torch.randn(24, dtype=torch.float32)
    pre_mix = torch.randn(3, 4, dtype=torch.float32)

    def unavailable(*args, **kwargs):
        raise RuntimeError("EZ1001: mhc_pre_sinkhorn is not available")

    monkeypatch.setattr(deepseek_v41_module, "delivered_op", lambda name: unavailable)
    with patch.object(deepseek_v41_module.logger, "warning_once") as warned:
        y, post, comb, pre = layer.hc_pre(x, hc_fn, hc_scale, hc_base, pre_mix)

    warned.assert_called_once()
    expected_pre, expected_post, expected_comb = hc_mixes_reference(layer, x, hc_fn, hc_scale, hc_base)
    torch.testing.assert_close(pre, expected_pre)
    torch.testing.assert_close(post, expected_post)
    torch.testing.assert_close(comb, expected_comb)
    torch.testing.assert_close(y, (pre_mix.unsqueeze(-1) * x.float()).sum(-2).to(x.dtype))


def test_v41_hc_pre_torch_matches_the_shared_coefficient_reference():
    layer = _layer()
    x = torch.randn(3, 4, 8, dtype=torch.bfloat16)
    hc_fn = torch.randn(24, 32, dtype=torch.float32)
    hc_scale = torch.randn(3, dtype=torch.float32)
    hc_base = torch.randn(24, dtype=torch.float32)
    pre_mix = torch.randn(3, 4, dtype=torch.float32)

    y, post, comb, pre = deepseek_v41_module._hc_pre_torch(x, hc_fn, hc_scale, hc_base, pre_mix, 4, 3, 1e-6, 1e-6)

    expected_pre, expected_post, expected_comb = hc_mixes_reference(layer, x, hc_fn, hc_scale, hc_base)
    torch.testing.assert_close(pre, expected_pre)
    torch.testing.assert_close(post, expected_post)
    torch.testing.assert_close(comb, expected_comb)
    torch.testing.assert_close(y, (pre_mix.unsqueeze(-1) * x.float()).sum(-2).to(x.dtype))
    # Without a mix it collapses with its own ``pre``, like the operator does.
    y_unmixed, *_ = deepseek_v41_module._hc_pre_torch(x, hc_fn, hc_scale, hc_base, None, 4, 3, 1e-6, 1e-6)
    torch.testing.assert_close(y_unmixed, (pre.unsqueeze(-1) * x.float()).sum(-2).to(x.dtype))


def test_v41_forward_threads_pre_mix_through_fused_hc_pre():
    layer = _layer()
    hidden_states = torch.randn(2, 4, 8, dtype=torch.bfloat16)
    incoming_pre = torch.randn(2, 4, dtype=torch.float32)
    attn_pre = torch.randn(2, 4, dtype=torch.float32)
    ffn_pre = torch.randn(2, 4, dtype=torch.float32)
    post = torch.randn(2, 4, dtype=torch.float32)
    comb = torch.randn(2, 4, 4, dtype=torch.float32)
    collapsed = torch.randn(2, 8, dtype=torch.bfloat16)
    layer.hc_attn_fn = torch.nn.Parameter(torch.empty(24, 32))
    layer.hc_attn_scale = torch.nn.Parameter(torch.empty(3))
    layer.hc_attn_base = torch.nn.Parameter(torch.empty(24))
    layer.hc_ffn_fn = torch.nn.Parameter(torch.empty(24, 32))
    layer.hc_ffn_scale = torch.nn.Parameter(torch.empty(3))
    layer.hc_ffn_base = torch.nn.Parameter(torch.empty(24))
    layer.hc_pre = MagicMock(
        side_effect=[
            (collapsed, post, comb, attn_pre),
            (collapsed, post, comb, ffn_pre),
        ]
    )
    layer.input_layernorm = MagicMock(side_effect=lambda value: value)
    normalized = torch.randn_like(collapsed)
    normalized_fp32 = normalized.float()
    layer.rms_norm_cast = MagicMock(return_value=(normalized, normalized_fp32))
    layer.self_attn = MagicMock(side_effect=lambda _positions, value, _scaling: value)
    layer.mlp = MagicMock(side_effect=lambda value, **_kwargs: value)
    layer.hc_post = MagicMock(side_effect=lambda _x, residual, _post, _comb: residual)

    input_ids = torch.tensor([11, 22])
    output, next_pre = layer.forward(torch.arange(2), hidden_states, incoming_pre, input_ids=input_ids)

    assert output is hidden_states
    assert next_pre is ffn_pre
    assert layer.hc_pre.call_args_list[0].args[-1] is incoming_pre
    assert layer.hc_pre.call_args_list[1].args[-1] is attn_pre
    layer.rms_norm_cast.assert_called_once_with(collapsed)
    layer.mlp.assert_called_once_with(
        normalized,
        input_ids=input_ids,
        hidden_states_fp32=normalized_fp32,
        already_sequence_parallel=False,
    )


def test_v41_forward_gathers_attention_and_keeps_moe_sharded(monkeypatch):
    layer = _layer()
    layer.use_sequence_parallel = True
    hidden_states = torch.randn(2, 4, 8, dtype=torch.bfloat16)
    collapsed = torch.randn(2, 8, dtype=torch.bfloat16)
    post = torch.randn(2, 4, dtype=torch.float32)
    comb = torch.randn(2, 4, 4, dtype=torch.float32)
    pre = torch.randn(2, 4, dtype=torch.float32)
    layer.hc_attn_fn = torch.nn.Parameter(torch.empty(24, 32))
    layer.hc_attn_scale = torch.nn.Parameter(torch.empty(3))
    layer.hc_attn_base = torch.nn.Parameter(torch.empty(24))
    layer.hc_ffn_fn = torch.nn.Parameter(torch.empty(24, 32))
    layer.hc_ffn_scale = torch.nn.Parameter(torch.empty(3))
    layer.hc_ffn_base = torch.nn.Parameter(torch.empty(24))
    layer.hc_pre = MagicMock(side_effect=[(collapsed, post, comb, pre)] * 2)
    layer.input_layernorm = MagicMock(side_effect=lambda value: value)
    layer.rms_norm_cast = MagicMock(return_value=(collapsed, collapsed.float()))
    layer.self_attn = MagicMock(side_effect=lambda _positions, value, _scaling: value)
    layer.mlp = MagicMock(side_effect=lambda value, **_kwargs: value)
    layer.hc_post = MagicMock(side_effect=lambda _x, residual, _post, _comb: residual)
    all_gather = MagicMock(return_value=collapsed)
    reduce_scatter = MagicMock(return_value=collapsed)
    monkeypatch.setattr(deepseek_v41_module, "sp_all_gather", all_gather)
    monkeypatch.setattr(deepseek_v41_module, "sp_reduce_scatter", reduce_scatter)

    layer.forward(torch.arange(2), hidden_states, pre, input_ids=torch.tensor([1, 2]))

    all_gather.assert_called_once_with(collapsed)
    reduce_scatter.assert_called_once()
    torch.testing.assert_close(reduce_scatter.call_args.args[0], collapsed)
    assert layer.mlp.call_args.kwargs["already_sequence_parallel"] is True


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_v41_rms_norm_cast_preserves_rounded_routing_input(dtype):
    layer = _layer()
    x = torch.randn(2, 8, dtype=dtype)
    normalized = torch.randn_like(x)
    normalized_fp32 = normalized.float()
    norm = MagicMock(return_value=normalized)
    norm.weight = torch.ones(8, dtype=dtype)
    norm.variance_epsilon = 1e-6
    layer.post_attention_layernorm = norm

    with (
        patch("vllm_ascend.utils.enable_custom_op", return_value=True),
        patch("vllm_ascend.device.device_op.get_current_hardware_profile") as profile,
        patch.object(
            torch.ops._C_ascend,
            "npu_rms_norm_cast",
            create=True,
            return_value=(normalized, normalized_fp32),
        ) as op,
    ):
        profile.return_value.supports.return_value = True
        actual, actual_fp32 = layer.rms_norm_cast(x)

    assert actual is normalized
    torch.testing.assert_close(actual_fp32, normalized.float(), rtol=0, atol=0)
    op.assert_called_once_with(x, norm.weight, norm.variance_epsilon)
    assert actual_fp32 is normalized_fp32
    norm.assert_not_called()


def test_v41_padded_hc_fn_compensates_the_wider_rms_denominator():
    """Padding widens the kernel's RMS denominator, so the weight is pre-scaled.

    ``hc_mixes_reference`` divides by the flattened width of the input it is
    given, which is what the arch35 kernel does. Padding the input therefore
    makes ``rstd`` sqrt((dim + pad) / dim) too large; ``_pad_hc_fn`` folds the
    reciprocal into the padded weight so the pre/post/comb coefficients match
    the unpadded run.
    """
    layer = _layer()
    layer.hc_scale = torch.randn(3)
    layer.hc_base = torch.randn(24)
    dim, pad = 8, 3
    x = torch.randn(2, 4, dim, dtype=torch.bfloat16)
    hc_fn = torch.randn(24, 4 * dim, dtype=torch.float32)

    expected = hc_mixes_reference(layer, x, hc_fn, layer.hc_scale, layer.hc_base)
    padded_weight = layer._pad_hc_fn(hc_fn, dim, pad)
    actual = hc_mixes_reference(
        layer, torch.nn.functional.pad(x, (0, pad)), padded_weight, layer.hc_scale, layer.hc_base
    )
    for got, want in zip(actual, expected):
        torch.testing.assert_close(got, want, atol=1e-4, rtol=1e-3)

    # Without the compensation the coefficients drift by the rstd ratio.
    naive = hc_mixes_reference(
        layer,
        torch.nn.functional.pad(x, (0, pad)),
        torch.nn.functional.pad(hc_fn.view(24, 4, dim), (0, pad)).reshape(24, 4 * (dim + pad)),
        layer.hc_scale,
        layer.hc_base,
    )
    assert (naive[0] - expected[0]).abs().max() > 1e-3


def test_v41_hc_reference_supports_hidden_size_5120():
    torch.manual_seed(7)
    layer = _layer()
    x = torch.randn(2, 4, 5120, dtype=torch.bfloat16)
    hc_fn = torch.randn(24, 4 * 5120, dtype=torch.float32) / 5120
    hc_scale = torch.randn(3, dtype=torch.float32)
    hc_base = torch.randn(24, dtype=torch.float32)

    pre, post, comb = hc_mixes_reference(layer, x, hc_fn, hc_scale, hc_base)
    y = layer.hc_collapse(x, pre)

    assert y.shape == (2, 5120)
    assert y.dtype == torch.bfloat16
    assert post.shape == (2, 4)
    assert post.dtype == torch.float32
    assert comb.shape == (2, 4, 4)
    assert comb.dtype == torch.float32
    torch.testing.assert_close(comb.sum(-2), torch.ones(2, 4), atol=2e-5, rtol=2e-5)

    restored = hc_post_reference(y, x, post, comb)
    assert restored.shape == x.shape
    assert restored.dtype == x.dtype


def test_v41_hc_post_matches_reference_equation():
    torch.manual_seed(11)
    x = torch.randn(3, 5, dtype=torch.bfloat16)
    residual = torch.randn(3, 4, 5, dtype=torch.bfloat16)
    post = torch.randn(3, 4, dtype=torch.float32)
    comb = torch.randn(3, 4, 4, dtype=torch.float32)

    actual = hc_post_reference(x, residual, post, comb)
    expected = (post.unsqueeze(-1) * x.unsqueeze(-2) + (comb.unsqueeze(-1) * residual.unsqueeze(-2)).sum(dim=-3)).to(
        x.dtype
    )
    torch.testing.assert_close(actual, expected)


def test_v41_hc_post_dispatches_fused_operator_with_batch_dimension():
    layer = _layer()
    x = torch.randn(3, 5, dtype=torch.bfloat16)
    residual = torch.randn(3, 4, 5, dtype=torch.bfloat16)
    post = torch.randn(3, 4, dtype=torch.float32)
    comb = torch.randn(3, 4, 4, dtype=torch.float32)
    expected = torch.randn_like(residual).unsqueeze(0)

    with patch.object(
        torch.ops._C_ascend,
        "npu_hc_post",
        create=True,
        return_value=expected,
    ) as op:
        actual = layer.hc_post(x, residual, post, comb)

    torch.testing.assert_close(actual, expected.squeeze(0))
    op.assert_called_once()
    for actual_arg, expected_arg in zip(
        op.call_args.args,
        (
            x.unsqueeze(0),
            residual.unsqueeze(0),
            post.unsqueeze(0),
            comb.unsqueeze(0),
        ),
    ):
        torch.testing.assert_close(actual_arg, expected_arg)


def test_v41_dspark_propagates_delayed_mix_and_collapses_final_stream():
    from vllm_ascend.models.deepseek_v41.dspark import DeepseekV41DSparkModel

    model = DeepseekV41DSparkModel.__new__(DeepseekV41DSparkModel)
    torch.nn.Module.__init__(model)
    model.hc_mult = 2
    model.needs_moe_input_ids = False
    model.decoder_replay_layers = None
    model.use_sequence_parallel_moe = False
    model.embed_tokens = torch.nn.Embedding(4, 3)
    seen = []

    class Layer(torch.nn.Module):
        hc_collapse = staticmethod(DeepseekV41DecoderLayer.hc_collapse)

        def forward(self, positions, hidden, pre_mix, llama_4_scaling=None, input_ids=None):
            seen.append(pre_mix.clone())
            return hidden + 1, pre_mix.flip(-1)

    model.layers = torch.nn.ModuleDict({"40": Layer(), "41": Layer(), "42": Layer()})
    ids = torch.tensor([0, 1])
    result = model(ids, torch.tensor([2, 3]))
    torch.testing.assert_close(result, model.embed_tokens(ids) + 3)
    assert [x[0].tolist() for x in seen] == [[1, 0], [0, 1], [1, 0]]


def test_v41_target_emits_input_residual_for_selected_aux_layers():
    from vllm_ascend.models.deepseek_v41.model import DeepseekV41Model

    model = DeepseekV41Model.__new__(DeepseekV41Model)
    torch.nn.Module.__init__(model)
    model.decoder_replay_layers = None
    model.hc_mult = 2
    model.start_layer = 0
    model.end_layer = 3
    model.decoder_replay_start = 3
    model.decoder_replay_layers = None
    model.use_sequence_parallel = False
    model.needs_moe_input_ids = False
    model.embed_tokens = torch.nn.Embedding(4, 3)
    model.norm = torch.nn.Identity()
    model.shared_attention_state = MagicMock()
    # forward reads the MTP buffer (None = collapse locally), which __init__
    # normally allocates; the __new__-built fixture skips that.
    model._mtp_hidden_buffer = None
    model._set_aux_hidden_state_layers((1, 3))

    class Layer(torch.nn.Module):
        hc_collapse = staticmethod(DeepseekV41DecoderLayer.hc_collapse)

        def __init__(self, idx):
            super().__init__()
            self.layer_idx = idx
            self.engram = None

        def forward(self, positions, hidden, pre_mix, scaling, input_ids=None):
            return hidden + 1, pre_mix

    model.layers = torch.nn.ModuleList([Layer(i) for i in range(3)])
    ids = torch.tensor([0, 1])
    with patch(
        "vllm_ascend.models.deepseek_v41.model.get_pp_group",
        return_value=MagicMock(is_first_rank=True, is_last_rank=True),
    ):
        output, aux = model.forward(
            ids,
            torch.tensor([0, 1]),
            None,
            engram_lookups={},
            engram_mask=torch.empty(0, dtype=torch.bool),
        )
    embedded = model.embed_tokens(ids)
    torch.testing.assert_close(output, embedded + 3)
    assert len(aux) == 2
    torch.testing.assert_close(aux[0], embedded)
    torch.testing.assert_close(aux[1], embedded + 2)


def test_v41_dspark_decoder_uses_draft_experts_instead_of_target_config():
    from contextlib import ExitStack
    from types import SimpleNamespace

    import vllm_ascend.models.deepseek_v41.dspark as shared
    from vllm_ascend.models.deepseek_v41.dspark import DeepseekV41DSparkModel

    draft = SimpleNamespace(
        hc_mult=4,
        hidden_size=8,
        head_dim=4,
        dspark_block_size=5,
        dspark_markov_rank=4,
        num_nextn_predict_layers=3,
        dspark_target_layer_ids=[37, 38, 39],
        num_hidden_layers=40,
        vocab_size=16,
        rms_norm_eps=1e-6,
        hc_eps=1e-6,
        n_routed_experts=128,
        num_experts_per_tok=3,
    )
    config = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=SimpleNamespace(n_routed_experts=384)),
        parallel_config=SimpleNamespace(use_sequence_parallel_moe=False),
        speculative_config=SimpleNamespace(draft_model_config=SimpleNamespace(hf_text_config=draft)),
        quant_config=None,
    )

    def make_layer(*args, **kwargs):
        layer = torch.nn.Module()
        layer.mlp = SimpleNamespace(gate=SimpleNamespace(tid2eid=None, bias_vl=None))
        layer.self_attn = SimpleNamespace(dsa_attn=SimpleNamespace(dsa_attn=SimpleNamespace(impl=object())))
        return layer

    factory = MagicMock(side_effect=make_layer)
    with ExitStack() as stack:
        for name in (
            "VocabParallelEmbedding",
            "ColumnParallelLinear",
            "MergedColumnParallelLinear",
            "RMSNorm",
            "DSparkMarkovHead",
            "DSparkConfidenceHead",
        ):
            stack.enter_context(patch.object(shared, name, side_effect=lambda *args, **kwargs: torch.nn.Identity()))
        stack.enter_context(patch.object(shared, "DeepseekV41DSparkDecoderLayer", factory))
        model = DeepseekV41DSparkModel(vllm_config=config)
    assert len(model.layers) == factory.call_count == 3
    for call in factory.call_args_list:
        assert call.kwargs["config"] is draft
        assert call.kwargs["config"].n_routed_experts == 128
        assert call.kwargs["is_draft_layer"]
    assert config.model_config.hf_config.n_routed_experts == 384
