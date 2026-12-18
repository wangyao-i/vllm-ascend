# SPDX-License-Identifier: Apache-2.0
"""Check packed Qwen-27B views against the same native kernel with dense inputs."""

import pytest
import torch
import torch_npu  # noqa: F401
from fla_npu.ops.ascendc import recurrent_gated_delta_rule

from vllm_ascend.ops.gdn import _rearrange_decode_qkv, _supports_fused_recurrent_gdn


@pytest.mark.parametrize("batch,width", [(4, 1), (1, 4), (4, 4)])
def test_recurrent_gdn_strides_match_dense(batch, width):
    if not _supports_fused_recurrent_gdn(recurrent_gated_delta_rule):
        pytest.skip("Requires the A6 fused recurrent FLA backend")
    tokens = batch * width
    packed = torch.randn(tokens + 1, 10240, dtype=torch.bfloat16, device="npu")[1:]
    views = _rearrange_decode_qkv(packed, 2048, 6144, 128, 128, allow_strided=True)
    qkv = tuple(x.squeeze(0) for x in views)
    assert all(x.stride() == (10240, 128, 1) for x in qkv)
    initial = torch.randn(tokens + 1, 48, 128, 128, device="npu", dtype=torch.float32)
    dense_state, strided_state = initial.clone(), initial.clone()
    kwargs = dict(
        beta=torch.randn(tokens, 48, device="npu", dtype=torch.bfloat16),
        g=torch.randn(tokens, 48, device="npu", dtype=torch.bfloat16),
        A_log=torch.zeros(48, device="npu", dtype=torch.float32),
        dt_bias=torch.randn(48, device="npu", dtype=torch.bfloat16).float(),
        scale=128**-0.5,
        actual_seq_lengths=torch.tensor([0] + [width] * batch, device="npu", dtype=torch.int32),
        ssm_state_indices=torch.arange(1, tokens + 1, device="npu", dtype=torch.int32),
        use_qk_l2norm_in_kernel=True,
        use_gate_in_kernel=True,
        use_beta_sigmoid_in_kernel=True,
    )
    if width > 1:
        kwargs["num_accepted_tokens"] = torch.arange(1, batch + 1, device="npu", dtype=torch.int32)
    expected = recurrent_gated_delta_rule(*(x.contiguous() for x in qkv), dense_state, **kwargs)
    actual = recurrent_gated_delta_rule(*qkv, strided_state, **kwargs)
    assert torch.isfinite(expected).all().item()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(strided_state, dense_state, rtol=0, atol=0)
