# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Which KV cache dtype selects the A6 608-byte fp8 page; needs no device."""

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("torch_npu", reason="vllm_ascend requires torch_npu")

from vllm_ascend.models.deepseek_v41 import cache_config


def _engine(dtype):
    return SimpleNamespace(cache_dtype=dtype)


@pytest.fixture(autouse=True)
def _reset_decision(monkeypatch):
    """Fresh decision on a synthetic A6 profile: the gate is device-scoped."""
    from vllm_ascend.device.hardware import AscendDeviceType
    from vllm_ascend.device.hardware_profile import get_hardware_profile

    monkeypatch.setattr(cache_config, "_A6_FP8_DECIDED", None)
    monkeypatch.setattr(
        cache_config,
        "get_current_hardware_profile",
        lambda: get_hardware_profile(AscendDeviceType.A6),
    )
    yield
    monkeypatch.setattr(cache_config, "_A6_FP8_DECIDED", None)


@pytest.mark.parametrize(
    "dtype, expected",
    [
        ("fp8", True),
        ("fp8_e4m3", True),
        # Different value encoding: re-paging it as E4M3 would change the
        # numbers, not just the layout.
        ("fp8_e5m2", False),
        ("fp8_inc", False),
        # E8M0 block scales over 512-token blocks; no Ascend implementation, so
        # it must not be silently re-paged as the E4M3 + bf16 layout.
        ("mxfp8", False),
        ("auto", False),
        ("bf16", False),
        ("int8", False),
        (None, False),
    ],
)
def test_engine_dtype_selects_the_a6_page(dtype, expected):
    cache_config.set_v41_a6_fp8_from_cache_config(_engine(dtype))
    assert cache_config.uses_v41_a6_fp8() is expected


def test_missing_cache_config_keeps_an_earlier_answer():
    cache_config.set_v41_a6_fp8_from_cache_config(_engine("fp8"))
    cache_config.set_v41_a6_fp8_from_cache_config(None)
    assert cache_config.uses_v41_a6_fp8() is True


def test_the_retired_env_switch_no_longer_decides(monkeypatch):
    cache_config.set_v41_a6_fp8_from_cache_config(_engine("bf16"))
    monkeypatch.setenv("V41_A6_FP8", "1")
    assert cache_config.uses_v41_a6_fp8() is False

    cache_config.set_v41_a6_fp8_from_cache_config(_engine("fp8"))
    monkeypatch.setenv("V41_A6_FP8", "0")
    assert cache_config.uses_v41_a6_fp8() is True


def _spec_on(device_type, monkeypatch):
    from vllm_ascend.device.hardware_profile import get_hardware_profile

    monkeypatch.setattr(
        cache_config,
        "get_current_hardware_profile",
        lambda: get_hardware_profile(device_type),
    )
    return cache_config.make_swa_cache_spec(
        block_size=32,
        window_size=4096,
        head_size=cache_config.MLA_HEAD_DIM,
        dtype=torch.bfloat16,
        cache_dtype="fp8",
    )


def test_a6_fp8_gets_the_608_byte_page(monkeypatch):
    from vllm_ascend.device.hardware import AscendDeviceType

    cache_config.set_v41_a6_fp8_from_cache_config(_engine("fp8"))
    spec = _spec_on(AscendDeviceType.A6, monkeypatch)

    assert cache_config.uses_v41_a6_fp8() is True
    assert spec.head_size == cache_config.MLA_HEAD_DIM + 96
    assert spec.dtype is torch.uint8
    assert spec.cache_dtype_str == "a6_fp8_bf16_scale"


def test_a5_fp8_keeps_its_own_packed_page(monkeypatch):
    from vllm_ascend.device.hardware import AscendDeviceType

    cache_config.set_v41_a6_fp8_from_cache_config(_engine("fp8"))
    spec = _spec_on(AscendDeviceType.A5, monkeypatch)

    # A5 packs one bf16 scale per 32 values: 512 + 16 * 2 = 544 bytes.
    assert cache_config.uses_v41_a6_fp8() is False
    assert spec.head_size == cache_config.MLA_HEAD_DIM + (cache_config.MLA_HEAD_DIM // 32) * 2
    assert spec.dtype is torch.uint8
    assert spec.cache_dtype_str == "a5_mxfp8_bf16_scale"


def test_non_packed_profiles_keep_standard_caches(monkeypatch):
    from vllm_ascend.device.device_op import Ascend310PDeviceAdaptor, BaseDeviceAdaptor
    from vllm_ascend.device.hardware import AscendDeviceType

    cache_config.set_v41_a6_fp8_from_cache_config(_engine("fp8"))
    spec = _spec_on(AscendDeviceType._310P, monkeypatch)

    assert cache_config.uses_v41_a6_fp8() is False
    assert spec.head_size == cache_config.MLA_HEAD_DIM
    assert spec.dtype is torch.bfloat16
    assert BaseDeviceAdaptor.get_dsv41_packed_cache_ops() is None
    assert Ascend310PDeviceAdaptor.get_dsv41_packed_cache_ops() is None


def test_fallback_flag_decides_before_it_is_read(monkeypatch):
    """``requires_uncompiled_fallback`` resolves the ops in its own __init__."""
    import inspect

    from vllm_ascend.models.deepseek_v41 import model as model_module

    wrapper = inspect.getsource(model_module.AscendDeepseekV41LLMForCausalLM.__init__)
    decide = wrapper.index("set_v41_a6_fp8_from_cache_config(")
    read = wrapper.index("self.requires_uncompiled_fallback")
    assert decide < read


def test_the_sk_store_follows_the_same_gate():
    """A dtype-driven run must not pick the kernel that rejects the fp8 store."""
    import inspect

    from vllm_ascend.attention import dsa_v41

    source = inspect.getsource(dsa_v41._sk_cache_store_supported)
    assert "V41_A6_FP8" not in source
    assert "uses_v41_a6_fp8()" in source


def test_the_rope_override_is_served_by_the_registry(monkeypatch):
    from vllm_ascend import envs

    assert "V41_ROPE_HEAD_DIM" in envs.env_variables
    monkeypatch.setenv("V41_ROPE_HEAD_DIM", "128")
    assert envs.V41_ROPE_HEAD_DIM == "128"
    monkeypatch.delenv("V41_ROPE_HEAD_DIM")
    assert envs.V41_ROPE_HEAD_DIM == "64"
