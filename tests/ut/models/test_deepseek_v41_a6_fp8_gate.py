# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Which KV cache dtype selects the A6 608-byte fp8 page; needs no device."""

from types import SimpleNamespace

import pytest

pytest.importorskip("torch_npu", reason="vllm_ascend requires torch_npu")

from vllm_ascend.models.deepseek_v41 import cache_config


def _engine(dtype):
    return SimpleNamespace(cache_dtype=dtype)


@pytest.fixture(autouse=True)
def _reset_decision(monkeypatch):
    monkeypatch.setattr(cache_config, "_A6_FP8_DECIDED", None)
    yield
    monkeypatch.setattr(cache_config, "_A6_FP8_DECIDED", None)


@pytest.mark.parametrize(
    "dtype, expected",
    [
        ("fp8", True),
        ("fp8_e4m3", True),
        ("fp8_e5m2", True),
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


def test_other_adaptors_never_speak_the_a6_page():
    from vllm_ascend.device.device_op import Ascend310PDeviceAdaptor, BaseDeviceAdaptor

    cache_config.set_v41_a6_fp8_from_cache_config(_engine("fp8"))
    assert cache_config.uses_v41_a6_fp8() is True
    # The 608-byte page is an A6 layout; a 310P fp8 run must keep standard caches.
    assert BaseDeviceAdaptor.get_dsv41_packed_cache_ops() is None
    assert Ascend310PDeviceAdaptor.get_dsv41_packed_cache_ops() is None


def test_fallback_flag_decides_before_it_is_read(monkeypatch):
    """``requires_uncompiled_fallback`` resolves the ops in its own __init__."""
    import inspect

    from vllm_ascend.models.deepseek_v41 import model as model_module

    source = inspect.getsource(model_module)
    decide = source.index("set_v41_a6_fp8_from_cache_config(getattr(vllm_config")
    read = source.index("self.requires_uncompiled_fallback = DeviceOperator.get_dsv41_packed_cache_ops()")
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
