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
    monkeypatch.delenv("V41_A6_FP8", raising=False)
    monkeypatch.setattr(cache_config, "_FORCED_A6_FP8", None)
    yield
    monkeypatch.setattr(cache_config, "_FORCED_A6_FP8", None)


@pytest.mark.parametrize(
    "dtype, expected",
    [
        ("fp8", True),
        ("fp8_e4m3", True),
        ("mxfp8", True),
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


def test_env_switch_overrides_the_engine(monkeypatch):
    cache_config.set_v41_a6_fp8_from_cache_config(_engine("fp8"))
    monkeypatch.setenv("V41_A6_FP8", "0")
    assert cache_config.uses_v41_a6_fp8() is False
    monkeypatch.setenv("V41_A6_FP8", "1")
    assert cache_config.uses_v41_a6_fp8() is True


def test_other_adaptors_never_speak_the_a6_page():
    from vllm_ascend.device.device_op import Ascend310PDeviceAdaptor, BaseDeviceAdaptor

    cache_config.set_v41_a6_fp8_from_cache_config(_engine("fp8"))
    assert cache_config.uses_v41_a6_fp8() is True
    # The 608-byte page is an A6 layout; a 310P fp8 run must keep standard caches.
    assert BaseDeviceAdaptor.get_dsv41_packed_cache_ops() is None
    assert Ascend310PDeviceAdaptor.get_dsv41_packed_cache_ops() is None
