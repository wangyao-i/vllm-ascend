# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host UVA policy for the offloaded Engram table; needs no device."""

import pytest

pytest.importorskip("torch_npu", reason="vllm_ascend requires torch_npu")

from vllm_ascend.models.deepseek_v41.engram import npu

REGISTER_FLAGS = 0x3  # MAPPED | PINNED, as the base adaptor asks for


class _FakeLib:
    """Minimal stand-in for the ACL host-registration entry points."""

    def __init__(self, register_rc: int = 0, device_pointer_rc: int = 0, unregister_rc: int = 0) -> None:
        self.register_rc = register_rc
        self.device_pointer_rc = device_pointer_rc
        self.unregister_rc = unregister_rc
        self.registered: list[tuple[int, int, int]] = []
        self.unregistered = 0
        self.freed = 0
        self.device_pointer_calls = 0

    def aclrtMallocHost(self, pointer, size, flags):  # noqa: ARG002 - ACL signature
        pointer._obj.value = 0x100000
        return 0

    def aclrtHostRegisterV2(self, pointer, size, flags):
        self.registered.append((pointer.value, size, flags))
        return self.register_rc

    def aclrtHostGetDevicePointer(self, pointer, address, flags):  # noqa: ARG002 - ACL signature
        self.device_pointer_calls += 1
        address._obj.value = 0x200000
        return self.device_pointer_rc

    def aclrtHostUnregister(self, pointer):  # noqa: ARG002 - ACL signature
        self.unregistered += 1
        return self.unregister_rc

    def aclrtFreeHost(self, allocation):  # noqa: ARG002 - ACL signature
        self.freed += 1
        return 0


@pytest.fixture(autouse=True)
def _clear_probe_cache(monkeypatch):
    monkeypatch.setattr(npu.DeviceOperator, "host_register_flags", staticmethod(lambda: REGISTER_FLAGS))
    npu.host_uva_supported.cache_clear()
    yield
    npu.host_uva_supported.cache_clear()


def _install(monkeypatch, lib) -> None:
    monkeypatch.setattr(npu, "_host_library", lambda: lib)


def test_host_only_policy_skips_the_probe(monkeypatch):
    lib = _FakeLib()
    _install(monkeypatch, lib)
    monkeypatch.setenv("VLLM_ASCEND_ENGRAM_HOST_UVA", "0")

    assert npu.host_uva_supported() is False
    assert lib.registered == []


def test_auto_policy_probes_with_the_registration_flags(monkeypatch):
    lib = _FakeLib(register_rc=507899)
    _install(monkeypatch, lib)
    monkeypatch.delenv("VLLM_ASCEND_ENGRAM_HOST_UVA", raising=False)

    assert npu.host_uva_supported() is False
    assert [entry[2] for entry in lib.registered] == [REGISTER_FLAGS]
    assert lib.freed == 1


def test_auto_policy_reports_the_supported_host(monkeypatch):
    lib = _FakeLib()
    _install(monkeypatch, lib)
    monkeypatch.setenv("VLLM_ASCEND_ENGRAM_HOST_UVA", "auto")

    assert npu.host_uva_supported() is True
    assert lib.device_pointer_calls == 1
    assert lib.unregistered == 1
    assert lib.freed == 1


def test_require_policy_fails_fast(monkeypatch):
    lib = _FakeLib(register_rc=107000)
    _install(monkeypatch, lib)
    monkeypatch.setenv("VLLM_ASCEND_ENGRAM_HOST_UVA", "1")

    with pytest.raises(RuntimeError, match="host UVA required"):
        npu.host_uva_supported()
    assert lib.freed == 1


def test_registration_without_a_device_pointer_is_not_support(monkeypatch):
    # A6 registers PINNED memory and then fails ``aclrtHostGetDevicePointer``.
    lib = _FakeLib(device_pointer_rc=107000)
    _install(monkeypatch, lib)
    monkeypatch.delenv("VLLM_ASCEND_ENGRAM_HOST_UVA", raising=False)

    assert npu.host_uva_supported() is False
    assert lib.unregistered == 1
    assert lib.freed == 1


def test_release_failure_keeps_the_buffer_allocated(monkeypatch):
    lib = _FakeLib(unregister_rc=1)
    _install(monkeypatch, lib)
    monkeypatch.delenv("VLLM_ASCEND_ENGRAM_HOST_UVA", raising=False)

    assert npu.host_uva_supported() is True
    # The driver still owns the registration, so freeing would be undefined.
    assert lib.freed == 0
