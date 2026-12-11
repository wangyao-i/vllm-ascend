# SPDX-License-Identifier: Apache-2.0
"""Opt-in Ascend C GBSA for BF16 Qwen Flash-Next Prefill."""

import ctypes
import json
import os
from functools import lru_cache
from pathlib import Path

import torch
import torch_npu
from vllm.logger import logger

from vllm_ascend.device.hardware_profile import DeviceAdaptorFamily, get_current_hardware_profile

_ENABLE = "VLLM_ASCEND_QSA_A6_GBSA_NATIVE"


@lru_cache(maxsize=1)
def _kernels():
    path = os.environ.get("VLLM_ASCEND_QSA_A6_GBSA_NATIVE_LIBRARY")
    if not path or os.environ.get("TASK_QUEUE_ENABLE") != "0":
        raise RuntimeError(f"{_ENABLE} requires a native library path and TASK_QUEUE_ENABLE=0")
    lib = ctypes.CDLL(path)
    lib.launch_gbsa.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_uint32] * 3 + [ctypes.c_void_p]
    lib.launch_gbsa.restype = ctypes.c_int
    lib.launch_gbsa_metadata_strided.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_uint32] * 5 + [ctypes.c_void_p]
    lib.launch_gbsa_metadata_strided.restype = ctypes.c_int
    return lib


def eligible(query, key, value, compact, table, output):
    return (
        get_current_hardware_profile().device_adaptor_family == DeviceAdaptorFamily.A6
        and query.shape[1:] == (12, 256)
        and key.ndim == 4
        and key.shape[1:] == (128, 1, 256)
        and value.shape == key.shape
        and output.shape == query.shape
        and all(t.dtype == torch.bfloat16 for t in (query, key, value, output))
        and query.is_contiguous()
        and output.is_contiguous()
        and key.stride() == value.stride()
        and key.stride()[1:] == (256, 256, 1)
        and key.stride(0) in (128 * 256, 2 * 128 * 256)
        and compact.dtype == table.dtype == torch.int32
        and compact.shape[1] == 515
        and table.is_contiguous()
    )


def run_native(query, key, value, compact, table, context, output):
    lib = _kernels()
    logger.info_once("QSA Prefill uses the Ascend C A6 1:1 GBSA backend.")
    rows = query.shape[0]
    page_stride_tokens = key.stride(0) // 256
    page_stride_groups = page_stride_tokens // 4
    capacity = (key.shape[0] - 1) * page_stride_tokens + 128
    compact = compact[:, :512].contiguous()
    padding = -table.numel() % 8
    if padding:
        table = torch.nn.functional.pad(table, (0, padding))
    selected = torch.empty_like(compact)
    counts = torch.empty((rows, 8), dtype=torch.int32, device=query.device)
    stream = torch_npu.npu.current_stream(query.device).npu_stream
    errs = lib.launch_gbsa_metadata_strided(
        compact.data_ptr(),
        table.data_ptr(),
        selected.data_ptr(),
        counts.data_ptr(),
        rows,
        context,
        table.numel(),
        page_stride_groups,
        64,
        stream,
    )
    if errs:
        raise RuntimeError(f"A6 GBSA metadata launch failed, ACL error {errs}")
    errs = lib.launch_gbsa(
        query.data_ptr(),
        key.data_ptr(),
        value.data_ptr(),
        selected.data_ptr(),
        counts.data_ptr(),
        output.data_ptr(),
        rows,
        capacity,
        64,
        stream,
    )
    if errs:
        raise RuntimeError(f"A6 GBSA launch failed, ACL error {errs}")


@lru_cache(maxsize=1)
def _decode_metadata_kernel():
    kernel = _kernels().launch_gbsa_decode_metadata
    kernel.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_uint32] * 6 + [ctypes.c_void_p]
    kernel.restype = ctypes.c_int
    return kernel


def native_decode_enabled():
    return os.environ.get("VLLM_ASCEND_QSA_A6_GBSA_NATIVE_DECODE") == "1"


def run_native_decode(query, key, value, compact, table, token_to_req, logical_positions, seq_lens, output):
    rows = query.shape[0]
    if not rows:
        return output

    if (
        compact.shape != (rows, 515)
        or table.ndim != 2
        or not table.numel()
        or token_to_req.numel() != rows
        or logical_positions.numel() != rows
        or not 0 < seq_lens.numel() <= table.shape[0]
    ):
        raise ValueError("Invalid row or page metadata for Ascend C GBSA Decode")
    table = table.to(torch.int32).contiguous()
    if not eligible(query, key, value, compact, table, output):
        raise ValueError(
            "Unsupported Ascend C GBSA Decode tensor layout: "
            + str(tuple((tuple(t.shape), t.stride(), str(t.dtype)) for t in (query, key, value, output)))
        )
    logger.info_once("QSA Decode uses the Ascend C A6 GBSA backend.")
    padded = -table.shape[1] % 8
    if padded:
        table = torch.nn.functional.pad(table, (0, padded), value=-1)

    compact = compact[:, :512].contiguous()
    selected = torch.empty_like(compact)
    counts = torch.empty((rows, 8), dtype=torch.int32, device=query.device)
    token_to_req = token_to_req.to(torch.int32).contiguous()
    logical_positions = logical_positions.to(torch.int32).contiguous()
    seq_lens = seq_lens.to(torch.int32).contiguous()
    page_stride_tokens = key.stride(0) // 256
    capacity = (key.shape[0] - 1) * page_stride_tokens + 128
    blocks = min(rows, 64)
    stream = torch_npu.npu.current_stream(query.device).npu_stream
    err = _decode_metadata_kernel()(
        compact.data_ptr(),
        table.data_ptr(),
        token_to_req.data_ptr(),
        logical_positions.data_ptr(),
        seq_lens.data_ptr(),
        selected.data_ptr(),
        counts.data_ptr(),
        rows,
        seq_lens.numel(),
        table.shape[1],
        page_stride_tokens // 4,
        key.shape[0],
        blocks,
        stream,
    )
    if err:
        raise RuntimeError(f"A6 GBSA Decode metadata launch failed, ACL error {err}")
    err = _kernels().launch_gbsa(
        query.data_ptr(),
        key.data_ptr(),
        value.data_ptr(),
        selected.data_ptr(),
        counts.data_ptr(),
        output.data_ptr(),
        rows,
        capacity,
        blocks,
        stream,
    )
    if err:
        raise RuntimeError(f"A6 GBSA Decode launch failed, ACL error {err}")
    return output


def timed_gbsa(backend, rows, context, fn, *args):
    path = os.environ.get("VLLM_ASCEND_QSA_GBSA_TIMING_FILE")
    if not path:
        return fn(*args)
    start = torch_npu.npu.Event(enable_timing=True)
    stop = torch_npu.npu.Event(enable_timing=True)
    start.record()
    result = fn(*args)
    stop.record()
    stop.synchronize()
    with Path(path).open("a", encoding="utf-8") as stream:
        stream.write(
            json.dumps({"backend": backend, "rows": rows, "context": context, "ms": start.elapsed_time(stop)}) + "\n"
        )
    return result
