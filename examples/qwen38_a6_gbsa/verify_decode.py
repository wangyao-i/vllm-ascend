# SPDX-License-Identifier: Apache-2.0
"""Exercise BF16 decode and metadata changes on the same captured NPU graph."""

import json
from functools import partial

import torch
import torch_npu  # noqa: F401
from torch_npu.npu import NPUGraph, graph

from vllm_ascend.models.qwen4_exp.gbsa_a6_native import run_native_decode
from vllm_ascend.models.qwen4_exp.selected_decode import selected_decode


def inputs(rows, phase):
    req_count, pages = 4, 133
    lengths = torch.tensor([16384, 12107, 7741, 4100], dtype=torch.int32).roll(phase)
    req = (torch.arange(rows, dtype=torch.int32) + phase) % req_count
    position = lengths[req.long()] - torch.arange(rows, dtype=torch.int32) % 4
    req[-1] = -1
    if rows >= 8:
        position[-2] = -1
    # Include positions before the end and positions clamped to the active length.
    full = ((position + 1).maximum(torch.zeros_like(position)) // 4).clamp_min(1)
    offsets = torch.arange(512, dtype=torch.int32)
    groups = (offsets * 17 + torch.arange(rows, dtype=torch.int32)[:, None] * (3 + phase)) % full[:, None]
    groups[::3, 5] = -1
    compact = torch.full((rows, 2051), -1, dtype=torch.int32)
    compact[:, :512] = groups
    table = torch.stack([torch.randperm(pages, dtype=torch.int32) for _ in range(req_count)])
    return tuple(x.npu() for x in (compact, table, req, position, lengths))


def compare(label, rows, native, expected):
    torch.npu.synchronize()
    assert native.isfinite().all().item()
    delta = native.float() - expected.float()
    rel = (delta.norm() / expected.float().norm().clamp_min(1e-10)).item()
    print(json.dumps(dict(stage=label, rows=rows, rel_l2=rel, max_abs=delta.abs().max().item())), flush=True)
    assert rel < 0.01
    assert native[-1].count_nonzero().item() == 0


def bench(fn):
    for _ in range(3):
        fn()
    torch.npu.synchronize()
    start = torch.npu.Event(enable_timing=True)
    end = torch.npu.Event(enable_timing=True)
    start.record()
    for _ in range(30):
        fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / 30


@torch.inference_mode()
def main():
    torch.manual_seed(27)
    torch.npu.set_device(0)
    torch.set_num_threads(1)
    print("NPU initialized", flush=True)
    store = torch.randn((133, 2, 128, 1, 256), dtype=torch.bfloat16).npu()
    key, value = store[:, 0], store[:, 1]
    for rows in (4, 16, 32):
        static = inputs(rows, 0)
        query = torch.randn((rows, 12, 256), dtype=torch.bfloat16).npu()
        actual = torch.empty_like(query)
        expected = torch.empty_like(query)
        args = (query, key, value, static[0][:, :515], *static[1:])
        run_native = partial(run_native_decode, *args, actual)
        run_ref = partial(selected_decode, *args, expected)
        run_native()
        run_ref()
        compare("eager", rows, actual, expected)
        print(json.dumps(dict(rows=rows, native_ms=bench(run_native), selected_ms=bench(run_ref))), flush=True)
        captured = NPUGraph()
        with graph(captured):
            run_native()
        for phase in (1, 2):
            for dest, src in zip(static, inputs(rows, phase)):
                dest.copy_(src)
            captured.replay()
            run_ref()
            compare(f"aclgraph-{phase}", rows, actual, expected)
        print(json.dumps(dict(rows=rows, native_graph_ms=bench(captured.replay))), flush=True)


if __name__ == "__main__":
    main()
