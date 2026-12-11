# Qwen3.8 Flash-Next Ascend C GBSA on A6

This example builds the standalone BF16 GBSA library for the Qwen3.8 Flash-Next TP2 path. Each rank uses 12 query heads, one KV head, head dimension 256, 128-token KV pages, and 4-token sparse groups. Both separate and interleaved K/V page strides are supported.

## Build

Use a CANN 9.3 development environment with the Ascend C CMake package and the
[ops-transformer](https://atomgit.com/cann/ops-transformer) BlockSparseAttention
sources for `dav-9201`. Point `BSA_KERNEL_ROOT` at
`attention/block_sparse_attention/op_kernel` in the matching source distribution.
The headers are an external build dependency. The validation build used
`arch92/kernel_utils.hpp` with SHA-256
`8a3114b753a1b31d9554a9c24be2a8f31c0fdd6a15fa3bee50b76a2b3a04d044`.

```bash
source /path/to/cann/set_env.sh
cmake -S examples/qwen38_a6_gbsa -B build/qwen38_a6_gbsa -DBSA_KERNEL_ROOT=/path/to/attention/block_sparse_attention/op_kernel
cmake --build build/qwen38_a6_gbsa -j 4
export VLLM_ASCEND_QSA_A6_GBSA_NATIVE_LIBRARY="$(realpath build/qwen38_a6_gbsa/libgbsa_arch92.so)"
export TASK_QUEUE_ENABLE=0
```

The library exposes separate Prefill and Decode metadata launchers and a shared
Cube/Vector attention launcher. Decode consumes device-resident per-row request
IDs and logical positions so ACL graph replay can reuse the graph with updated
metadata.

## Enable and validate

- `VLLM_ASCEND_QSA_A6_GBSA_NATIVE=1` selects native Prefill for eligible GBSA spans.
- `VLLM_ASCEND_QSA_A6_GBSA_FORCE_PREFILL=1` sends all Prefill chunks through native GBSA and rejects unsupported layouts.
- `VLLM_ASCEND_QSA_A6_GBSA_NATIVE_DECODE=1` enables native Decode for graph replay and mixed batches.
- `VLLM_ASCEND_QSA_A6_GBSA=1` selects the optional Triton implementation for eligible GBSA fallback spans. Leave it unset when testing native GBSA alone.
- `VLLM_ASCEND_QSA_LI_CANN_METADATA=1` selects metadata from the CANN operator package when its LightningIndexerV2 build is used.

On one idle A6 device, run `python examples/qwen38_a6_gbsa/verify_decode.py`.
It compares interleaved-page Decode against selected-KV attention in eager mode
and ACL graph replay with changed request metadata. It prints per-shape relative
L2 error and device event timings.

### Related operator fusions

- `VLLM_ASCEND_QWEN38_FUSE_PLE_LOOKUP=1` fuses vocabulary ownership, MXFP8
  table and scale lookup, dequantization, and masked output on each rank. ETP
  reduction uses the existing collective.
- `VLLM_ASCEND_FUSE_GDN_PREPARE=1` fuses TP-local packed projection preparation
  with zero-initialization of the GDN output. The recurrent and chunk kernels
  follow the existing dispatcher.

Both switches default to off. The fused paths still require A6 compilation
and end-to-end model validation.

For symmetric TP1 Qwen4Exp PD, set `qsa_equal_tp_nhd: true` under
`MooncakeConnectorV2`'s `kv_connector_extra_config`. Both sides must declare
TP1, and PP/PCP/DCP must also be 1. The transfer preserves the original NHD
bytes in each complete block.
