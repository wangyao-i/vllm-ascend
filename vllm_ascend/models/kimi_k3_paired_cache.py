# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Paired MLA/indexer grouping with overlaid KDA state for Kimi K3.1.

Each full-history block id owns one main MLA page and one indexer page in
separate physical regions; KDA recurrent groups keep disjoint ids from the
same pool and overlay the main MLA region. v0.32 page-size unification
rejects the indexer's MLA-derived spec outright, so this planner produces
the groups before ``unify_kv_cache_spec_page_size`` can run.
"""

from dataclasses import replace

from vllm.logger import logger
from vllm.model_executor.models.utils import extract_layer_index
from vllm.utils.math_utils import cdiv
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheGroupSpec,
    KVCacheSpec,
    KVCacheTensor,
    MambaSpec,
    UniformTypeKVCacheSpecs,
)

from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec, AscendSFAIndexerCacheSpec
from vllm_ascend.utils import vllm_version_is

# vLLM main moved these helpers to kv_cache_planning after v0.32.0.
if vllm_version_is("0.32.0"):
    from vllm.v1.core.kv_cache_utils import create_kv_cache_group_specs, may_override_num_blocks
else:
    from vllm.v1.core.kv_cache_planning import create_kv_cache_group_specs, may_override_num_blocks


def _validate_paired_sfa_pages(specs) -> None:
    """Check the page geometry settled by the hybrid alignment in attn_utils.

    The main MLA page is the scheduling unit every recurrent checkpoint must
    cover: recurrent pages equal it after alignment, and their unpadded state
    must not exceed it.
    """
    main = [s for s in specs.values() if isinstance(s, AscendMLAAttentionSpec)]
    recurrent = [s for s in specs.values() if isinstance(s, MambaSpec)]
    if not main:
        raise ValueError("A paired SFA cache requires main MLA specs.")
    page = max(s.page_size_bytes for s in main)
    if any(s.page_size_bytes != page for s in main):
        raise ValueError("Paired SFA main pages must have identical geometry.")
    if any(s.page_size_bytes != page for s in recurrent):
        raise ValueError("Paired SFA recurrent pages must match the main MLA page size.")
    if any(replace(s, page_size_padded=None).page_size_bytes > page for s in recurrent):
        raise ValueError("The MLA token block must cover one recurrent checkpoint.")


def _make_kimi_cache_groups(
    full_history_specs: dict[str, KVCacheSpec],
    recurrent_specs: dict[str, MambaSpec],
    *,
    recurrent_group_size: int,
) -> list[KVCacheGroupSpec] | None:
    """One full-history group first, then balanced per-layer recurrent groups."""
    full_history = UniformTypeKVCacheSpecs.from_specs(full_history_specs)
    if full_history is None:
        return None
    groups = [KVCacheGroupSpec(list(full_history_specs), full_history)]
    names = list(recurrent_specs)
    count = cdiv(len(names), recurrent_group_size)
    recurrent_layers = [names[i::count] for i in range(count)]
    if recurrent_layers:
        groups.extend(create_kv_cache_group_specs(recurrent_specs, recurrent_layers))
    return groups


def paired_sfa_cache_groups(
    vllm_config,
    kv_cache_spec: dict[str, KVCacheSpec],
) -> list[KVCacheGroupSpec]:
    """Pair every sparse MLA layer with its indexer cache; KDA layers follow.

    The paired group shares one scheduler block table while the model runner
    allocates MLA and indexer as independent physical tensors. Raises on any
    unrecognized role instead of silently degrading the cache plan.
    """
    if vllm_config.scheduler_config.disable_hybrid_kv_cache_manager:
        raise ValueError("Paired SFA cache requires the hybrid KV cache manager.")
    _validate_paired_sfa_pages(kv_cache_spec)
    main = sorted(
        (n for n, s in kv_cache_spec.items() if isinstance(s, AscendMLAAttentionSpec)), key=extract_layer_index
    )
    indexer = sorted(
        (n for n, s in kv_cache_spec.items() if isinstance(s, AscendSFAIndexerCacheSpec)), key=extract_layer_index
    )
    if not main or [extract_layer_index(n) for n in main] != [extract_layer_index(n) for n in indexer]:
        raise ValueError("Every sparse MLA layer must own one matching indexer cache.")
    paired = {n: kv_cache_spec[n] for pair in zip(main, indexer) for n in pair}
    if len({s.block_size for s in paired.values()}) != 1:
        raise ValueError("Paired MLA and indexer must use the same local token block size.")
    recurrent = {n: s for n, s in kv_cache_spec.items() if isinstance(s, MambaSpec)}
    recurrent = {n: recurrent[n] for n in sorted(recurrent, key=extract_layer_index)}
    groups = _make_kimi_cache_groups(paired, recurrent, recurrent_group_size=len(main))
    if groups is None:
        raise ValueError("Paired SFA components must share full-attention block semantics.")
    if len(paired) + len(recurrent) != len(kv_cache_spec):
        raise ValueError("Unexpected cache role in paired SFA layout.")
    logger.info(
        "Using Kimi K3.1 paired SFA KV grouping: %d paired attention layers, followed by KDA groups %s",
        len(main),
        [len(group.layer_names) for group in groups[1:]],
    )
    return groups


def _layout(groups):
    full = next(
        g
        for g in groups
        if isinstance(g.kv_cache_spec, UniformTypeKVCacheSpecs)
        and any(isinstance(spec, AscendSFAIndexerCacheSpec) for spec in g.kv_cache_spec.kv_cache_specs.values())
    )
    specs = full.kv_cache_spec.kv_cache_specs
    main = [n for n in full.layer_names if isinstance(specs[n], AscendMLAAttentionSpec)]
    indexer = [n for n in full.layer_names if isinstance(specs[n], AscendSFAIndexerCacheSpec)]
    recurrent = [g for g in groups if isinstance(g.kv_cache_spec, MambaSpec)]
    main_page = next(specs[n].page_size_bytes for n in main)
    indexer_page = next(s.page_size_bytes for s in specs.values() if isinstance(s, AscendSFAIndexerCacheSpec))
    slots = max([len(main), *(len(g.layer_names) for g in recurrent)])
    return main, indexer, recurrent, main_page, indexer_page, slots


def paired_sfa_pool_bytes(groups) -> int:
    _, indexer, _, main_page, indexer_page, slots = _layout(groups)
    # Every pool id reserves one main MLA slot and one page per indexer layer;
    # recurrent groups overlay the main MLA region and cost nothing extra.
    return slots * main_page + len(indexer) * indexer_page


def paired_sfa_max_memory(vllm_config, groups) -> int:
    blocks = sum(
        (g.kv_cache_spec.max_memory_usage_bytes(vllm_config) + g.kv_cache_spec.page_size_bytes - 1)
        // g.kv_cache_spec.page_size_bytes
        for g in groups
    )
    return blocks * paired_sfa_pool_bytes(groups)


def paired_sfa_cache_config(
    vllm_config,
    kv_cache_groups,
    available_memory: int,
) -> KVCacheConfig:
    main_mla_names, indexer_names, kda_groups, main_page_size, indexer_page_size, num_main_slots = _layout(
        kv_cache_groups
    )
    pool_bytes = paired_sfa_pool_bytes(kv_cache_groups)
    num_blocks = may_override_num_blocks(vllm_config, available_memory // pool_bytes)
    backing_size = pool_bytes * num_blocks
    main_layer_size = main_page_size * num_blocks
    # Recurrent groups overlay the target MLA region. Their block ids are
    # disjoint, while the indexer always owns its own region after the
    # main slots.
    tensors = [
        KVCacheTensor(
            size=backing_size,
            layers=main_mla_names,
            offset=0,
            layer_stride=main_layer_size,
            block_stride=main_page_size,
        )
    ]
    for group in kda_groups:
        tensors.append(
            KVCacheTensor(
                size=backing_size,
                layers=group.layer_names,
                offset=0,
                layer_stride=main_layer_size,
                block_stride=main_page_size,
            )
        )
    offset = num_main_slots * main_layer_size
    indexer_layer_size = indexer_page_size * num_blocks
    tensors.append(
        KVCacheTensor(
            size=backing_size,
            layers=indexer_names,
            offset=offset,
            layer_stride=indexer_layer_size,
            block_stride=indexer_page_size,
        )
    )
    return KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=tensors,
        kv_cache_groups=kv_cache_groups,
        prefix_cache_retention_interval=vllm_config.cache_config.prefix_cache_retention_interval,
    )
