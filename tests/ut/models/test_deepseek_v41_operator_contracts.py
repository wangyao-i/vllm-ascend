# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import ast
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]


def test_deepseek_v41_model_call_sites_use_compiled_operator_layouts():
    """Keep framework call sites aligned with the operator PR contracts."""
    source = ast.parse((REPO_ROOT / "vllm_ascend/attention/dsa_v41.py").read_text())
    calls = [
        node
        for node in ast.walk(source)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in ("npu_sparse_flash_mla", "npu_sparse_flash_mla_metadata")
    ]
    assert len(calls) == 2
    for call in calls:
        layouts = {kw.arg: ast.literal_eval(kw.value) for kw in call.keywords if kw.arg in ("layout_q", "layout_kv")}
        assert layouts == {"layout_q": "TND", "layout_kv": "PA_BBND"}

    source = ast.parse((REPO_ROOT / "vllm_ascend/models/deepseek_v41/indexer.py").read_text())
    common = next(
        node.value
        for node in ast.walk(source)
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "common" for target in node.targets)
    )
    assert isinstance(common, ast.Call)
    layouts = {kw.arg: ast.literal_eval(kw.value) for kw in common.keywords if kw.arg in ("layout_q", "layout_k")}
    assert layouts == {"layout_q": "TND", "layout_k": "PA_BBND"}


def test_in_place_weight_reloads_invalidate_derived_caches():
    """Reload paths keep the Parameter object, so they must drop value caches.

    ``param.data.copy_`` (loader), ``get_parameter(name).copy_`` (sleep/wake) and
    the RL weight-transfer engine all write into the existing storage; a cache
    keyed on tensor identity or ``data_ptr`` cannot notice, so the model/worker
    hooks below are the contract that keeps ``_padded_hc_fn`` correct.
    """
    model = ast.parse((REPO_ROOT / "vllm_ascend/models/deepseek_v41/model.py").read_text())
    layer_class = next(
        node for node in model.body if isinstance(node, ast.ClassDef) and node.name == "DeepseekV41DecoderLayer"
    )
    model_class = next(
        node for node in model.body if isinstance(node, ast.ClassDef) and node.name == "AscendDeepseekV41LLMForCausalLM"
    )
    assert any(isinstance(node, ast.FunctionDef) and node.name == "reset_hc_pre_cache" for node in layer_class.body)
    reset_hooks = [
        node
        for node in model_class.body
        if isinstance(node, ast.FunctionDef) and node.name == "reset_weight_dependent_caches"
    ]
    assert reset_hooks
    loader = next(
        node for node in model_class.body if isinstance(node, ast.FunctionDef) and node.name == "_load_model_weights"
    )
    # ``load_weights`` delegates to this sink on every branch, so the reset lives here.
    assert "reset_weight_dependent_caches()" in ast.unparse(loader)

    worker = ast.parse((REPO_ROOT / "vllm_ascend/worker/worker.py").read_text())
    worker_class = next(node for node in worker.body if isinstance(node, ast.ClassDef) and node.name == "NPUWorker")
    restore = next(
        node
        for node in worker_class.body
        if isinstance(node, ast.FunctionDef) and node.name == "_restore_sleep_parameters"
    )
    assert "_reset_weight_dependent_caches(model)" in ast.unparse(restore)
    update_weights = next(
        node for node in worker_class.body if isinstance(node, ast.FunctionDef) and node.name == "update_weights"
    )
    assert "_reset_weight_dependent_caches" in ast.unparse(update_weights)
    finish = next(
        node for node in worker_class.body if isinstance(node, ast.FunctionDef) and node.name == "finish_weight_update"
    )
    # Layerwise postprocessing is the last write, so the refresh must follow it.
    assert "_reset_weight_dependent_caches" in ast.unparse(finish)


def test_compressor_call_sites_use_compiled_modes():
    for filename, count in (("models/deepseek_v4/compressor.py", 1),):
        source = ast.parse((REPO_ROOT / "vllm_ascend" / filename).read_text())
        calls = [
            node
            for node in ast.walk(source)
            if isinstance(node, ast.Call) and ast.unparse(node.func) == "torch.ops._C_ascend.compressor"
        ]
        assert len(calls) == count
        for call in calls:
            modes = {
                kw.arg: ast.literal_eval(kw.value) for kw in call.keywords if kw.arg in ("rotary_mode", "cache_mode")
            }
            assert modes == {"rotary_mode": 2, "cache_mode": 1}
