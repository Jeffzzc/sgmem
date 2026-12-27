"""Preflight doctor for sgmem: versions, model config, TP support, GPU/NVML,
allocator/snapshot API and launch flags. Does not start an inference server."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

from sgmem import common


def _check_snapshot_api() -> dict:
    try:
        import torch
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}
    out = {
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "cuda_initialized_after_probe": bool(torch.cuda.is_initialized()),
        "allocator_backend": None,
        "memory_snapshot": hasattr(torch.cuda, "memory_snapshot"),
        "record_memory_history": hasattr(torch.cuda.memory, "_record_memory_history"),
        "snapshot": hasattr(torch.cuda.memory, "_snapshot"),
        "record_memory_history_params": [],
        "snapshot_fields_note": "segments[].segment_pool_id/blocks[].state(active_allocated|active_awaiting_free|inactive)/requested_size; device_traces[].action/addr/size/time_us/pool_id/frames",
        "stacks_python_supported": False,
    }
    try:
        out["allocator_backend"] = torch.cuda.memory.get_allocator_backend()
    except Exception as exc:
        out["allocator_backend"] = f"error: {exc}"
    try:
        import inspect

        sig = inspect.signature(torch.cuda.memory._record_memory_history)
        out["record_memory_history_params"] = list(sig.parameters.keys())
        out["stacks_python_supported"] = "stacks" in sig.parameters
    except Exception:
        pass
    out["cuda_initialized_after_probe"] = bool(torch.cuda.is_initialized())
    return out


def run_doctor(model_path: str) -> dict:
    runtime = common.collect_runtime_info(model_path=model_path, check_help=True)
    model_info = runtime.get("model") or {}
    nvml = common.nvml_driver_and_gpus()
    snapshot_api = _check_snapshot_api()
    warnings = []
    if model_path and not model_info.get("exists"):
        warnings.append(
            f"requested model path missing: {model_path}; sgmem does not silently substitute models"
        )
    cfg = model_info.get("config") or {}
    attn_expected = None
    caps = {
        tuple(g.get("compute_capability") or [])
        for g in nvml.get("gpus", []) or []
        if g.get("compute_capability")
    }
    has_flashinfer = importlib.util.find_spec("flashinfer") is not None
    if cfg.get("architectures"):
        if any("Qwen3" in str(a) for a in cfg.get("architectures", [])):
            if (9, 0) in caps:
                attn_expected = "fa3 (Hopper default) / flashinfer fallback"
            elif any(c[0] >= 10 for c in caps if len(c) == 2):
                attn_expected = "trtllm_mha/fa4 or flashinfer (SM100)"
            elif has_flashinfer:
                attn_expected = "flashinfer (SM80 auto default; Qwen3 sets SGLANG_FLASHINFER_WORKSPACE_SIZE=512MiB)"
            else:
                attn_expected = "triton (flashinfer unavailable)"
    visible = []
    for g in nvml.get("gpus", []) or []:
        visible.append(
            {
                "index": g.get("index"),
                "name": g.get("name"),
                "uuid": g.get("uuid"),
                "total_bytes": g.get("total_bytes"),
                "free_bytes": g.get("free_bytes"),
                "used_bytes": g.get("used_bytes"),
                "idle": (g.get("used_bytes") or 0) <= 1024 * 1024 * 1024,
                "compute_capability": g.get("compute_capability"),
            }
        )
    result = {
        "ok": bool(visible) and not nvml.get("error") and (not model_path or bool(model_info.get("exists"))),
        "sgmem_version": common.SG_VERSION,
        "model": {
            "requested_path": model_path,
            "exists": model_info.get("exists"),
            "config": cfg,
            "weight_bytes": model_info.get("weight_bytes"),
            "tensor_parallel": model_info.get("tensor_parallel"),
            "tokenizer_files": model_info.get("tokenizer_files"),
        },
        "gpus": {
            "count": len(visible),
            "driver_version": nvml.get("driver_version"),
            "cuda_driver_version": nvml.get("cuda_driver_version"),
            "nvml_version": nvml.get("nvml_version"),
            "driver_reserved_supported": nvml.get("driver_reserved_supported"),
            "devices": visible,
            "error": nvml.get("error"),
        },
        "runtime": {
            "python": runtime.get("python"),
            "python_executable": runtime.get("python_executable"),
            "sglang_version": runtime.get("sglang_version"),
            "sglang_import_path": runtime.get("sglang_import_path"),
            "git": runtime.get("git"),
            "torch_version": runtime.get("torch_version"),
            "torch_cuda_version": runtime.get("torch_cuda_version"),
            "torch_import_path": runtime.get("torch_import_path"),
            "torch_allocator_backend": runtime.get("torch_allocator_backend"),
            "pytorch_cuda_alloc_conf": runtime.get("pytorch_cuda_alloc_conf"),
            "kvcached": runtime.get("kvcached"),
            "nccl_available": runtime.get("nccl_available"),
            "cuda_visible_devices": runtime.get("cuda_visible_devices"),
            "cuda_device_order": runtime.get("cuda_device_order"),
            "launch_server_help": runtime.get("launch_server_help"),
        },
        "snapshot_api": snapshot_api,
        "attention_backend_expected": attn_expected,
        "communication_backend": "NCCL (torch.distributed) + SGLang custom all-reduce when NVLink/world_size>1; external native buffers remain in residual E",
        "warnings": warnings,
    }
    return result


def main(args) -> int:
    result = run_doctor(args.model)
    if getattr(args, "native", False):
        from sgmem.native.workflow import prepare
        try:
            result["native"] = prepare()
        except Exception as exc:
            result["native"] = {"status": "failed", "error": str(exc)}
            result["ok"] = False
    text = json.dumps(common.sanitize(result), indent=2)
    if getattr(args, "out", None):
        common.atomic_write_json(Path(args.out), result)
    print(text)
    return int(not result["ok"])
