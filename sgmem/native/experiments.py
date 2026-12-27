"""Standalone component microbenchmarks for native CUDA attribution.

Runs each experiment at least three times (default), with NVML + native CUPTI
collection.  Results are stored under results/native/experiments/<name>/.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

from sgmem import common
from sgmem.native import attribute as native_attr
from sgmem.native import bench_utils
from sgmem.native import parse as native_parse

ROOT = Path(__file__).resolve().parents[2]
BENCH_DIR = Path(__file__).resolve().parent / "bench"
EXP_ROOT = ROOT / "results" / "native" / "experiments"


def _write_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = []
    seen = set()
    for r in rows:
        for k in r.keys():
            if k not in seen:
                seen.add(k)
                fields.append(k)
    if not fields:
        fields = ["empty"]
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            out = {}
            for k in fields:
                v = r.get(k, "")
                if isinstance(v, (dict, list)):
                    v = json.dumps(v, ensure_ascii=False)
                out[k] = v
            w.writerow(out)


def _median(vals):
    vals = sorted(v for v in vals if v is not None)
    if not vals:
        return None
    n = len(vals)
    return vals[n // 2] if n % 2 else (vals[n // 2 - 1] + vals[n // 2]) / 2.0


def _phase(nvml_analysis, gpu, phase, key="delta_vs_baseline_bytes"):
    g = (nvml_analysis.get("gpus") or {}).get(str(gpu)) or (nvml_analysis.get("gpus") or {}).get(gpu)
    if not g:
        return None
    return (g.get("phases") or {}).get(phase, {}).get(key)


def _native_phase(native, phase):
    if not native or "phases" not in native:
        return {}
    return (native.get("phases") or {}).get(phase) or {}


def run_context_bench(reps: int = 3, out_root: Path | None = None, use_collector: bool = True):
    out_root = out_root or (EXP_ROOT / "pure_cuda_context")
    out_root.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(1, reps + 1):
        rep_dir = out_root / f"rep{i}"
        if rep_dir.exists():
            import shutil

            shutil.rmtree(rep_dir)
        marker = rep_dir / "markers.jsonl"
        rep_dir.mkdir(parents=True, exist_ok=True)
        cmd = [str(BENCH_DIR / "context_bench"), str(marker), "8"]
        res = bench_utils.run_single_process_bench(
            out_dir=rep_dir,
            cmd=cmd,
            gpus=[0],
            collector=use_collector,
        )
        nv = res.get("nvml") or {}
        g = (nv.get("gpus") or {}).get(0) or (nv.get("gpus") or {}).get("0") or {}
        nat = res.get("native") or {}
        ctx_phase = _native_phase(nat, "context_ready")
        stream_phase = _native_phase(nat, "stream_event_ready")
        ctx_direct = ctx_phase.get("active_total_bytes", 0)
        stream_direct = stream_phase.get("active_total_bytes", 0)
        row = {
            "experiment": "pure_cuda_context",
            "variant": "context+8streams+8events",
            "rep": i,
            "returncode": res.get("returncode"),
            "gpu": 0,
            "gpu_uuid": g.get("uuid") or "",
            "baseline_used_median_bytes": g.get("baseline_used_median_bytes"),
            "nvml_context_ready_delta_bytes": (g.get("phases") or {}).get("context_ready", {}).get("delta_vs_baseline_bytes"),
            "nvml_stream_event_ready_delta_bytes": (g.get("phases") or {}).get("stream_event_ready", {}).get("delta_vs_baseline_bytes"),
            "nvml_peak_delta_bytes": g.get("peak_delta_vs_baseline_bytes"),
            "nvml_post_exit_delta_bytes": g.get("post_exit_delta_vs_baseline_bytes"),
            "post_exit_free_median_bytes": g.get("post_exit_free_median_bytes"),
            "direct_context_ready_active_bytes": ctx_direct,
            "direct_stream_event_active_bytes": stream_direct,
            "opaque_context_bytes": (
                ((g.get("phases") or {}).get("context_ready", {}).get("delta_vs_baseline_bytes") or 0) - (ctx_direct or 0)
                if use_collector
                else None
            ),
            "opaque_stream_event_extra_bytes": (
                (((g.get("phases") or {}).get("stream_event_ready", {}).get("delta_vs_baseline_bytes") or 0) - (stream_direct or 0))
                - (((g.get("phases") or {}).get("context_ready", {}).get("delta_vs_baseline_bytes") or 0) - (ctx_direct or 0))
                if use_collector
                else None
            ),
            "direct_context_by_source": json.dumps(ctx_phase.get("active_by_source") or {}),
            "collector_status": "on" if use_collector else "off",
            "notes": "opaque_context = NVML context delta - direct native allocations active at context_ready; evidence grade C",
        }
        rows.append(row)
    _write_csv(out_root / "summary.csv", rows)
    (out_root / "summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return rows


def run_pytorch_init_bench(reps: int = 3, out_root: Path | None = None):
    out_root = out_root or (EXP_ROOT / "pytorch_cuda_init")
    out_root.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(1, reps + 1):
        rep_dir = out_root / f"rep{i}"
        if rep_dir.exists():
            import shutil

            shutil.rmtree(rep_dir)
        rep_dir.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, str(BENCH_DIR / "pytorch_init_bench.py")]
        res = bench_utils.run_single_process_bench(out_dir=rep_dir, cmd=cmd, gpus=[0], collector=True)
        nv = res.get("nvml") or {}
        g = (nv.get("gpus") or {}).get(0) or {}
        nat = res.get("native") or {}
        p_ctx = _native_phase(nat, "context_ready")
        p_stream = _native_phase(nat, "stream_event_ready")
        p_op = _native_phase(nat, "after_first_op")
        ctx_direct = p_ctx.get("active_total_bytes", 0)
        stream_direct = p_stream.get("active_total_bytes", 0)
        op_direct = p_op.get("active_total_bytes", 0)
        nv_ctx = (g.get("phases") or {}).get("context_ready", {}).get("delta_vs_baseline_bytes")
        nv_stream = (g.get("phases") or {}).get("stream_event_ready", {}).get("delta_vs_baseline_bytes")
        nv_op = (g.get("phases") or {}).get("after_first_op", {}).get("delta_vs_baseline_bytes")
        rows.append(
            {
                "experiment": "pytorch_cuda_init",
                "variant": "torch.cuda.init + stream/event + first tiny op",
                "rep": i,
                "returncode": res.get("returncode"),
                "gpu": 0,
                "gpu_uuid": g.get("uuid") or "",
                "baseline_used_median_bytes": g.get("baseline_used_median_bytes"),
                "nvml_context_ready_delta_bytes": nv_ctx,
                "nvml_stream_event_ready_delta_bytes": nv_stream,
                "nvml_after_first_op_delta_bytes": nv_op,
                "nvml_post_exit_delta_bytes": g.get("post_exit_delta_vs_baseline_bytes"),
                "direct_context_ready_active_bytes": ctx_direct,
                "direct_stream_event_active_bytes": stream_direct,
                "direct_after_first_op_active_bytes": op_direct,
                "opaque_context_bytes": (nv_ctx - ctx_direct) if (nv_ctx is not None) else None,
                "opaque_stream_event_bytes": (nv_stream - stream_direct) if (nv_stream is not None) else None,
                "opaque_after_first_op_bytes": (nv_op - op_direct) if (nv_op is not None) else None,
                "first_op_opaque_increment_bytes": (
                    ((nv_op or 0) - (nv_stream or 0)) - ((op_direct or 0) - (stream_direct or 0))
                ),
                "direct_context_by_component": json.dumps(p_ctx.get("active_by_component") or {}),
                "direct_context_by_source": json.dumps(p_ctx.get("active_by_source") or {}),
                "direct_after_first_op_by_component": json.dumps(p_op.get("active_by_component") or {}),
                "direct_after_first_op_by_source": json.dumps(p_op.get("active_by_source") or {}),
                "direct_after_first_op_top": json.dumps(p_op.get("active_allocations_top") or []),
                "notes": "PyTorch full CUDA runtime baseline: torch.cuda.init lazily defers context; Stream/Event creates full context; first tiny op captures lazy runtime/driver overhead; all differential/opaque evidence grade C",
            }
        )
    _write_csv(out_root / "summary.csv", rows)
    (out_root / "summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return rows


def run_module_bench(reps: int = 3, out_root: Path | None = None):
    out_root = out_root or (EXP_ROOT / "cuda_module_loading")
    out_root.mkdir(parents=True, exist_ok=True)
    rows = []
    for mode in ("LAZY", "EAGER"):
        for i in range(1, reps + 1):
            rep_dir = out_root / f"{mode.lower()}_rep{i}"
            if rep_dir.exists():
                import shutil

                shutil.rmtree(rep_dir)
            rep_dir.mkdir(parents=True, exist_ok=True)
            marker = rep_dir / "markers.jsonl"
            cmd = [str(BENCH_DIR / "module_kernel_bench"), str(marker)]
            res = bench_utils.run_single_process_bench(
                out_dir=rep_dir,
                cmd=cmd,
                gpus=[0],
                collector=True,
                env_extra={"CUDA_MODULE_LOADING": mode},
            )
            nv = res.get("nvml") or {}
            g = (nv.get("gpus") or {}).get(0) or {}
            nat = res.get("native") or {}
            p_ctx = _native_phase(nat, "context_ready")
            p_after = _native_phase(nat, "after_kernel_launch")
            modules = [e for e in (nat.get("resource_events") or []) if e.get("event") == "module_loaded"]
            total_cubin = sum(int(e.get("cubin_size") or 0) for e in modules)
            nv_ctx = (g.get("phases") or {}).get("context_ready", {}).get("delta_vs_baseline_bytes")
            nv_after = (g.get("phases") or {}).get("after_kernel_launch", {}).get("delta_vs_baseline_bytes")
            direct_ctx = p_ctx.get("active_total_bytes", 0)
            direct_after = p_after.get("active_total_bytes", 0)
            rows.append(
                {
                    "experiment": "cuda_module_loading",
                    "variant": f"CUDA_MODULE_LOADING={mode}",
                    "rep": i,
                    "returncode": res.get("returncode"),
                    "gpu": 0,
                    "gpu_uuid": g.get("uuid") or "",
                    "baseline_used_median_bytes": g.get("baseline_used_median_bytes"),
                    "nvml_context_ready_delta_bytes": nv_ctx,
                    "nvml_after_kernel_launch_delta_bytes": nv_after,
                    "nvml_peak_delta_bytes": g.get("peak_delta_vs_baseline_bytes"),
                    "nvml_post_exit_delta_bytes": g.get("post_exit_delta_vs_baseline_bytes"),
                    "direct_context_ready_active_bytes": direct_ctx,
                    "direct_after_kernel_launch_active_bytes": direct_after,
                    "module_loaded_event_count": len(modules),
                    "module_cubin_bytes_reported": total_cubin,
                    "module_loaded_events": json.dumps(modules[:12]),
                    "opaque_module_loading_bytes": (
                        ((nv_after or 0) - (nv_ctx or 0)) - ((direct_after or 0) - (direct_ctx or 0))
                    ),
                    "notes": "module_loaded events give resource count and cubin sizes, not driver-internal module memory; opaque_module_loading is controlled differential vs context phase",
                }
            )
    _write_csv(out_root / "summary.csv", rows)
    (out_root / "summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return rows


def run_cublas_bench(reps: int = 3, out_root: Path | None = None):
    out_root = out_root or (EXP_ROOT / "cublas_cublaslt")
    out_root.mkdir(parents=True, exist_ok=True)
    rows = []
    configs = [
        ("default", {}),
        ("CUBLAS_WORKSPACE_CONFIG=:4096:8", {"CUBLAS_WORKSPACE_CONFIG": ":4096:8"}),
        ("CUBLAS_WORKSPACE_CONFIG=:16:8", {"CUBLAS_WORKSPACE_CONFIG": ":16:8"}),
    ]
    for variant, cfg_env in configs:
        nreps = reps
        for i in range(1, nreps + 1):
            rep_dir = out_root / f"{variant.replace('=', '_').replace(':', '_').replace(' ', '_')}_rep{i}"
            if rep_dir.exists():
                import shutil

                shutil.rmtree(rep_dir)
            rep_dir.mkdir(parents=True, exist_ok=True)
            cmd = [sys.executable, str(BENCH_DIR / "cublas_bench.py")]
            res = bench_utils.run_single_process_bench(
                out_dir=rep_dir,
                cmd=cmd,
                gpus=[0],
                collector=True,
                env_extra=cfg_env,
            )
            nv = res.get("nvml") or {}
            g = (nv.get("gpus") or {}).get(0) or {}
            nat = res.get("native") or {}
            p_ctx = _native_phase(nat, "context_ready")
            p_after = _native_phase(nat, "after_matmul")
            hooks = nat.get("cublas_hooks") or []
            ws_hooks = [h for h in hooks if int(h.get("workspace_size") or 0) > 0]
            direct_after = p_after.get("active_total_bytes", 0)
            direct_ctx = p_ctx.get("active_total_bytes", 0)
            nv_after = (g.get("phases") or {}).get("after_matmul", {}).get("delta_vs_baseline_bytes")
            nv_ctx = (g.get("phases") or {}).get("context_ready", {}).get("delta_vs_baseline_bytes")
            rows.append(
                {
                    "experiment": "cublas_cublaslt",
                    "variant": variant,
                    "rep": i,
                    "returncode": res.get("returncode"),
                    "gpu": 0,
                    "gpu_uuid": g.get("uuid") or "",
                    "baseline_used_median_bytes": g.get("baseline_used_median_bytes"),
                    "nvml_context_ready_delta_bytes": nv_ctx,
                    "nvml_after_matmul_delta_bytes": nv_after,
                    "nvml_post_exit_delta_bytes": g.get("post_exit_delta_vs_baseline_bytes"),
                    "direct_context_active_bytes": direct_ctx,
                    "direct_after_matmul_active_bytes": direct_after,
                    "direct_increment_bytes": (direct_after or 0) - (direct_ctx or 0),
                    "direct_after_by_component": json.dumps(p_after.get("active_by_component") or {}),
                    "direct_after_by_source": json.dumps(p_after.get("active_by_source") or {}),
                    "hook_call_count": len(hooks),
                    "hooks_summary": json.dumps(
                        [
                            {
                                "api": h.get("api"),
                                "site": h.get("site"),
                                "workspace_size": h.get("workspace_size"),
                                "workspace_ptr": h.get("workspace_ptr"),
                                "handle": h.get("handle"),
                                "m": h.get("m"),
                                "n": h.get("n"),
                                "k": h.get("k"),
                                "result": h.get("result"),
                            }
                            for h in hooks
                        ]
                    ),
                    "max_hook_workspace_size": max([int(h.get("workspace_size") or 0) for h in hooks] or [0]),
                    "opaque_after_matmul_increment_bytes": (
                        ((nv_after or 0) - (nv_ctx or 0)) - ((direct_after or 0) - (direct_ctx or 0))
                    ),
                    "notes": "cuBLAS hooks track handle create/destroy, SetStream, SetWorkspace, GemmEx and cublasLtMatmul; native allocations attributed by CUPTI source libcublas/libcublasLt",
                }
            )
    _write_csv(out_root / "summary.csv", rows)
    (out_root / "summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return rows


def run_graph_bench(reps: int = 3, out_root: Path | None = None):
    out_root = out_root or (EXP_ROOT / "cuda_graph")
    out_root.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(1, reps + 1):
        rep_dir = out_root / f"rep{i}"
        if rep_dir.exists():
            import shutil

            shutil.rmtree(rep_dir)
        rep_dir.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, str(BENCH_DIR / "graph_bench.py")]
        res = bench_utils.run_single_process_bench(out_dir=rep_dir, cmd=cmd, gpus=[0], collector=True)
        nv = res.get("nvml") or {}
        g = (nv.get("gpus") or {}).get(0) or {}
        nat = res.get("native") or {}
        p_ctx = _native_phase(nat, "context_ready")
        p_before = _native_phase(nat, "before_capture")
        p_cap = _native_phase(nat, "graph_captured")
        p_replay = _native_phase(nat, "graph_replayed")
        p_trim = _native_phase(nat, "graph_destroyed_trimmed")
        # parse marker details graph attrs
        attrs = {}
        markers = res.get("markers") or []
        for m in markers:
            if m.get("phase") in ("context_ready", "graph_captured", "graph_replayed", "graph_destroyed_trimmed", "before_exit"):
                try:
                    d = json.loads(m.get("detail") or "{}")
                    if "graph_attrs" in d:
                        attrs[m["phase"]] = d["graph_attrs"]
                except Exception:
                    pass
        gpu_markers = g.get("phases") or {}
        nv_ctx = (gpu_markers.get("context_ready") or {}).get("delta_vs_baseline_bytes")
        nv_before = (gpu_markers.get("before_capture") or {}).get("delta_vs_baseline_bytes")
        nv_cap = (gpu_markers.get("graph_captured") or {}).get("delta_vs_baseline_bytes")
        nv_rep = (gpu_markers.get("graph_replayed") or {}).get("delta_vs_baseline_bytes")
        nv_trim = (gpu_markers.get("graph_destroyed_trimmed") or {}).get("delta_vs_baseline_bytes")
        resources = nat.get("resource_events") or []
        ev_counts = defaultdict(int)
        for e in resources:
            ev_counts[e.get("event")] += 1
        # torch snapshot private pool bytes
        snap_path = rep_dir / "torch_snapshot_graph_live.json"
        private_total = 0
        private_active = 0
        private_inactive = 0
        private_blocks = 0
        private_pool_ids = []
        if snap_path.exists():
            try:
                snap = json.loads(snap_path.read_text())
                for seg in snap.get("segments") or []:
                    pid_json = seg.get("segment_pool_id")
                    if isinstance(pid_json, str):
                        try:
                            pid_json = json.loads(pid_json)
                        except Exception:
                            pass
                    # Default pool is [0, 0]; standalone Torch CUDAGraph private pool
                    # appears as [1, 0] in PyTorch 2.13, SGLang snapshot as [0, 1].
                    is_private = isinstance(pid_json, (list, tuple)) and list(pid_json) != [0, 0]
                    if is_private:
                        private_total += int(seg.get("total_size") or 0)
                        private_active += int(seg.get("allocated_size") or 0)
                        private_inactive += max(0, int(seg.get("total_size") or 0) - int(seg.get("allocated_size") or 0))
                        private_blocks += len(seg.get("blocks") or [])
                        private_pool_ids.append(pid_json)
            except Exception:
                pass
        direct_before = p_before.get("active_total_bytes", 0)
        direct_cap = p_cap.get("active_total_bytes", 0)
        direct_rep = p_replay.get("active_total_bytes", 0)
        direct_trim = p_trim.get("active_total_bytes", 0)
        rows.append(
            {
                "experiment": "cuda_graph",
                "variant": "torch.cuda.CUDAGraph capture/replay/destroy+trim",
                "rep": i,
                "returncode": res.get("returncode"),
                "gpu": 0,
                "gpu_uuid": g.get("uuid") or "",
                "baseline_used_median_bytes": g.get("baseline_used_median_bytes"),
                "nvml_context_ready_delta_bytes": nv_ctx,
                "nvml_before_capture_delta_bytes": nv_before,
                "nvml_graph_captured_delta_bytes": nv_cap,
                "nvml_graph_replayed_delta_bytes": nv_rep,
                "nvml_graph_destroyed_trimmed_delta_bytes": nv_trim,
                "nvml_post_exit_delta_bytes": g.get("post_exit_delta_vs_baseline_bytes"),
                "direct_context_active_bytes": p_ctx.get("active_total_bytes", 0),
                "direct_before_capture_active_bytes": direct_before,
                "direct_graph_captured_active_bytes": direct_cap,
                "direct_graph_replayed_active_bytes": direct_rep,
                "direct_graph_destroyed_active_bytes": direct_trim,
                "direct_after_capture_by_component": json.dumps(p_cap.get("active_by_component") or {}),
                "direct_after_capture_by_source": json.dumps(p_cap.get("active_by_source") or {}),
                "torch_graph_private_pool_bytes_from_snapshot": private_total,
                "torch_graph_private_pool_active_bytes": private_active,
                "torch_graph_private_pool_inactive_bytes": private_inactive,
                "torch_graph_private_pool_ids": json.dumps(private_pool_ids),
                "torch_graph_private_pool_block_count": private_blocks,
                "graph_memory_attributes": json.dumps(attrs),
                "resource_event_counts": json.dumps(dict(ev_counts)),
                "graph_capture_opaque_increment_bytes": (
                    ((nv_cap or 0) - (nv_before or 0)) - ((direct_cap or 0) - (direct_before or 0))
                ),
                "pre_capture_work_opaque_bytes": (
                    ((nv_before or 0) - (nv_ctx or 0)) - ((direct_before or 0) - (p_ctx.get("active_total_bytes", 0) or 0))
                ),
                "notes": "CUDA graph memory attributes from cudaDeviceGetGraphMemAttribute are device graph memory pool attributes, NOT all graph-executable internal memory. graph_capture_opaque_increment_bytes = (NVML captured - NVML before_capture) - (direct active captured - direct active before_capture); pre_capture_work_opaque_bytes is separate first-kernel/PyTorch runtime opaque, not graph capture.",
            }
        )
    _write_csv(out_root / "summary.csv", rows)
    (out_root / "summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return rows


def run_flashinfer_bench(reps: int = 3, out_root: Path | None = None):
    out_root = out_root or (EXP_ROOT / "flashinfer")
    out_root.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(1, reps + 1):
        rep_dir = out_root / f"rep{i}"
        if rep_dir.exists():
            import shutil

            shutil.rmtree(rep_dir)
        rep_dir.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, str(BENCH_DIR / "flashinfer_bench.py")]
        res = bench_utils.run_single_process_bench(out_dir=rep_dir, cmd=cmd, gpus=[0], collector=True)
        nv = res.get("nvml") or {}
        g = (nv.get("gpus") or {}).get(0) or {}
        nat = res.get("native") or {}
        p_ctx = _native_phase(nat, "context_ready")
        p_before = _native_phase(nat, "before_flashinfer_decode")
        p_after = _native_phase(nat, "after_flashinfer_decode")
        nv_ctx = (g.get("phases") or {}).get("context_ready", {}).get("delta_vs_baseline_bytes")
        nv_after = (g.get("phases") or {}).get("after_flashinfer_decode", {}).get("delta_vs_baseline_bytes")
        direct_after = p_after.get("active_total_bytes", 0)
        direct_before = p_before.get("active_total_bytes", 0)
        direct_ctx = p_ctx.get("active_total_bytes", 0)
        rows.append(
            {
                "experiment": "flashinfer",
                "variant": "single_decode_with_kv_cache 32q/8kv/128d kvlen4096 bf16",
                "rep": i,
                "returncode": res.get("returncode"),
                "gpu": 0,
                "gpu_uuid": g.get("uuid") or "",
                "baseline_used_median_bytes": g.get("baseline_used_median_bytes"),
                "nvml_context_ready_delta_bytes": nv_ctx,
                "nvml_before_decode_delta_bytes": (g.get("phases") or {}).get("before_flashinfer_decode", {}).get("delta_vs_baseline_bytes"),
                "nvml_after_decode_delta_bytes": nv_after,
                "nvml_post_exit_delta_bytes": g.get("post_exit_delta_vs_baseline_bytes"),
                "direct_context_active_bytes": direct_ctx,
                "direct_before_decode_active_bytes": direct_before,
                "direct_after_decode_active_bytes": direct_after,
                "direct_increment_bytes": (direct_after or 0) - (direct_before or 0),
                "direct_after_by_component": json.dumps(p_after.get("active_by_component") or {}),
                "direct_after_by_source": json.dumps(p_after.get("active_by_source") or {}),
                "direct_after_top": json.dumps(p_after.get("active_allocations_top") or []),
                "opaque_decode_increment_bytes": (
                    ((nv_after or 0) - ((g.get("phases") or {}).get("before_flashinfer_decode", {}).get("delta_vs_baseline_bytes") or 0))
                    - ((direct_after or 0) - (direct_before or 0))
                ),
                "notes": "standalone FlashInfer JIT/module/workspace allocations; SGLang FlashInfer workspace is separately identified in Torch snapshot as workspace purpose",
            }
        )
    _write_csv(out_root / "summary.csv", rows)
    (out_root / "summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return rows


def _parse_detail_kv(s: str) -> dict:
    out = {}
    for part in (s or "").split():
        if "=" in part:
            k, v = part.split("=", 1)
            out[k] = v
    return out


def run_nccl_bench(reps: int = 3, out_root: Path | None = None, sizes: str = "1,16,64,256"):
    out_root = out_root or (EXP_ROOT / "nccl")
    out_root.mkdir(parents=True, exist_ok=True)
    rows = []
    for world, gpus in ((2, [0, 1]), (4, [0, 1, 2, 3])):
        for i in range(1, reps + 1):
            rep_dir = out_root / f"world{world}_rep{i}"
            if rep_dir.exists():
                import shutil

                shutil.rmtree(rep_dir)
            rep_dir.mkdir(parents=True, exist_ok=True)
            res = bench_utils.run_nccl_process_group(
                out_dir=rep_dir,
                world_size=world,
                gpus=gpus,
                sizes_mib=sizes,
                collector=True,
            )
            nv = res.get("nvml") or {}
            nat = res.get("native") or {}
            markers = res.get("markers") or []
            # per-rank phase times + NVML windows
            by_rank = defaultdict(list)
            for m in markers:
                by_rank[int(m.get("rank") or 0)].append(m)
            for rank, gpu in enumerate(gpus):
                rmarkers = sorted(by_rank.get(rank, []), key=lambda x: int(x.get("wall_ns") or 0))
                gdata = (nv.get("gpus") or {}).get(gpu) or (nv.get("gpus") or {}).get(str(gpu)) or {}
                baseline = gdata.get("baseline_used_median_bytes")
                rows_by_wall = bench_utils.read_nvml(rep_dir / "nvml.csv")
                gsamples = [s for s in rows_by_wall if s["gpu_index"] == gpu]

                def used_window(t0, t1):
                    vals = [s["used_bytes"] for s in gsamples if t0 <= s["wall_ns"] <= t1]
                    return _median(vals), len(vals)

                phase_deltas = {}
                for idx, m in enumerate(rmarkers):
                    ph = m.get("phase")
                    if ph in ("process_start", "process_exit", "before_alloc_tensor", "after_free_tensor", "before_destroy"):
                        continue
                    t0 = int(m.get("wall_ns") or 0)
                    tn = int(rmarkers[idx + 1].get("wall_ns") or 0) if idx + 1 < len(rmarkers) else t0 + 400_000_000
                    med, n = used_window(t0 + 120_000_000, min(tn - 20_000_000, t0 + 900_000_000))
                    detail = _parse_detail_kv(m.get("detail") or "")
                    key = ph
                    if ph in ("before_allreduce", "after_allreduce"):
                        key = f"{ph}_size{detail.get('size_mib','?')}MiB"
                    phase_deltas[key] = {
                        "used_median": med,
                        "delta": (med - baseline) if (med is not None and baseline is not None) else None,
                        "samples": n,
                        "detail": detail,
                    }
                comm_delta = (phase_deltas.get("nccl_comm_ready") or {}).get("delta")
                first_delta = (phase_deltas.get("first_collective_done") or {}).get("delta")
                marker_time = {m.get("phase"): int(m.get("wall_ns") or 0) for m in rmarkers}
                # direct NCCL allocations (MEMORY2 physical + VMM cuMemCreate physical ledger)
                nccl_direct_at = {}
                try:
                    raw = native_parse.read_raw_dir(rep_dir / "raw")
                    api_events, _ = native_parse.collect_api_events(raw)
                    paired = native_parse.pair_allocations(raw, api_events, {})
                    vmm_res = __import__("sgmem.native.vmm", fromlist=["x"]).build_vmm_and_ipc(raw, api_events, paired["allocations"], raw["memory_pool"], {})
                    att = native_attr.build_attribution({}, raw, paired, api_events, vmm_res)
                    rank_allocs = [a for a in att["allocations"] if a.get("tp_rank") == rank]
                    nccl_allocs = [a for a in rank_allocs if a.get("component") == "nccl" and a.get("is_physical", True)]
                    # VMM physical rows created by libnccl (extra ledger rows, no allocation_id)
                    pi = {}
                    for ppid, meta in raw.get("meta", {}).items():
                        try:
                            rk = int(meta.get("tp_rank"))
                        except Exception:
                            continue
                        if rk >= 0:
                            pi[int(ppid)] = rk
                    vmm_nccl = []
                    for row in att.get("ledger") or []:
                        if row.get("ledger_type") != "physical_allocation" or row.get("kind") != "cuMemCreate" or row.get("counts_as_physical") != "true":
                            continue
                        pid = int(row.get("pid") or 0)
                        if pi.get(pid) != rank:
                            continue
                        callers = row.get("_caller_modules") or []
                        if any("libnccl" in str(m).lower() for m in callers) or "libnccl" in str(row.get("source_library") or "").lower():
                            vmm_nccl.append(row)

                    def active_bytes(t):
                        total = 0
                        cnt = 0
                        items = []
                        for a in nccl_allocs:
                            t0 = int(a.get("allocation_epoch_ns") or a.get("allocation_timestamp_ns") or 0)
                            t1 = a.get("free_epoch_ns")
                            if t0 and t0 <= t and (t1 is None or int(t1) > t):
                                total += int(a.get("allocation_size") or 0)
                                cnt += 1
                                items.append({"id": a.get("allocation_id"), "size": a.get("allocation_size"), "api": a.get("allocation_api"), "source": a.get("source_library"), "kind": "memory2_physical", "addr": a.get("allocation_address")})
                        for r in vmm_nccl:
                            t0 = int(r.get("allocated_wall_ns") or 0)
                            t1 = int(r.get("freed_wall_ns")) if r.get("freed_wall_ns") not in (None, "") else None
                            if t0 and t0 <= t and (t1 is None or t1 > t):
                                total += int(r.get("size") or 0)
                                cnt += 1
                                items.append({"id": r.get("physical_id"), "size": int(r.get("size") or 0), "api": "cuMemCreate", "source": "libcuda.so (caller libnccl)", "kind": "vmm_physical", "addr": r.get("address")})
                        items.sort(key=lambda x: -x["size"])
                        return total, cnt, items

                    t_comm = marker_time.get("nccl_comm_ready", 0)
                    t_first = marker_time.get("first_collective_done", 0)
                    b_comm, c_comm, items_comm = active_bytes(t_comm)
                    b_first, c_first, items_first = active_bytes(t_first)
                    nccl_direct_at = {
                        "count": len(nccl_allocs) + len(vmm_nccl),
                        "memory2_physical_count": len(nccl_allocs),
                        "vmm_physical_count": len(vmm_nccl),
                        "active_at_comm_ready_count": c_comm,
                        "active_at_comm_ready_bytes": b_comm,
                        "active_at_first_collective_count": c_first,
                        "active_at_first_collective_bytes": b_first,
                        "total_allocated_bytes": sum(int(a.get("allocation_size") or 0) for a in nccl_allocs) + sum(int(r.get("size") or 0) for r in vmm_nccl),
                        "memory2_allocated_bytes": sum(int(a.get("allocation_size") or 0) for a in nccl_allocs),
                        "vmm_allocated_bytes": sum(int(r.get("size") or 0) for r in vmm_nccl),
                        "sources": sorted({a.get("source_library") for a in nccl_allocs} | ({"libcuda.so (VMM caller libnccl)"} if vmm_nccl else set())),
                        "apis": sorted({a.get("allocation_api") for a in nccl_allocs} | ({"cuMemCreate"} if vmm_nccl else set())),
                        "vmm_kinds": sorted({a.get("vmm_kind") for a in nccl_allocs} | ({"cuMemCreate"} if vmm_nccl else set())),
                        "top": (items_first if items_first else items_comm)[:10],
                        "per_phase": {},
                    }
                    for size_mib in (int(x) for x in sizes.split(",") if x.strip()):
                        t_after = marker_time.get(f"__after_allreduce_size{size_mib}", 0)
                        # rmarkers has duplicates same phase; use matching detail timestamp
                        t_after = 0
                        for m in rmarkers:
                            if m.get("phase") == "after_allreduce" and _parse_detail_kv(m.get("detail") or "").get("size_mib") == str(size_mib):
                                t_after = int(m.get("wall_ns") or 0)
                        if t_after:
                            bb, cc, _ = active_bytes(t_after)
                            nccl_direct_at["per_phase"][str(size_mib)] = {"active_bytes": bb, "count": cc}
                except Exception as exc:
                    nccl_direct_at = {"error": f"{type(exc).__name__}: {exc}"}
                # per-size rows
                sizes_list = [int(x) for x in sizes.split(",") if x.strip()]
                for size_mib in sizes_list:
                    key_b = f"before_allreduce_size{size_mib}MiB"
                    key_a = f"after_allreduce_size{size_mib}MiB"
                    user_bytes = size_mib * 1024 * 1024
                    before_delta = (phase_deltas.get(key_b) or {}).get("delta")
                    after_delta = (phase_deltas.get(key_a) or {}).get("delta")
                    pp = (nccl_direct_at.get("per_phase") or {}).get(str(size_mib)) or {}
                    rows.append(
                        {
                            "experiment": "nccl",
                            "variant": f"world_size={world}",
                            "world_size": world,
                            "rank": rank,
                            "gpu": gpu,
                            "gpu_uuid": gdata.get("uuid") or (res.get("gpu_uuids")[rank] if rank < len(res.get("gpu_uuids") or []) else ""),
                            "rep": i,
                            "size_mib": size_mib,
                            "user_tensor_bytes_per_rank": user_bytes,
                            "nvml_baseline_used_bytes": baseline,
                            "nvml_context_ready_delta_bytes": (phase_deltas.get("context_ready") or {}).get("delta"),
                            "nvml_comm_ready_delta_bytes": comm_delta,
                            "nvml_first_collective_delta_bytes": first_delta,
                            "nvml_before_allreduce_delta_bytes": before_delta,
                            "nvml_after_allreduce_delta_bytes": after_delta,
                            "nvml_after_allreduce_minus_user_tensor_bytes": (after_delta - user_bytes) if after_delta is not None else None,
                            "nccl_direct_active_at_comm_ready_bytes": nccl_direct_at.get("active_at_comm_ready_bytes"),
                            "nccl_direct_active_at_first_collective_bytes": nccl_direct_at.get("active_at_first_collective_bytes"),
                            "nccl_direct_active_at_after_allreduce_bytes": pp.get("active_bytes"),
                            "nccl_direct_total_allocated_bytes": nccl_direct_at.get("total_allocated_bytes"),
                            "nccl_direct_memory2_allocated_bytes": nccl_direct_at.get("memory2_allocated_bytes"),
                            "nccl_direct_vmm_allocated_bytes": nccl_direct_at.get("vmm_allocated_bytes"),
                            "nccl_direct_allocation_count": nccl_direct_at.get("count"),
                            "nccl_direct_memory2_count": nccl_direct_at.get("memory2_physical_count"),
                            "nccl_direct_vmm_count": nccl_direct_at.get("vmm_physical_count"),
                            "nccl_direct_active_count": nccl_direct_at.get("active_at_comm_ready_count"),
                            "nccl_direct_sources": json.dumps(nccl_direct_at.get("sources") or []),
                            "nccl_direct_apis": json.dumps(nccl_direct_at.get("apis") or []),
                            "nccl_direct_vmm_kinds": json.dumps(nccl_direct_at.get("vmm_kinds") or []),
                            "nccl_direct_top": json.dumps(nccl_direct_at.get("top") or []),
                            "nvml_post_exit_delta_bytes": gdata.get("post_exit_delta_vs_baseline_bytes"),
                            "notes": "user tensor excluded separately (torch caching segment may include allocator rounding); direct NCCL combines MEMORY2 physical allocations and VMM cuMemCreate physical rows created by libnccl; VMM VA reservations/mappings counted once via physical handles",
                        }
                    )
    _write_csv(out_root / "summary.csv", rows)
    (out_root / "summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description="Run native attribution component microbenchmarks")
    p.add_argument("what", choices=["context", "context_off", "pytorch_init", "module", "cublas", "graph", "flashinfer", "nccl", "all"])
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--out", default=None)
    p.add_argument("--sizes", default="1,16,64,256")
    args = p.parse_args(argv)
    out_root = Path(args.out) if args.out else None
    results = {}
    if args.what in ("context", "all"):
        results["context"] = run_context_bench(args.reps, out_root / "pure_cuda_context" if out_root else None)
    if args.what == "context_off":
        results["context_off"] = run_context_bench(
            args.reps,
            (out_root / "pure_cuda_context_off") if out_root else (EXP_ROOT / "pure_cuda_context_off"),
            use_collector=False,
        )
    if args.what in ("pytorch_init", "all"):
        results["pytorch_init"] = run_pytorch_init_bench(args.reps, out_root / "pytorch_cuda_init" if out_root else None)
    if args.what in ("module", "all"):
        results["module"] = run_module_bench(args.reps, out_root / "cuda_module_loading" if out_root else None)
    if args.what in ("cublas", "all"):
        results["cublas"] = run_cublas_bench(args.reps, out_root / "cublas_cublaslt" if out_root else None)
    if args.what in ("graph", "all"):
        results["graph"] = run_graph_bench(args.reps, out_root / "cuda_graph" if out_root else None)
    if args.what in ("flashinfer", "all"):
        results["flashinfer"] = run_flashinfer_bench(args.reps, out_root / "flashinfer" if out_root else None)
    if args.what in ("nccl", "all"):
        results["nccl"] = run_nccl_bench(args.reps, out_root / "nccl" if out_root else None, sizes=args.sizes)
    print(json.dumps({k: len(v) for k, v in results.items()}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
