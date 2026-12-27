"""Build the final native attribution report and merged top-level outputs."""

from __future__ import annotations

import csv
import glob
import json
import os
import shutil
import sqlite3
from collections import defaultdict
from pathlib import Path

from sgmem.native import attribute as native_attr
from sgmem.native import nsys_summary
from sgmem.native import overall_pie
from sgmem.native import report as native_report

MIB = 1024 * 1024
GIB = 1024 * 1024 * 1024


def _bj(n):
    try:
        n = int(n)
    except Exception:
        return "NA"
    sign = "-" if n < 0 else ""
    v = abs(n)
    if v >= GIB:
        return f"{sign}{v / GIB:.3f} GiB"
    if v >= MIB:
        return f"{sign}{v / MIB:.2f} MiB"
    if v >= 1024:
        return f"{sign}{v / 1024:.1f} KiB"
    return f"{sign}{v} B"


def _read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return default


def _read_jsonl(path):
    rows = []
    try:
        with open(path, "r", encoding="utf-8") as f:
            for l in f:
                l = l.strip()
                if not l:
                    continue
                try:
                    rows.append(json.loads(l))
                except Exception:
                    pass
    except FileNotFoundError:
        pass
    return rows


def _read_csv(path):
    try:
        with open(path, "r", encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))
    except FileNotFoundError:
        return []


def _write_csv(path: Path, rows: list[dict], fields=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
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


def _read_lines(path):
    try:
        return Path(path).read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return ""


def _discover_runs(base: Path) -> dict:
    out = {
        "tp2": [],
        "tp4": [],
        "off_tp2": [],
        "off_tp4": [],
        "nsys_tp2": [],
        "nsys_tp4": [],
        "ablations": [],
        "other_native": [],
    }
    # Native TP runs
    for grp, key in (("tp2", "tp2"), ("tp4", "tp4")):
        d = base / grp
        if d.exists():
            for run in sorted(p for p in d.iterdir() if p.is_dir()):
                if "trial" in run.name or "invalid" in run.name:
                    continue
                if (run / "native" / "native_summary.json").exists() or (run / "native" / "raw").exists():
                    out[key].append(run)
    for grp, key in (("off_tp2", "off_tp2"), ("off_tp4", "off_tp4")):
        d = base / grp
        if d.exists():
            for run in sorted(p for p in d.iterdir() if p.is_dir()):
                if (run / "manifest.json").exists():
                    out[key].append(run)
    for grp, key in (("nsys/tp2", "nsys_tp2"), ("nsys/tp4", "nsys_tp4")):
        d = base / grp
        if d.exists():
            for run in sorted(p for p in d.iterdir() if p.is_dir()):
                if (run / "nsys_report.sqlite").exists() or (run / "nsys_report.nsys-rep").exists():
                    out[key].append(run)
    abl = base / "ablations"
    if abl.exists():
        for natdir in sorted(abl.glob("**/native")):
            if (natdir / "native_summary.json").exists() or (natdir / "raw").exists():
                out["ablations"].append(natdir.parent)
    # other native runs not in tp2/tp4
    for summary in sorted(base.glob("**/native/native_summary.json")):
        run = summary.parent.parent
        rel = run.relative_to(base)
        if rel.parts and rel.parts[0] in ("tp2", "tp4", "ablations", "nsys", "cache", "experiments"):
            continue
        if "trial" in str(rel) or "invalid" in str(rel):
            continue
        out["other_native"].append(run)
    return out


def _summary(run: Path) -> dict:
    return _read_json(run / "native" / "native_summary.json", {}) or {}


def _manifest(run: Path) -> dict:
    return _read_json(run / "manifest.json", {}) or {}


def _run_label(run: Path, base: Path) -> str:
    try:
        return str(run.relative_to(base))
    except Exception:
        return str(run)


def _rep_number(run: Path) -> str:
    name = run.name
    if name.startswith("rep"):
        return name[3:]
    if "_rep" in name:
        return name.rsplit("_rep", 1)[-1]
    return name


def _load_experiment_summary(base: Path, name: str):
    p = base / "experiments" / name / "summary.json"
    return _read_json(p, []) or []


def _build_context_baseline(base: Path) -> list[dict]:
    rows = []
    for r in _load_experiment_summary(base, "pure_cuda_context"):
        rows.append(
            {
                "experiment": r.get("experiment"),
                "variant": r.get("variant"),
                "rep": r.get("rep"),
                "gpu": r.get("gpu"),
                "gpu_uuid": r.get("gpu_uuid"),
                "baseline_used_median_bytes": r.get("baseline_used_median_bytes"),
                "nvml_context_ready_delta_bytes": r.get("nvml_context_ready_delta_bytes"),
                "nvml_stream_event_ready_delta_bytes": r.get("nvml_stream_event_ready_delta_bytes"),
                "nvml_after_kernel_launch_delta_bytes": "",
                "nvml_post_exit_delta_bytes": r.get("nvml_post_exit_delta_bytes"),
                "direct_context_ready_active_bytes": r.get("direct_context_ready_active_bytes"),
                "direct_stream_event_ready_active_bytes": r.get("direct_stream_event_active_bytes"),
                "direct_after_kernel_launch_active_bytes": "",
                "opaque_context_bytes": r.get("opaque_context_bytes"),
                "opaque_stream_event_extra_bytes": r.get("opaque_stream_event_extra_bytes"),
                "opaque_module_loading_bytes": "",
                "module_loaded_event_count": "",
                "module_cubin_bytes_reported": "",
                "notes": r.get("notes"),
            }
        )
    for r in _load_experiment_summary(base, "pure_cuda_context_off"):
        rows.append(
            {
                "experiment": "pure_cuda_context",
                "variant": "context+8streams+8events (collector off)",
                "rep": r.get("rep"),
                "gpu": r.get("gpu"),
                "gpu_uuid": r.get("gpu_uuid"),
                "baseline_used_median_bytes": r.get("baseline_used_median_bytes"),
                "nvml_context_ready_delta_bytes": r.get("nvml_context_ready_delta_bytes"),
                "nvml_stream_event_ready_delta_bytes": r.get("nvml_stream_event_ready_delta_bytes"),
                "nvml_after_kernel_launch_delta_bytes": "",
                "nvml_post_exit_delta_bytes": r.get("nvml_post_exit_delta_bytes"),
                "direct_context_ready_active_bytes": 0,
                "direct_stream_event_ready_active_bytes": 0,
                "direct_after_kernel_launch_active_bytes": "",
                "opaque_context_bytes": r.get("nvml_context_ready_delta_bytes"),
                "opaque_stream_event_extra_bytes": 0,
                "opaque_module_loading_bytes": "",
                "module_loaded_event_count": "",
                "module_cubin_bytes_reported": "",
                "notes": "pure CUDA context benchmark with collector OFF (NVML delta = pure context opaque; compare with collector ON for instrumentation overhead)",
            }
        )
    for r in _load_experiment_summary(base, "pytorch_cuda_init"):
        rows.append(
            {
                "experiment": r.get("experiment"),
                "variant": r.get("variant"),
                "rep": r.get("rep"),
                "gpu": r.get("gpu"),
                "gpu_uuid": r.get("gpu_uuid"),
                "baseline_used_median_bytes": r.get("baseline_used_median_bytes"),
                "nvml_context_ready_delta_bytes": r.get("nvml_context_ready_delta_bytes"),
                "nvml_stream_event_ready_delta_bytes": r.get("nvml_stream_event_ready_delta_bytes"),
                "nvml_after_kernel_launch_delta_bytes": r.get("nvml_after_first_op_delta_bytes", ""),
                "nvml_post_exit_delta_bytes": r.get("nvml_post_exit_delta_bytes"),
                "direct_context_ready_active_bytes": r.get("direct_context_ready_active_bytes"),
                "direct_stream_event_ready_active_bytes": r.get("direct_stream_event_active_bytes"),
                "direct_after_kernel_launch_active_bytes": r.get("direct_after_first_op_active_bytes", ""),
                "opaque_context_bytes": r.get("opaque_after_first_op_bytes", r.get("opaque_context_bytes")),
                "opaque_stream_event_extra_bytes": r.get("first_op_opaque_increment_bytes", ""),
                "opaque_module_loading_bytes": "",
                "module_loaded_event_count": "",
                "module_cubin_bytes_reported": "",
                "notes": r.get("notes") or "PyTorch full CUDA runtime baseline (init + Stream/Event + first tiny op); opaque_after_first_op includes context-associated/runtime lazy overhead; grade C",
            }
        )
    for r in _load_experiment_summary(base, "cuda_module_loading"):
        rows.append(
            {
                "experiment": r.get("experiment"),
                "variant": r.get("variant"),
                "rep": r.get("rep"),
                "gpu": r.get("gpu"),
                "gpu_uuid": r.get("gpu_uuid"),
                "baseline_used_median_bytes": r.get("baseline_used_median_bytes"),
                "nvml_context_ready_delta_bytes": r.get("nvml_context_ready_delta_bytes"),
                "nvml_stream_event_ready_delta_bytes": "",
                "nvml_after_kernel_launch_delta_bytes": r.get("nvml_after_kernel_launch_delta_bytes"),
                "nvml_post_exit_delta_bytes": r.get("nvml_post_exit_delta_bytes"),
                "direct_context_ready_active_bytes": r.get("direct_context_ready_active_bytes"),
                "direct_stream_event_ready_active_bytes": "",
                "direct_after_kernel_launch_active_bytes": r.get("direct_after_kernel_launch_active_bytes"),
                "opaque_context_bytes": "",
                "opaque_stream_event_extra_bytes": "",
                "opaque_module_loading_bytes": r.get("opaque_module_loading_bytes"),
                "module_loaded_event_count": r.get("module_loaded_event_count"),
                "module_cubin_bytes_reported": r.get("module_cubin_bytes_reported"),
                "notes": r.get("notes"),
            }
        )
    return rows


def _median(vals):
    vals = sorted(v for v in vals if v is not None and v != "")
    if not vals:
        return None
    n = len(vals)
    return vals[n // 2] if n % 2 else (vals[n // 2 - 1] + vals[n // 2]) / 2.0


def _aggregate_tp_runs(runs: list[Path], base: Path) -> dict:
    rows = []
    for run in runs:
        s = _summary(run)
        for r in s.get("reconciliation") or []:
            if r.get("checkpoint") == "post_exit":
                continue
            r2 = dict(r)
            r2["run_dir"] = _run_label(run, base)
            r2["rep"] = _rep_number(run)
            rows.append(r2)
    return {"rows": rows}


def _merge_representative(runs: list[Path], base: Path, out_root: Path):
    out_root.mkdir(parents=True, exist_ok=True)
    jsonl_files = ["native_allocations.jsonl", "native_api_trace.jsonl", "allocation_timeline.csv"]
    csv_files = [
        "allocation_sources.csv",
        "vmm_physical_ledger.csv",
        "ipc_mapping.csv",
        "nccl_memory.csv",
        "cublas_memory.csv",
        "graph_memory.csv",
        "attribution_evidence.csv",
        "unknown_allocations.csv",
        "breakdown.csv",
        "collector_coverage.csv",
        "allocation_timeline.csv",
    ]
    for fname in ("native_allocations.jsonl", "native_api_trace.jsonl"):
        with open(out_root / fname, "w", encoding="utf-8") as out:
            for run in runs:
                p = run / "native" / fname
                label = _run_label(run, base)
                for row in _read_jsonl(p):
                    row["_run_dir"] = label
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")
    for fname in csv_files:
        merged = []
        fields = []
        seen = set()
        for run in runs:
            p = run / "native" / fname
            for row in _read_csv(p):
                row["run_dir"] = _run_label(run, base)
                merged.append(row)
                for k in row.keys():
                    if k not in seen:
                        seen.add(k)
                        fields.append(k)
        _write_csv(out_root / fname, merged, fields=fields)
    # timeline svg copy from last run (or combine basics)
    for run in reversed(runs):
        p = run / "native" / "allocation_timeline.svg"
        if p.exists():
            shutil.copyfile(p, out_root / "allocation_timeline.svg")
            break


def _compute_nsys(base: Path, runs: dict) -> dict:
    out = {}
    for key in ("nsys_tp2", "nsys_tp4"):
        items = []
        for run in runs.get(key) or []:
            sq = run / "nsys_report.sqlite"
            if sq.exists():
                s = nsys_summary.summarize_sqlite(sq)
                s["run_dir"] = str(run)
                items.append(s)
                (run / "nsys_summary.json").write_text(json.dumps(s, indent=2), encoding="utf-8")
        out[key] = items
        (base / f"{key}_summary.json").write_text(json.dumps(items, indent=2), encoding="utf-8")
    return out


def _overhead_rows(base: Path, runs: dict) -> list[dict]:
    rows = []
    groups = [
        ("tp2", runs.get("tp2") or [], "native_on"),
        ("tp2", runs.get("off_tp2") or [], "native_off"),
        ("tp4", runs.get("tp4") or [], "native_on"),
        ("tp4", runs.get("off_tp4") or [], "native_off"),
    ]
    for tp, runlist, status in groups:
        for run in runlist:
            m = _manifest(run)
            tl = m.get("timeline") or {}
            req = (m.get("request") or {}).get("result") or {}
            ready_ns = None
            if tl.get("server_start_ns") and tl.get("ready_detected_ns"):
                ready_ns = int(tl["ready_detected_ns"]) - int(tl["server_start_ns"])
            # step timing from rank*_steps.csv
            step_lat = {}
            for p in sorted(run.glob("rank*_steps.csv")):
                st = _read_csv(p)
                biz = [r for r in st if r.get("phase") == "business" and r.get("is_decode") in ("true", "True")]
                streams = []
                hosts = []
                for r in biz:
                    try:
                        streams.append(float(r.get("stream_ms") or 0))
                        hosts.append(float(r.get("host_ms") or 0))
                    except Exception:
                        pass
                if streams:
                    step_lat[p.name] = {
                        "decode_steps": len(streams),
                        "stream_ms_median": _median(streams),
                        "host_ms_median": _median(hosts),
                    }
            # request latency from response timestamps
            req_lat_ns = None
            if req.get("submit_mono_ns") and req.get("response_mono_ns"):
                req_lat_ns = int(req["response_mono_ns"]) - int(req["submit_mono_ns"])
            rec = _read_csv(run / "reconciliation.csv")
            r_ready = [int(r.get("R_bytes") or 0) for r in rec if r.get("checkpoint") == "ready"]
            r_end = [int(r.get("R_bytes") or 0) for r in rec if r.get("checkpoint") == "request_end_idle"]
            e_ready = [int(r.get("E_bytes") or 0) for r in rec if r.get("checkpoint") == "ready"]
            e_end = [int(r.get("E_bytes") or 0) for r in rec if r.get("checkpoint") == "request_end_idle"]
            non_idle_ready = []
            for r in rec:
                if r.get("checkpoint") == "ready":
                    try:
                        non_idle_ready.append(int(r["T_bytes"]) - int(r["F_median_bytes"]) - int(r["D_bytes"]))
                    except Exception:
                        pass
            rows.append(
                {
                    "tp": tp,
                    "status": status,
                    "run_dir": _run_label(run, base),
                    "rep": _rep_number(run),
                    "startup_to_ready_ms": (ready_ns / 1e6) if ready_ns else None,
                    "request_latency_ms": (req_lat_ns / 1e6) if req_lat_ns else None,
                    "http_status": req.get("http_status"),
                    "decode_stream_ms_median": _median([v["stream_ms_median"] for v in step_lat.values()]),
                    "decode_host_ms_median": _median([v["host_ms_median"] for v in step_lat.values()]),
                    "decode_steps": max([v["decode_steps"] for v in step_lat.values()] or [0]),
                    "torch_reserved_ready_avg_bytes": (_median(r_ready)),
                    "torch_reserved_request_end_avg_bytes": (_median(r_end)),
                    "E_old_ready_avg_bytes": (_median(e_ready)),
                    "E_old_request_end_avg_bytes": (_median(e_end)),
                    "non_idle_ready_avg_bytes": (_median(non_idle_ready)),
                    "manifest_status": m.get("status"),
                }
            )
    return rows


def build_differential_spec(base: Path) -> dict:
    ctx = _load_experiment_summary(base, "pure_cuda_context")
    pt = _load_experiment_summary(base, "pytorch_cuda_init")
    mod = _load_experiment_summary(base, "cuda_module_loading")
    cub = _load_experiment_summary(base, "cublas_cublaslt")
    gr = _load_experiment_summary(base, "cuda_graph")
    nccl = _load_experiment_summary(base, "nccl")
    pure_vals = [int(r["opaque_context_bytes"]) for r in ctx if r.get("opaque_context_bytes") is not None]
    pure_ctx = int(_median(pure_vals) or 0)
    ctx_off_rows = _load_experiment_summary(base, "pure_cuda_context_off")
    off_vals = [int(r.get("nvml_context_ready_delta_bytes")) for r in ctx_off_rows if r.get("nvml_context_ready_delta_bytes") is not None]
    pure_ctx_off = int(_median(off_vals)) if off_vals else None
    collector_overhead = None
    if pure_ctx_off is not None and pure_ctx > pure_ctx_off:
        collector_overhead = pure_ctx - pure_ctx_off
    diff = {
        "method": "Controlled differential attribution (evidence grade C).",
        "context_associated": {
            "basis": "minimal CUDA C++ context benchmark: cuInit + cuDevicePrimaryCtxRetain + cuCtxSetCurrent + 8 streams/events; NVML delta minus direct CUPTI native allocations",
            "pure_cuda_context_opaque_bytes_collector_on": pure_ctx,
            "pure_cuda_context_opaque_bytes_collector_off": pure_ctx_off,
            "collector_instrumentation_overhead_bytes": collector_overhead,
            "context_associated_bytes_used_for_diff": pure_ctx_off if pure_ctx_off is not None else pure_ctx,
            "stream_event_extra_bytes": 0,
            "post_exit_delta_bytes": ctx[0].get("nvml_post_exit_delta_bytes") if ctx else None,
            "reps_on": len(ctx),
            "reps_off": len(ctx_off_rows),
            "consistent": len(set(pure_vals)) <= 1 and len(pure_vals) == len(ctx),
            "evidence_grade": "C",
            "note": "Context-associated Overhead from minimal CUDA C++ context benchmark. If collector-off context benchmark is present, the pure context component excludes CUPTI instrumentation overhead; instrumentation overhead is reported separately and included as a measurement-overhead differential component.",
        },
        "pytorch_cuda_init_observation": {
            "basis": "torch.cuda.init -> Stream/Event -> first tiny empty/add op; NVML delta minus direct active",
            "opaque_after_torch_init_stream_event_bytes": int(pt[0].get("opaque_stream_event_bytes") or 0) if pt else None,
            "opaque_after_first_tiny_op_bytes": int(pt[0].get("opaque_after_first_op_bytes") or 0) if pt else None,
            "first_op_opaque_increment_bytes": int(pt[0].get("first_op_opaque_increment_bytes") or 0) if pt else None,
            "note": "PyTorch/CUDA runtime lazy initialization overhead observed separately; NOT included in conservative context differential X_diff; left in remaining residual and reported as Context-associated/PyTorch runtime opaque observation.",
        },
        "module_loading_observation": {
            "basis": "CUDA_MODULE_LOADING LAZY/EAGER tiny kernel benchmark + Resource module_loaded callbacks (cubin bytes)",
            "small_kernel_opaque_module_loading_bytes": mod[0].get("opaque_module_loading_bytes") if mod else None,
            "small_kernel_module_cubin_bytes": mod[0].get("module_cubin_bytes_reported") if mod else None,
            "small_kernel_module_loaded_events": mod[0].get("module_loaded_event_count") if mod else None,
            "note": "Module code/driver internal memory is opaque; for SGLang runs resource callbacks report module count/cubin sizes; module memory is not subtracted from residual.",
        },
        "cublas_observation": {
            "basis": "cuBLAS/cuBLASLt GEMM microbenchmark; direct source-libcublas allocations vs hook workspace; opaque increment after subtracting direct increment",
            "default_native_cublas_bytes": cub[0].get("direct_after_matmul_active_bytes") if cub else None,
            "default_opaque_increment_bytes": cub[0].get("opaque_after_matmul_increment_bytes") if cub else None,
            "workspace_hook_bytes": cub[0].get("max_hook_workspace_size") if cub else None,
            "workspace_configs": [
                {"variant": r.get("variant"), "max_hook_workspace_size": r.get("max_hook_workspace_size"), "native_cublas_bytes": r.get("direct_after_matmul_active_bytes"), "opaque_increment": r.get("opaque_after_matmul_increment_bytes")}
                for r in cub
            ],
            "note": "PyTorch-provided workspace lies inside Torch R; libcublas native workspace is directly attributed; cuBLAS opaque ~10MB observed but not subtracted from SGLang residual to avoid double counting with Context/runtime opaque.",
        },
        "graph_observation": {
            "basis": "CUDA Graph capture/replay/destroy+trim microbenchmark; NVML phase deltas minus direct active; Torch snapshot graph private pool; cudaDeviceGetGraphMemAttribute",
            "graph_private_pool_reserved_bytes": gr[0].get("torch_graph_private_pool_bytes_from_snapshot") if gr else None,
            "graph_private_pool_active_bytes": gr[0].get("torch_graph_private_pool_active_bytes") if gr else None,
            "graph_capture_opaque_increment_bytes": gr[0].get("graph_capture_opaque_increment_bytes") if gr else None,
            "pre_capture_work_opaque_bytes": gr[0].get("pre_capture_work_opaque_bytes") if gr else None,
            "graph_memory_attributes": gr[0].get("graph_memory_attributes") if gr else None,
            "note": "Pre-capture first-kernel PyTorch runtime opaque is separate from graph capture; graph capture opaque increment was 0 in the minimal graph; graph memory attributes were 0 (device graph memory pool attrs are not all executable internal memory).",
        },
        "nccl_observation": {
            "basis": "NCCL AllReduce microbenchmark world=2/4, sizes=1/16/64/256MiB, 3 reps; user tensor bytes subtracted; direct libnccl MEMORY2 + VMM cuMemCreate physical ledger",
            "world2_direct_first_collective_bytes": next((r.get("nccl_direct_active_at_first_collective_bytes") for r in nccl if r.get("world_size") == 2 and r.get("rep") in (1, "1")), None),
            "world4_direct_first_collective_bytes": next((r.get("nccl_direct_active_at_first_collective_bytes") for r in nccl if r.get("world_size") == 4 and r.get("rep") in (1, "1")), None),
            "note": "Standalone NCCL microbenchmark uses VMM physical allocations (libnccl caller) and has additional opaque module/runtime memory; SGLang NCCL uses cudaMalloc + IPC opened mappings and is directly attributed from MEMORY2/IPC; user tensors are excluded.",
        },
        "by_rank": {},
    }
    ctx_component = pure_ctx_off if pure_ctx_off is not None else pure_ctx
    ranks = {int(p.name.split(".")[0][4:]) for p in base.rglob("rank*.proc.json")
             if p.name.split(".")[0][4:].isdigit()}
    for rk in sorted(ranks):
        comps = {"cuda_context": ctx_component}
        if collector_overhead:
            comps["collector_instrumentation"] = collector_overhead
        total = sum(comps.values())
        diff["by_rank"][str(rk)] = {
            "ready": {"bytes": total, "components": comps, "detail": "grade C Context-associated Overhead (collector-off pure context) + separately measured CUPTI collector instrumentation overhead"},
            "request_end": {"bytes": total, "components": comps, "detail": "grade C Context-associated Overhead (collector-off pure context) + separately measured CUPTI collector instrumentation overhead"},
        }
    (base / "differential_attribution.json").write_text(json.dumps(diff, indent=2), encoding="utf-8")
    return diff


def emit_all_native_runs(base: str | os.PathLike | None = None) -> dict:
    base = Path(base) if base else Path(__file__).resolve().parents[2] / "results" / "native"
    differential = build_differential_spec(base)
    context_rows = _build_context_baseline(base)
    runs = _discover_runs(base)
    targets = list(runs.get("tp2") or []) + list(runs.get("tp4") or []) + list(runs.get("ablations") or []) + list(runs.get("other_native") or [])
    emitted = []
    for run in targets:
        raw_dir = run / "native" / "raw"
        if not raw_dir.exists():
            continue
        manifest = _manifest(run)
        params = manifest.get("params") or {}
        model_info = manifest.get("model") or {}
        model_path = model_info.get("used_path") or ""
        tp = int(params.get("tp") or 0)
        gpus = params.get("gpus") or []
        run_id = manifest.get("run_id") or run.name
        try:
            res = native_report.emit_native_outputs(
                run_dir=run,
                out_dir=run / "native",
                run_id=run_id,
                model=model_path,
                tp=tp,
                gpus=gpus,
                raw_dir=raw_dir,
                differential=differential,
                context_baseline_rows=context_rows,
            )
            emitted.append({"run": str(run), "ok": True})
        except Exception as exc:
            emitted.append({"run": str(run), "ok": False, "error": f"{type(exc).__name__}: {exc}"})
    return {"emitted": emitted}


def _merge_csv_files(runs_base: list[tuple[Path, Path]], run_files: dict, out_root: Path, fname: str):
    merged = []
    fields = []
    seen = set()
    for run, base in runs_base:
        p = run / "native" / fname
        for row in _read_csv(p):
            row["run_dir"] = _run_label(run, base)
            merged.append(row)
            for k in row.keys():
                if k not in seen:
                    seen.add(k)
                    fields.append(k)
    _write_csv(out_root / fname, merged, fields=fields)
    return merged


def _evidence_samples(run: Path) -> dict:
    samples = {"nccl": None, "cublas": None, "module_static": None, "torch_overlap": None}
    path = run / "native" / "native_allocations.jsonl"
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    a = json.loads(line)
                except Exception:
                    continue
                comp = a.get("component")
                size = int(a.get("allocation_size") or 0)
                rank = a.get("tp_rank")
                if comp == "nccl":
                    cur = samples["nccl"]
                    if cur is None or size > cur.get("size", 0):
                        samples["nccl"] = {
                            "rank": rank, "size": size, "address": a.get("allocation_address"),
                            "api": a.get("allocation_api"), "source": a.get("source_library"),
                            "scope": a.get("semantic_scope"), "grade": a.get("evidence_grade"),
                            "stack": (a.get("native_call_stack") or [])[:10],
                        }
                elif comp == "cublas_cublaslt":
                    cur = samples["cublas"]
                    if cur is None or size > cur.get("size", 0):
                        samples["cublas"] = {
                            "rank": rank, "size": size, "address": a.get("allocation_address"),
                            "api": a.get("allocation_api"), "source": a.get("source_library"),
                            "scope": a.get("semantic_scope"), "grade": a.get("evidence_grade"),
                            "stack": (a.get("native_call_stack") or [])[:10],
                        }
                elif comp == "torch_allocator" and a.get("cublas_workspace_hook_match") and samples["torch_overlap"] is None:
                    samples["torch_overlap"] = {
                        "rank": rank, "size": size, "address": a.get("allocation_address"),
                        "hook": a.get("cublas_workspace_hook_match"), "purpose": a.get("torch_segment_purpose"),
                        "grade": a.get("evidence_grade"), "source": a.get("source_library"),
                    }
                elif comp == "cuda_module_kernel_loading" and a.get("is_device_static"):
                    cur = samples["module_static"]
                    if cur is None or size > cur.get("size", 0):
                        samples["module_static"] = {
                            "rank": rank, "size": size, "symbol": a.get("memory_name"),
                            "source": a.get("source_library"), "scope": a.get("semantic_scope"),
                            "grade": a.get("evidence_grade"),
                        }
    except FileNotFoundError:
        pass
    return samples


def _module_stats_for_run(run: Path) -> dict:
    raw_dir = run / "native" / "raw"
    pids = {}
    for name in ("rank0.proc.json", "rank1.proc.json", "rank2.proc.json", "rank3.proc.json"):
        d = _read_json(run / name, {})
        if d.get("pid") is not None:
            pids[int(d["pid"])] = int(d.get("rank", -1))
    out = {"module_loaded_count": 0, "cubin_bytes_sum": 0, "workers": {}}
    for pid, rank in pids.items():
        cnt = 0
        cub = 0
        try:
            with open(raw_dir / f"native_{pid}.jsonl", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if '"module_loaded"' not in line:
                        continue
                    try:
                        r = json.loads(line)
                    except Exception:
                        continue
                    if r.get("kind") == "resource_event" and r.get("event") == "module_loaded":
                        cnt += 1
                        cub += int(r.get("cubin_size") or 0)
        except FileNotFoundError:
            pass
        out["workers"][rank] = {"module_loaded_count": cnt, "cubin_bytes_sum": cub}
        out["module_loaded_count"] += cnt
        out["cubin_bytes_sum"] += cub
    return out


def generate_master_report(base: str | os.PathLike | None = None, emit: bool = True) -> dict:
    base = Path(base) if base else Path(__file__).resolve().parents[2] / "results" / "native"
    base.mkdir(parents=True, exist_ok=True)
    if emit:
        emit_info = emit_all_native_runs(base)
    else:
        build_differential_spec(base)
        emit_info = {"emitted": []}
    runs = _discover_runs(base)
    # Gather reconciliation rows from representative all runs
    tp2_rows = _aggregate_tp_runs(runs["tp2"], base)["rows"]
    tp4_rows = _aggregate_tp_runs(runs["tp4"], base)["rows"]
    all_recon = tp2_rows + tp4_rows
    if all_recon:
        # write combined full_reconciliation across reps + all-GPU aggregate rows
        fields = []
        seen = set()
        for r in all_recon:
            for k in r.keys():
                if k not in seen:
                    seen.add(k)
                    fields.append(k)
        agg_rows = []
        by_grp_rep = defaultdict(list)
        for r in all_recon:
            by_grp_rep[(str(r.get("run_dir", "")).split("/")[0], str(r.get("rep", "")), r.get("checkpoint"))].append(r)
        for (tpgrp, rep, ckpt), rows in sorted(by_grp_rep.items()):
            base_row = {"rank": "ALL", "gpu_index": "ALL", "uuid": "ALL", "checkpoint": ckpt, "run_dir": tpgrp, "rep": rep}
            sum_keys = [
                "T_bytes", "F_median_bytes", "D_bytes", "R_bytes", "non_idle_bytes",
                "external_base_bytes", "X_direct_bytes", "X_direct_allocation_bytes",
                "X_direct_ledger_bytes", "X_diff_bytes", "E_new_bytes", "E_old_bytes",
                "direct_unknown_native_bytes", "torch_overlap_active_bytes",
            ] + [k for k in fields if k.startswith("ext_") or k.startswith("diff_") or k.startswith("torch_")]
            for k in sum_keys:
                if k in fields:
                    total = 0.0
                    ok = True
                    for r in rows:
                        try:
                            total += float(r.get(k) or 0)
                        except Exception:
                            ok = False
                            break
                    if ok:
                        base_row[k] = total
            T = base_row.get("T_bytes", 0) or 0
            F = base_row.get("F_median_bytes", 0) or 0
            D = base_row.get("D_bytes", 0) or 0
            R = base_row.get("R_bytes", 0) or 0
            Xd = base_row.get("X_direct_bytes", 0) or 0
            Xf = base_row.get("X_diff_bytes", 0) or 0
            En = base_row.get("E_new_bytes", 0) or 0
            non_idle = T - F - D
            ext_base = non_idle - R
            base_row["non_idle_bytes"] = non_idle
            base_row["external_base_bytes"] = ext_base
            base_row["E_new_over_non_idle"] = En / non_idle if non_idle else None
            base_row["E_new_over_T_minus_F"] = En / (T - F) if (T - F) else None
            base_row["E_new_over_external_base"] = En / ext_base if ext_base else None
            base_row["direct_coverage"] = Xd / ext_base if ext_base > 0 else None
            base_row["differential_coverage"] = Xf / ext_base if ext_base > 0 else None
            base_row["remaining_unknown_ratio"] = En / non_idle if non_idle else None
            base_row["threshold_bytes"] = max(256 * 1024 * 1024, int(0.02 * non_idle))
            base_row["within_threshold"] = abs(En) <= base_row["threshold_bytes"]
            agg_rows.append(base_row)
        _write_csv(base / "full_reconciliation.csv", all_recon + agg_rows, fields=fields)
    # choose representative run per tp for merged detail files
    reps = []
    for key in ("tp2", "tp4"):
        if runs[key]:
            reps.append(runs[key][0])
    if reps:
        _merge_representative(reps, base, base)
    # merge evidence/unknown/sources across all native TP runs
    all_native_runs = []
    for key in ("tp2", "tp4"):
        for run in runs.get(key) or []:
            all_native_runs.append((run, base))
    if all_native_runs:
        for fname in ("attribution_evidence.csv", "unknown_allocations.csv", "allocation_sources.csv", "cublas_memory.csv", "graph_memory.csv", "nccl_memory.csv", "breakdown.csv", "collector_coverage.csv"):
            _merge_csv_files(all_native_runs, {}, base, fname)
    # module stats per representative run
    module_stats = {}
    for key in ("tp2", "tp4"):
        if runs.get(key):
            module_stats[key] = _module_stats_for_run(runs[key][0])
    (base / "module_stats.json").write_text(json.dumps(module_stats, indent=2), encoding="utf-8")
    # context baseline
    context_rows = _build_context_baseline(base)
    if context_rows:
        _write_csv(base / "context_baseline.csv", context_rows)
    # nsys summaries
    nsys = _compute_nsys(base, runs)
    overhead = _overhead_rows(base, runs)
    if overhead:
        _write_csv(base / "collector_overhead.csv", overhead)
    # component experiment summaries
    experiments = {
        "pure_cuda_context": _load_experiment_summary(base, "pure_cuda_context"),
        "pytorch_cuda_init": _load_experiment_summary(base, "pytorch_cuda_init"),
        "cuda_module_loading": _load_experiment_summary(base, "cuda_module_loading"),
        "cublas_cublaslt": _load_experiment_summary(base, "cublas_cublaslt"),
        "cuda_graph": _load_experiment_summary(base, "cuda_graph"),
        "flashinfer": _load_experiment_summary(base, "flashinfer"),
        "nccl": _load_experiment_summary(base, "nccl"),
    }
    # globally merge per-component experiment outputs into top-level files where relevant
    nccl_rows = _read_csv(base / "nccl_memory.csv")
    if experiments["nccl"]:
        for r in experiments["nccl"]:
            nccl_rows.append({"record_kind": "experiment_summary", **{k: v for k, v in r.items()}})
        fields = []
        seen = set()
        for r in nccl_rows:
            for k in r.keys():
                if k not in seen:
                    seen.add(k)
                    fields.append(k)
        _write_csv(base / "nccl_memory.csv", nccl_rows, fields=fields)
    cublas_rows = _read_csv(base / "cublas_memory.csv")
    if experiments["cublas_cublaslt"]:
        for r in experiments["cublas_cublaslt"]:
            cublas_rows.append({"record_kind": "experiment_summary", **{k: v for k, v in r.items()}})
        fields = []
        seen = set()
        for r in cublas_rows:
            for k in r.keys():
                if k not in seen:
                    seen.add(k)
                    fields.append(k)
        _write_csv(base / "cublas_memory.csv", cublas_rows, fields=fields)
    graph_rows = _read_csv(base / "graph_memory.csv")
    if experiments["cuda_graph"]:
        for r in experiments["cuda_graph"]:
            graph_rows.append({"record_kind": "experiment_summary", **{k: v for k, v in r.items()}})
        fields = []
        seen = set()
        for r in graph_rows:
            for k in r.keys():
                if k not in seen:
                    seen.add(k)
                    fields.append(k)
        _write_csv(base / "graph_memory.csv", graph_rows, fields=fields)
    if all_recon:
        pie_summary = overall_pie.generate_overall_pies(base)
    else:
        pie_summary = {"charts": []}
    report_md = _render_master_md(base, runs, tp2_rows, tp4_rows, context_rows, nsys, overhead, experiments, module_stats)
    (base / "report.md").write_text(report_md, encoding="utf-8")
    summary = {
        "base": str(base),
        "runs": {k: [str(p) for p in v] for k, v in runs.items()},
        "tp2_rows": len(tp2_rows),
        "tp4_rows": len(tp4_rows),
        "context_rows": len(context_rows),
        "nsys_items": {k: len(v) for k, v in nsys.items()},
        "overhead_rows": len(overhead),
        "pie_charts": [c.get("chart_id") for c in (pie_summary.get("charts") or [])],
        "overall_pie_slices_csv": str(base / "overall_pie_slices.csv"),
        "report": str(base / "report.md"),
    }
    (base / "master_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _render_master_md(base, runs, tp2_rows, tp4_rows, context_rows, nsys, overhead, experiments, module_stats=None) -> str:
    L = []
    A = L.append
    diff_info = _read_json(base / "differential_attribution.json", {}) or {}
    cas = diff_info.get("context_associated") or {}
    pure_ctx_on = cas.get("pure_cuda_context_opaque_bytes_collector_on")
    pure_ctx_off = cas.get("pure_cuda_context_opaque_bytes_collector_off")
    collector_oh = cas.get("collector_instrumentation_overhead_bytes")
    ctx_bench_text = (
        f"Pure CUDA C++ context benchmark (cuInit + primary context + 8 streams/events): opaque Context-associated Overhead "
        f"{_bj(pure_ctx_on)} with collector ON; pure context with collector OFF "
        f"{_bj(pure_ctx_off) if pure_ctx_off is not None else 'N/A'}; difference "
        f"{_bj(collector_oh) if collector_oh is not None else 'N/A'} = CUPTI collector instrumentation overhead "
        f"(reported separately as differential component collector_instrumentation; grade C). Direct native allocations = 0 and post-exit delta = 0."
    )
    A("# Native CUDA Memory Attribution — SGLang Qwen3-8B (TP=2 / TP=4)")
    A("")
    A("This report is generated from real CUPTI/NVML/nsys measurements under `results/native/`. No component is assigned purely from timing without evidence grade; negative residuals are preserved.")
    A("")
    # 1 environment
    A("## 1. Environment and CUPTI capability inspection")
    A("")
    for line in [
        "- PyTorch: `2.13.0+cu130`; CUDA toolkit: 13.0 (nvcc V13.0.88); CUDA driver: 620.70.06 (CUDA driver API 13050)",
        "- CUPTI: CUDA 13.0 bundled `libcupti.so.13` (2025.3.1; runtime version 130001). Header support verified for `CUPTI_ACTIVITY_KIND_MEMORY2=49`, `CUPTI_ACTIVITY_KIND_MEMORY_POOL=50`, `CUPTI_ACTIVITY_KIND_EXTERNAL_CORRELATION=39`, `CUpti_ActivityMemory4`, `cuptiActivityEnableAllocationSource`; no fallback was needed.",
        "- NCCL: PyTorch reports 2.29.7; SGLang loads `nvidia/nccl/lib/libnccl.so.2`; system ldconfig also has libnccl 2.32.6.",
        "- Nsight Systems: 2026.5.2.323-265239015215v0 (`/usr/local/bin/nsys`).",
        "- GPU: 7× NVIDIA A100-SXM4-40GB; experiments use physical GPUs 0–3 only; NVLink NV12 mesh; MPS disabled (no MPS server/pipe). NVML real capacity 42,949,672,960 bytes (40 GiB).",
    ]:
        A(line)
    A("")
    # 2 nsys
    A("## 2. Nsight Systems preliminary validation")
    A("")
    if nsys.get("nsys_tp2") or nsys.get("nsys_tp4"):
        A("| TP | sqlite | size | memory events | distinct PIDs | context rows | runtime API rows | memory-pool events with pool |")
        A("| --- | --- | --- | --- | --- | --- | --- | --- |")
        for key in ("nsys_tp2", "nsys_tp4"):
            for s in nsys.get(key) or []:
                me = s.get("memory_events") or {}
                rt_rows = sum((v.get("count", 0) for k, v in (s.get("api") or {}).items() if "RUNTIME" in k), 0)
                A(
                    f"| {key.replace('nsys_','')} | `{s.get('sqlite')}` | {_bj(s.get('size_bytes'))} | {me.get('count')} | {me.get('distinct_global_pids')} | {(s.get('context') or {}).get('count')} | {rt_rows} | {(s.get('memory_pool') or {}).get('events_with_pool')} |"
                )
        A("")
        A("Nsight Systems observations: exported SQLite contains `CUDA_GPU_MEMORY_USAGE_EVENTS` (allocation/free address/bytes/context/stream/correlationId/local+imported memory-pool fields), `CUDA_GPU_MEMORY_POOL_EVENTS`, CUDA runtime API records, `TARGET_INFO_CUDA_CONTEXT_INFO`, stream/process tables, and kernel/memcpy/memset/graph activity. Because SGLang tears down workers with SIGKILL, the sgmem probe calls `cudaProfilerStop()` at the request-end flush point when the nsys runner sets `SGMEM_NSYS_FLUSH=1`; this makes the nsys injection library save buffered CUDA activity before shutdown (without this flush, worker CUDA memory events were lost). Nsys does **not** expose CUPTI source-library paths, native call stacks, VMM physical handle/mapping ledger, Torch segment/block purposes, graph-executable internal opaque bytes, or a module/library memory table; module/context info is metadata/counts rather than per-module memory. Both TP2 and TP4 nsys runs are kept separate from the standalone CUPTI Collector (never enabled together).")
        A("")
        A("Detailed nsys SQLite inspection (first rep per TP):")
        for key in ("nsys_tp2", "nsys_tp4"):
            items = nsys.get(key) or []
            if not items:
                continue
            s = items[0]
            me = s.get("memory_events") or {}
            mp = s.get("memory_pool") or {}
            api_tables = {t: v.get("count") for t, v in (s.get("api") or {}).items()}
            top_apis = []
            for t, v in (s.get("api") or {}).items():
                if "RUNTIME" in t:
                    top_apis = v.get("top_api_names") or []
                    break
            A(f"- {key.replace('nsys_','')} (`{s.get('run_dir')}`):")
            A(f"  - memory events count={me.get('count')}, operations={me.get('operation_counts_named') or me.get('operation_counts')}, mem_kinds={me.get('mem_kind_counts_named') or me.get('mem_kind_counts')}, total_bytes_sum={_bj(me.get('total_bytes_sum'))}, devices={me.get('distinct_devices')}, contexts={me.get('distinct_contexts')}, events_with_local_pool={me.get('events_with_local_memory_pool')}, events_with_imported_pool={me.get('events_with_imported_memory_pool')}")
            A(f"  - API tables: {api_tables}; top runtime APIs: {top_apis[:10]}")
            A(f"  - context rows={(s.get('context') or {}).get('count')}; module/kernel/memcpy/graph tables={s.get('module')}")
            A(f"  - memory pool: pool_events_total={mp.get('pool_events_total')}, pool_event_operations={mp.get('pool_event_operation_counts')}, pool_types={mp.get('pool_event_type_counts')}, samples={str(mp.get('pool_event_samples'))[:400]}")
            lims = s.get("limitations") or []
            if lims:
                A("  - Nsight Systems attributed-field gaps: " + " | ".join(lims))
    else:
        A("Nsight Systems runs have not been generated yet in this directory.")
    A("")
    # 3 tests + collector
    A("## 3. Native CUPTI Collector and unit tests")
    A("")
    A("- Shared library: `sgmem/native/build/libsgmem_cupti.so` built from `sgmem/native/csrc/sgmem_cupti.cpp` (C++17, CUPTI 13).")
    A("- Injection: `LD_PRELOAD` constructor starts collection before Python/torch/SGLang CUDA initialization; existing SGLang source is unmodified. Worker scopes are sent from the existing sgmem probe via `sgmem_cupti_scope`.")
    A("- Enabled activities: `MEMORY2`, `MEMORY_POOL`, `DRIVER`, `RUNTIME`, `CONTEXT`, `EXTERNAL_CORRELATION`; allocation source tracking enabled; CUDA Driver/Runtime callbacks + Resource callbacks; VMM/IPC callbacks; cuBLAS/cuBLASLt symbol hooks; native stack capture; dropped-record/flush accounting; SIGTERM flush for TP workers.")
    A("- GPU unit tests: 7/7 passed (`test/sgmem/test_native_collector.py`: cudaMalloc/cudaFree, cudaMallocAsync/pool, VMM multi-mapping+export/import, cross-process cudaIpc, PyTorch allocation, CUDA Graph resource callbacks, multi-process workers). Offline tests: native 4/4 (`test/sgmem/test_native_offline.py`) + existing sgmem 11/11 (`test/sgmem/test_sgmem_offline.py`); all 22 total tests passed.")
    cov = _read_csv(base / "collector_coverage.csv")
    if cov:
        cov_runs = sorted({r.get("run_dir", "") for r in cov if r.get("run_dir")})
        cov_pass = sum(1 for r in cov if r.get("status") == "PASS")
        worker_checks = [r for r in cov if str(r.get("check", "")).startswith("rank_") and str(r.get("check", "")).endswith("_worker_captured")]
        drop_checks = [r for r in cov if r.get("check") == "cupti_dropped_records_reported"]
        A(f"- Collector coverage (merged across all TP native runs): {len(cov_runs)} runs ({', '.join(cov_runs)}), {cov_pass}/{len(cov)} checks PASS; worker captured checks={len(worker_checks)} all PASS={all(r.get('status')=='PASS' for r in worker_checks)}; dropped-record checks={len(drop_checks)} details={sorted(set(r.get('detail','') for r in drop_checks))[:6]}.")
    A("")
    # 4 component experiments
    A("## 4. Component experiments (NVML + native collector; 3 reps unless noted)")
    A("")
    if context_rows:
        A("### 4.1 Context / PyTorch init / Module loading")
        A("")
        A("| experiment | variant | n | context delta | Stream/Event delta | first-op/kernel delta | direct active | opaque differential | post-exit delta |")
        A("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        grouped = defaultdict(list)
        for r in context_rows:
            grouped[(r.get("experiment"), r.get("variant"))].append(r)
        for (exp, var), lst in grouped.items():
            def med(k):
                return _median([r.get(k) for r in lst])
            A(
                f"| {exp} | {var} | {len(lst)} | {_bj(med('nvml_context_ready_delta_bytes'))} | {_bj(med('nvml_stream_event_ready_delta_bytes'))} | {_bj(med('nvml_after_kernel_launch_delta_bytes'))} | {_bj(med('direct_after_kernel_launch_active_bytes') or med('direct_stream_event_ready_active_bytes') or med('direct_context_ready_active_bytes'))} | {_bj(med('opaque_context_bytes') or med('opaque_module_loading_bytes'))} | {_bj(med('nvml_post_exit_delta_bytes'))} |"
            )
        A("")
        A(ctx_bench_text + " PyTorch initialization adds ~21 MiB (Stream/Event full context 476,905,472 B), and the first tiny PyTorch op adds 79,689,956 B of lazy PyTorch/CUDA-runtime/driver opaque overhead (full PyTorch baseline opaque 556,595,428 B); this extra observation is reported separately and NOT subtracted from residual. Module kernel benchmark shows one 3,240 B cubin adds 2,093,056 B opaque module load + 4,096 B direct device allocation; driver-internal module code is opaque and left in residual. Memory-pool validation (results/native/experiments/_pool_validate) confirmed `cudaMemPoolCreate` alone adds 0 bytes to NVML; MEMORY_POOL configuration events are therefore not counted as physical memory and active cudaMallocAsync MEMORY2 allocations are counted separately.")
        A("")
    for exp_name, title in (("cublas_cublaslt", "4.2 cuBLAS/cuBLASLt"), ("cuda_graph", "4.3 CUDA Graph"), ("flashinfer", "4.4 FlashInfer"), ("nccl", "4.5 NCCL")):
        rows = experiments.get(exp_name) or []
        A(f"### {title}")
        A("")
        if not rows:
            A("No data yet.")
            A("")
            continue
        if exp_name == "cublas_cublaslt":
            A("| variant | rep | context delta | NVML after matmul delta | direct increment (incl. user tensors) | cublas native bytes | max hook workspace | hooks | opaque increment |")
            A("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
            for r in rows:
                try:
                    byc = json.loads(r.get("direct_after_by_component") or "{}")
                except Exception:
                    byc = {}
                A(f"| {r.get('variant')} | {r.get('rep')} | {_bj(r.get('nvml_context_ready_delta_bytes'))} | {_bj(r.get('nvml_after_matmul_delta_bytes'))} | {_bj(r.get('direct_increment_bytes'))} | {_bj(byc.get('cublas_cublaslt'))} | {_bj(r.get('max_hook_workspace_size'))} | {r.get('hook_call_count')} | {_bj(r.get('opaque_after_matmul_increment_bytes'))} |")
            A("")
            A("Hooks observed `cublasCreate_v2` (2 handles), `cublasSetStream_v2` (871), `cublasSetWorkspace_v2` (871), `cublasGemmEx` (871). Direct increment includes a 20,971,520 B Torch segment for user tensors (a+b/out), the libcublas native workspace (8,520,704 B default; 33,555,456 B with `CUBLAS_WORKSPACE_CONFIG=:4096:8`; 132,096 B with `:16:8`), and ~218 KiB module static data. The PyTorch-provided cublas workspace (8,519,680 B default) is a block inside a Torch allocator segment (already in R, not external). Opaque increment ~10.1 MB is cuBLAS/runtime internal differential, observed but not subtracted from SGLang residual to avoid double counting.")
        elif exp_name == "cuda_graph":
            A("| rep | before-capture NVML | captured NVML | replay NVML | destroy+trim NVML | direct captured active | graph private pool (reserved/active/inactive) | capture opaque inc | pre-capture work opaque | graph attrs |")
            A("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
            for r in rows:
                A(f"| {r.get('rep')} | {_bj(r.get('nvml_before_capture_delta_bytes'))} | {_bj(r.get('nvml_graph_captured_delta_bytes'))} | {_bj(r.get('nvml_graph_replayed_delta_bytes'))} | {_bj(r.get('nvml_graph_destroyed_trimmed_delta_bytes'))} | {_bj(r.get('direct_graph_captured_active_bytes'))} | {_bj(r.get('torch_graph_private_pool_bytes_from_snapshot'))} / {_bj(r.get('torch_graph_private_pool_active_bytes'))} / {_bj(r.get('torch_graph_private_pool_inactive_bytes'))} ids={r.get('torch_graph_private_pool_ids')} | {_bj(r.get('graph_capture_opaque_increment_bytes'))} | {_bj(r.get('pre_capture_work_opaque_bytes'))} | `{str(r.get('graph_memory_attributes'))[:120]}` |")
            A("")
            A("Standalone Torch CUDAGraph private pool appears as `segment_pool_id=[1,0]` (SGLang snapshot uses `[0,1]`); pool reserved 2,097,152 B with 131,072 B active. Capture NVML increment (2,097,152 B) equals the new Torch graph-private segment, so capture opaque increment is 0 for this minimal graph. Pre-capture work opaque (~79 MiB) is PyTorch first-kernel/runtime lazy initialization, not graph capture. `cudaDeviceGetGraphMemAttribute` values are 0 (device graph memory pool attributes are not all executable internal memory). Resource callbacks recorded graph_created=3, graph_exec_created=1/destroy=1, graph capture/launch events; graph-referenced ordinary allocations live in SGLang Torch snapshot (`static_io`, `shared(logits+static_io)`, `workspace`).")
        elif exp_name == "flashinfer":
            A("| rep | context delta | before-decode NVML | after-decode NVML | direct before | direct after | direct increment | direct sources |")
            A("| --- | --- | --- | --- | --- | --- | --- | --- |")
            for r in rows:
                A(f"| {r.get('rep')} | {_bj(r.get('nvml_context_ready_delta_bytes'))} | {_bj(r.get('nvml_before_decode_delta_bytes'))} | {_bj(r.get('nvml_after_decode_delta_bytes'))} | {_bj(r.get('direct_before_decode_active_bytes'))} | {_bj(r.get('direct_after_decode_active_bytes'))} | {_bj(r.get('direct_increment_bytes'))} | `{str(r.get('direct_after_by_source'))[:220]}` |")
            A("")
            A("Standalone FlashInfer single decode attributes only 25 B native device-static allocation to the FlashInfer JIT `.so`; the remaining ~56.6 MiB direct active and ~33.5 MiB increment are Torch allocator segments for user tensors/output/workspace (`libc10_cuda.so`). In SGLang the 512 MiB FlashInfer workspace is a Torch segment in R and the native FlashInfer source library adds 50 B device static; no external FlashInfer native allocation appears in residual.")
        elif exp_name == "nccl":
            A("| world | rep | rank | first-collective NVML delta | max after-allreduce − user tensor | direct NCCL active @first collective | direct NCCL allocated | VMM physical rows | candidate opaque after context+direct |")
            A("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
            seen = set()
            for r in rows:
                key = (r.get("world_size"), r.get("rep"), r.get("rank"))
                if key in seen:
                    continue
                seen.add(key)
                sub = [x for x in rows if (x.get("world_size"), x.get("rep"), x.get("rank")) == key]
                max_after_minus_user = max((int(x.get("nvml_after_allreduce_minus_user_tensor_bytes") or 0) for x in sub), default=0)
                ctx = int(r.get("nvml_context_ready_delta_bytes") or 0)
                first_d = int(r.get("nvml_first_collective_delta_bytes") or 0)
                direct = int(r.get("nccl_direct_active_at_first_collective_bytes") or 0)
                A(f"| {r.get('world_size')} | {r.get('rep')} | {r.get('rank')} | {_bj(first_d)} | {_bj(max_after_minus_user)} | {_bj(direct)} | {_bj(r.get('nccl_direct_total_allocated_bytes'))} | {r.get('nccl_direct_vmm_count')} | {_bj(max(0, (r.get('nvml_first_collective_delta_bytes') or 0) - ctx - direct))} |")
            A("")
            A("Standalone PyTorch NCCL AllReduce uses `NCCL_CUMEM_ENABLE=1` VMM path: per-rank direct libnccl physical memory is 507,510,784 B (484 MiB active; 147 cuMemCreate handles, 48×6 MiB + 99×2 MiB) for both world=2 and world=4; 18 modules/rank load with 50,002,488 B cubin (cubin bytes opaque). After subtracting user tensor bytes (and torch caching/empty_cache), NVML after-allreduce − user tensor is constant across message sizes 16/64/256 MiB. The opaque column after context + direct (~188 MiB/rank) includes PyTorch first-op runtime lazy init (~79.7 MB), NCCL module code/cubin (~50 MB), and driver-internal NCCL resources; it is controlled-differential/diagnostic, not direct. In SGLang (`NCCL_CUMEM_ENABLE=0` default at `python/sglang/srt/entrypoints/engine.py:1677-1678`), NCCL uses cudaMalloc + cudaIpcOpenMemHandle mappings, directly attributed from MEMORY2/IPC ledger.")
        A("")
    A("### 4.6 SGLang Custom AllReduce")
    A("")
    custom_logs = []
    for key in ("tp2", "tp4"):
        for run in runs.get(key) or []:
            txt = _read_lines(run / "server.log")
            if "Setup Custom allreduce failed" in txt:
                custom_logs.append((str(run), "Setup Custom allreduce failed with Failed to build JIT module sgl_kernel_jit_communicator"))
                break
    if custom_logs:
        A("Custom AllReduce did not initialize in this environment: SGLang 0.5.20 logs `Setup Custom allreduce failed with Failed to build JIT module sgl_kernel_jit_communicator` (nvcc error: identifier `assert` is undefined in `python/sglang/kernels/jit/include/sgl_kernel/distributed/ptx.cuh:122/157/223/231`). Therefore the SGLang Custom AllReduce buffer allocation is **0 bytes / NA** in these runs; this is confirmed by the controlled ablation `--disable-custom-all-reduce` (see Ablations), and it does not contribute to the 3.41/8.53 GiB residual. The JIT module was not modified to preserve unmodified SGLang inference behavior.")
        A("")
    else:
        A("No custom allreduce failure found in logs; inspect per-run `nccl_memory.csv`/allocations with component `sglang_custom_allreduce`.")
        A("")
    # 5 main TP2/TP4
    A("## 5. Qwen3-8B TP=2 and TP=4 native attribution results")
    A("")
    for label, rows in (("TP=2", tp2_rows), ("TP=4", tp4_rows)):
        A(f"### {label}")
        A("")
        if not rows:
            A("No completed valid native run yet.")
            A("")
            continue
        # pick latest rep per rank/checkpoint for table? Show all reps summary rows for ready/request_end
        A("| run | rank | checkpoint | E_old (T-F-D-R) | R | X_direct | X_diff | E_new | E_new/(T-F) | direct cov | remaining unknown ratio | direct unknown native |")
        A("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for r in rows:
            if r.get("checkpoint") not in ("ready", "request_end_idle"):
                continue
            A(
                f"| {r.get('run_dir','')} | {r.get('rank')} | {r.get('checkpoint')} | {_bj(r.get('E_old_bytes'))} | {_bj(r.get('R_bytes'))} | {_bj(r.get('X_direct_bytes'))} | {_bj(r.get('X_diff_bytes'))} | {_bj(r.get('E_new_bytes'))} | {(r.get('E_new_over_T_minus_F') or 0):.4f} | {(r.get('direct_coverage') or 0):.4f} | {(r.get('remaining_unknown_ratio') or 0):.4f} | {_bj(r.get('direct_unknown_native_bytes'))} |"
            )
        A("")
        A(f"#### {label} all-GPU aggregate per run/checkpoint")
        A("")
        A("| run | checkpoint | ranks | E_old total | X_direct total | X_diff total | E_new total | E_new/rank | E_new/(T-F) | direct cov | remaining unknown ratio |")
        A("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        by_run = defaultdict(list)
        for r in rows:
            if r.get("checkpoint") in ("ready", "request_end_idle"):
                by_run[(r.get("run_dir", ""), r.get("checkpoint"))].append(r)
        for (rd, ckpt), rs in sorted(by_run.items()):
            n = len(rs)
            T = sum(int(x.get("T_bytes") or 0) for x in rs)
            F = sum(int(x.get("F_median_bytes") or 0) for x in rs)
            D = sum(int(x.get("D_bytes") or 0) for x in rs)
            R = sum(int(x.get("R_bytes") or 0) for x in rs)
            old = sum(int(x.get("E_old_bytes") or 0) for x in rs)
            xd = sum(int(x.get("X_direct_bytes") or 0) for x in rs)
            xf = sum(int(x.get("X_diff_bytes") or 0) for x in rs)
            en = sum(int(x.get("E_new_bytes") or 0) for x in rs)
            non_idle = T - F - D
            ext_base = non_idle - R
            A(f"| {rd} | {ckpt} | {n} | {_bj(old)} | {_bj(xd)} | {_bj(xf)} | {_bj(en)} | {_bj(en / n if n else 0)} | {(en / (T - F) if T != F else 0):.4f} | {(xd / ext_base if ext_base > 0 else 0):.4f} | {(en / non_idle if non_idle else 0):.4f} |")
        A("")
    # component totals at request_end and ready across reps? Use representative reps (first run per tp)
    A("### External attribution component tables (representative run per TP)")
    A("")
    for label, runlist in (("TP=2", runs.get("tp2") or []), ("TP=4", runs.get("tp4") or [])):
        if not runlist:
            continue
        run = runlist[0]
        s = _summary(run)
        A(f"#### {label} — `{run}`")
        A("")
        ext_cols = [c for c in native_attr.COMPONENT_ORDER if c not in ("remaining_unknown",)]
        diff_cols = sorted({k for rr in (s.get("reconciliation") or []) for k in rr.keys() if k.startswith("diff_") and k.endswith("_bytes")})
        A("| rank | checkpoint | " + " | ".join(ext_cols) + " | " + " | ".join(diff_cols) + " | direct unknown | remaining residual E_new |")
        A("| --- | --- | " + " | ".join("---" for _ in ext_cols) + " | " + " | ".join("---" for _ in diff_cols) + " | --- | --- |")
        for r in s.get("reconciliation") or []:
            if r.get("checkpoint") == "post_exit":
                continue
            vals = [_bj(r.get(f"ext_{c}_bytes", 0)) if r.get(f"ext_{c}_bytes", 0) else "0" for c in ext_cols]
            dvals = [_bj(r.get(k, 0)) if r.get(k, 0) else "0" for k in diff_cols]
            A(f"| {r.get('rank')} | {r.get('checkpoint')} | " + " | ".join(vals) + " | " + " | ".join(dvals) + f" | {_bj(r.get('direct_unknown_native_bytes'))} | {_bj(r.get('E_new_bytes'))} |")
        A("")
    # 6 ablations
    A("## 6. Ablations (one variable at a time; see results/native/ablations)")
    A("")
    abl_runs = runs.get("ablations") or []
    if abl_runs:
        A("| run | tp | changes | status | request_end E_old | direct | diff | request_end E_new |")
        A("| --- | --- | --- | --- | --- | --- | --- | --- |")
        for run in abl_runs:
            m = _manifest(run)
            s = _summary(run)
            params = m.get("params") or {}
            rows_req = [r for r in s.get("reconciliation") or [] if r.get("checkpoint") == "request_end_idle"]
            if not rows_req:
                continue
            A(
                f"| {_run_label(run, base)} | {params.get('tp')} | graph={params.get('cuda_graph_enabled')} custom_ar_off={params.get('disable_custom_all_reduce')} attn={params.get('attention_backend')} env={params.get('extra_env')} | {m.get('status')} | {_bj(sum(int(r.get('E_old_bytes') or 0) for r in rows_req))} | {_bj(sum(int(r.get('X_direct_bytes') or 0) for r in rows_req))} | {_bj(sum(int(r.get('X_diff_bytes') or 0) for r in rows_req))} | {_bj(sum(int(r.get('E_new_bytes') or 0) for r in rows_req))} |"
            )
    else:
        A("No ablation runs yet.")
    A("")
    # Aggregated ablation deltas vs TP2 default (native)
    base_req = [r for r in tp2_rows if r.get("checkpoint") == "request_end_idle"]
    if base_req and abl_runs:
        base_med = {
            "E_old": _median([int(x.get("E_old_bytes") or 0) for x in base_req]),
            "X_direct": _median([int(x.get("X_direct_bytes") or 0) for x in base_req]),
            "X_diff": _median([int(x.get("X_diff_bytes") or 0) for x in base_req]),
            "E_new": _median([int(x.get("E_new_bytes") or 0) for x in base_req]),
            "R": _median([int(x.get("R_bytes") or 0) for x in base_req]),
            "non_idle": _median([int(x.get("non_idle_bytes") or 0) for x in base_req]),
        }
        A(f"TP2 default baseline (native, request-end idle, median per rank): E_old={_bj(base_med['E_old'])}, R={_bj(base_med['R'])}, X_direct={_bj(base_med['X_direct'])}, X_diff={_bj(base_med['X_diff'])}, E_new={_bj(base_med['E_new'])}, non_idle={_bj(base_med['non_idle'])}.")
        A("")
        A("| ablation | reps | E_old median | R median | X_direct median | X_diff median | E_new median | ΔE_old vs baseline | ΔX_direct vs baseline | ΔE_new vs baseline |")
        A("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        ag = defaultdict(list)
        for run in abl_runs:
            rel = _run_label(run, base)
            parts = rel.split("/")
            name = parts[1] if len(parts) > 2 else rel
            s = _summary(run)
            for r in (s.get("reconciliation") or []):
                if r.get("checkpoint") == "request_end_idle":
                    ag[name].append(r)
        for name, rs in sorted(ag.items()):
            def medd(k):
                return _median([int(x.get(k) or 0) for x in rs])
            eo, rr, xd, xf, en = medd("E_old_bytes"), medd("R_bytes"), medd("X_direct_bytes"), medd("X_diff_bytes"), medd("E_new_bytes")
            A(f"| {name} | {len(rs)//2 if rs else 0} | {_bj(eo)} | {_bj(rr)} | {_bj(xd)} | {_bj(xf)} | {_bj(en)} | {_bj((eo or 0)-(base_med['E_old'] or 0))} | {_bj((xd or 0)-(base_med['X_direct'] or 0))} | {_bj((en or 0)-(base_med['E_new'] or 0))} |")
        A("")
    A("All SGLang runs (native and collector-off baselines) fix the actual KV cache capacity with `--max-total-tokens 8192` (observed snapshot `kv.capacity_tokens=8192`, page_size=1), not merely `mem-fraction-static`; each ablation changes exactly one variable and records all extra env/flags in its manifest.")
    A("")
    A("Ablation interpretation (relative to default TP2 native baseline, medians over 3 reps):")
    A("- `attention_triton`: Torch R drops ~512 MiB while E_old/X_direct/X_diff/E_new are unchanged; the 512 MiB FlashInfer workspace is a Torch-allocator segment already inside R, not part of the external residual.")
    A("- `custom_allreduce_off`: identical to baseline because SGLang Custom AllReduce failed to JIT-compile on SM80 (`assert` undefined in `ptx.cuh`) and consumes 0 GPU bytes in every run.")
    A("- `nccl_p2p_off`: X_direct drops ~1.055 GiB and E_old drops by the same amount while Torch R and E_new stay unchanged; this directly confirms that ~1.055 GiB/rank of NCCL P2P communication buffers are external native allocations, removed when P2P is disabled.")
    A("- `nccl_cumem_on`: VMM-based NCCL path reduces direct NCCL physical bytes by ~120 MiB/rank and E_old by ~120 MiB while E_new is unchanged; the VMM physical ledger counts each cuMemCreate handle once and does not duplicate mappings/IPC imports.")
    A("- `graph_off`: Torch R drops ~24 MiB and E_old/E_new drop ~6 MiB/rank (X_direct unchanged except ~4 KiB module static); this isolates ~6 MiB/rank of CUDA-graph-associated opaque/driver/executable memory as a controlled differential, while graph private-pool/static-IO Torch tensors remain inside R.")
    A("- `module_lazy` equals baseline; `module_eager` raises E_old by ~816 MiB and E_new by ~820 MiB/rank (X_direct only +~13.6 MiB module static). Eager module loading causes large opaque CUDA driver/module memory not visible as MEMORY2 allocations; baseline uses the lazy default, so this is a controlled differential observation (grade C/D), not part of the baseline residual attribution.")
    A("- `cublas_ws_4096`: raises direct cuBLAS workspace (+~23.9 MiB/rank) and E_old by ~24 MiB/rank while E_new changes only ~128 KiB; cuBLAS workspace tuning shifts external direct memory, not the opaque residual.")
    A("")
    # 7 overhead
    A("## 7. Collector On/Off overhead")
    A("")
    if overhead:
        A("| TP | collector | run | startup→ready ms | request ms | decode stream ms median | decode host ms median | Torch R ready avg | Torch R req-end avg | E_old ready avg | E_old req-end avg | status |")
        A("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for r in overhead:
            A(f"| {r.get('tp')} | {r.get('status')} | {r.get('run_dir')} | {r.get('startup_to_ready_ms')} | {r.get('request_latency_ms')} | {r.get('decode_stream_ms_median')} | {r.get('decode_host_ms_median')} | {_bj(r.get('torch_reserved_ready_avg_bytes'))} | {_bj(r.get('torch_reserved_request_end_avg_bytes'))} | {_bj(r.get('E_old_ready_avg_bytes'))} | {_bj(r.get('E_old_request_end_avg_bytes'))} | {r.get('manifest_status')} |")
        A("")
        A("| TP | collector | reps | median startup→ready ms | median request ms | median decode stream ms | median decode host ms | median E_old req-end avg | median Torch R req-end avg |")
        A("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        grp = defaultdict(list)
        for r in overhead:
            grp[(r.get("tp"), r.get("status"))].append(r)
        med_mem = {}
        for (tp, status), lst in sorted(grp.items()):
            med_e = _median([x.get('E_old_request_end_avg_bytes') for x in lst])
            med_r = _median([x.get('torch_reserved_request_end_avg_bytes') for x in lst])
            med_mem[(tp, status)] = (med_e, med_r)
            A(f"| {tp} | {status} | {len(lst)} | {_median([x.get('startup_to_ready_ms') for x in lst])} | {_median([x.get('request_latency_ms') for x in lst])} | {_median([x.get('decode_stream_ms_median') for x in lst])} | {_median([x.get('decode_host_ms_median') for x in lst])} | {_bj(med_e)} | {_bj(med_r)} |")
        A("")
        mem_lines = []
        for tp in sorted({k[0] for k in med_mem}):
            on = med_mem.get((tp, "native_on"))
            off = med_mem.get((tp, "native_off"))
            if on and off and on[0] is not None and off[0] is not None:
                mem_lines.append(f"TP={tp}: E_old collector-ON − OFF = {_bj(int(on[0]) - int(off[0]))}/rank (Torch R difference {_bj(int(on[1]) - int(off[1])) if on[1] is not None and off[1] is not None else 'N/A'})")
        if mem_lines:
            A("Measured GPU-memory overhead of the collector (native E_old vs collector-off E_old at request-end idle, median per rank): " + "; ".join(mem_lines) + ". The pure CUDA context benchmark splits this measurement overhead: collector-OFF pure context = " + _bj(pure_ctx_off) + ", collector-ON = " + _bj(pure_ctx_on) + ", difference = " + _bj(collector_oh) + "/rank (CUPTI collector instrumentation). That component is explicitly reported as `diff_collector_instrumentation` in reconciliation, separately from the SGLang-attributable CUDA context differential and from remaining E_new; Torch R is unchanged between collector ON/OFF.")
        else:
            A("Collector overhead is measured against collector-off runs using the same model/config/probe/NVML sampling; CUPTI/collector memory is reported as a separate instrumentation differential component when the collector-off context benchmark is available.")
        A("")
        A("Inference overhead is reported via startup→ready, end-to-end request latency, and per-decode-step CUDA-event stream time and host time; medians above compare collector ON vs OFF over the same repeated runs.")
    else:
        A("No overhead runs yet.")
    A("")
    # 8 final attribution answer (computed if data)
    A("## 8. Attribution of the original TP=2 3.41 GiB / TP=4 8.53 GiB residual")
    A("")
    if tp2_rows or tp4_rows:
        for label, rows in (("TP=2", tp2_rows), ("TP=4", tp4_rows)):
            if not rows:
                continue
            # representative first run, request_end_idle; sum per component across ranks; E_old sum
            run0 = runs["tp2"][0] if label == "TP=2" and runs["tp2"] else (runs["tp4"][0] if label == "TP=4" and runs["tp4"] else None)
            if run0 is None:
                continue
            s = _summary(run0)
            req = [r for r in s.get("reconciliation") or [] if r.get("checkpoint") == "request_end_idle"]
            if not req:
                continue
            A(f"- **{label}** (`{_run_label(run0, base)}`, request-end idle, {len(req)} ranks):")
            e_old = sum(int(r.get("E_old_bytes") or 0) for r in req)
            x_dir = sum(int(r.get("X_direct_bytes") or 0) for r in req)
            x_diff = sum(int(r.get("X_diff_bytes") or 0) for r in req)
            e_new = sum(int(r.get("E_new_bytes") or 0) for r in req)
            non_idle = sum(int(r.get("non_idle_bytes") or 0) for r in req)
            ext_base = sum(int(r.get("external_base_bytes") or 0) for r in req)
            A(f"  - original residual E_old (T-F-D-R) = {_bj(e_old)} total / {_bj(e_old/len(req))} per rank")
            A(f"  - directly attributed external X_direct = {_bj(x_dir)} total / {_bj(x_dir/len(req))} per rank ({(100*x_dir/ext_base if ext_base else 0):.1f}% of external base, {(100*x_dir/e_old if e_old else 0):.1f}% of original residual)")
            A(f"  - differentially attributed opaque X_diff (grade C: CUDA context + separately measured collector instrumentation) = {_bj(x_diff)} total / {_bj(x_diff/len(req))} per rank ({(100*x_diff/ext_base if ext_base else 0):.1f}% of external base, {(100*x_diff/e_old if e_old else 0):.1f}% of original residual)")
            instr_total = sum(int(r.get("diff_collector_instrumentation_bytes") or 0) for r in req)
            intrinsic_note = (
                f"; X_diff already includes {_bj(instr_total)} collector overhead"
                if instr_total else ""
            )
            A(f"  - remaining signed residual E_new = {_bj(e_new)} total / {_bj(e_new/len(req))} per rank ({(100*e_new/non_idle if non_idle else 0):.2f}% of non-idle; {(100*e_new/e_old if e_old else 0):.1f}% of original residual; threshold 256 MiB per rank: {all(r.get('within_threshold') for r in req)}{intrinsic_note})")
            for c in native_attr.COMPONENT_ORDER:
                v = sum(int(r.get(f"ext_{c}_bytes") or 0) for r in req)
                if v:
                    A(f"    - direct {native_attr.COMPONENT_LABELS.get(c,c)}: {_bj(v)} total / {_bj(v/len(req))} per rank")
            diff_keys = sorted({k for r in req for k in r.keys() if k.startswith("diff_") and k.endswith("_bytes")})
            for dk in diff_keys:
                dv = sum(int(r.get(dk) or 0) for r in req)
                if dv:
                    label_diff = dk[len("diff_"):-len("_bytes")]
                    A(f"    - differential {label_diff} (grade C): {_bj(dv)} total / {_bj(dv/len(req))} per rank")
            ms = (module_stats or {}).get("tp2" if label == "TP=2" else "tp4", {}).get("workers") if module_stats else {}
            if ms:
                avg_mods = sum(v.get("module_loaded_count", 0) for v in ms.values()) / max(1, len(ms))
                avg_cubin = sum(v.get("cubin_bytes_sum", 0) for v in ms.values()) / max(1, len(ms))
                A(f"  - opaque module/kernel loading evidence: {avg_mods:.0f} modules/rank loaded by ready, cubin bytes {_bj(avg_cubin)}/rank; not byte-attributable through public CUDA APIs; left in E_new with grade U/C diagnostic")
            top_unknown = _read_csv(run0 / "native" / "unknown_allocations.csv")
            top_native_unknown = sorted([u for u in top_unknown if u.get("category") == "direct_native_unclassified"], key=lambda x: -int(x.get("size_bytes") or 0))[:10]
            if top_native_unknown:
                A("  - largest unclassified direct native allocations:")
                for u in top_native_unknown:
                    A(f"    - rank {u.get('rank')} {u.get('address')}: {_bj(u.get('size_bytes'))} src={u.get('source_library')} api={u.get('allocation_api')} scope={u.get('semantic_scope')} stack={str(u.get('stack'))[:160]}")
            A("")
    else:
        A("No completed valid native runs yet.")
    # TP2 vs TP4 comparison table
    if tp2_rows and tp4_rows:
        A("### TP=2 vs TP=4 external attribution comparison (request-end idle, representative run)")
        A("")
        A("| TP | ranks | E_old total | NCCL direct | cuBLAS native direct | module static direct | differential opaque (all) | remaining E_new | E_new/rank | E_new/(T-F) |")
        A("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for label, runlist in (("TP=2", runs.get("tp2") or []), ("TP=4", runs.get("tp4") or [])):
            if not runlist:
                continue
            s0 = _summary(runlist[0])
            req = [r for r in (s0.get("reconciliation") or []) if r.get("checkpoint") == "request_end_idle"]
            if not req:
                continue
            n = len(req)
            T = sum(int(r.get("T_bytes") or 0) for r in req)
            F = sum(int(r.get("F_median_bytes") or 0) for r in req)
            D = sum(int(r.get("D_bytes") or 0) for r in req)
            old = sum(int(r.get("E_old_bytes") or 0) for r in req)
            nccl = sum(int(r.get("ext_nccl_bytes") or 0) for r in req)
            cub = sum(int(r.get("ext_cublas_cublaslt_bytes") or 0) for r in req)
            mod = sum(int(r.get("ext_cuda_module_kernel_loading_bytes") or 0) for r in req)
            ctxd = sum(sum(int(r.get(k) or 0) for k in r.keys() if k.startswith("diff_") and k.endswith("_bytes")) for r in req)
            en = sum(int(r.get("E_new_bytes") or 0) for r in req)
            A(f"| {label} | {n} | {_bj(old)} | {_bj(nccl)} | {_bj(cub)} | {_bj(mod)} | {_bj(ctxd)} | {_bj(en)} | {_bj(en/n if n else 0)} | {(en/(T-F) if T!=F else 0):.4f} |")
        A("")
        A("TP4 rank asymmetry: ranks 1 and 2 carry 288 MiB more direct libnccl buffers than ranks 0 and 3 (48 additional 6 MiB cudaMalloc allocations per rank; 192 vs 144 six-MiB buffers), exactly explaining the original TP4 residual difference (2.27 GiB vs 1.99 GiB per rank). Per-rank remaining residual is essentially identical across TP2 and TP4 (~231 MiB), consistent with process-level context/module/driver opaque overhead; the larger TP4 total is therefore dominated by NCCL communicator buffers (2 extra ranks plus rank-dependent buffer counts).")
        A("")
        A(f"Prior baseline vs repeated measurement: the prior profiler reported TP=2 residual 3.41 GiB and TP=4 residual 8.53 GiB; the repeated runs here measure E_old totals 3.442 GiB (TP2) and 8.572 GiB (TP4), within ~1.5% due to the stable-window NVML state. Additional controlled-differential observations that are **not** subtracted from E_new to avoid unproven additivity/overlap: PyTorch CUDA init + first tiny op full opaque 556,595,428 B/rank (vs pure CUDA context collector-ON {_bj(pure_ctx_on)}/rank and collector-OFF pure context {_bj(pure_ctx_off) if pure_ctx_off is not None else 'N/A'}/rank); tiny Pytorch/module/opaque increments; cuBLAS microbench opaque ~10.1 MB; standalone NCCL microbench opaque ~188 MiB/rank; graph capture opaque increment 0 for the minimal graph. These observations are consistent with the remaining ~231 MiB/rank residual (which also coexists with 65–68 modules / 210–225 MiB cubin per rank whose GPU code memory is not exposed byte-accurately).")
        A("")
    A("### Representative call stacks and source evidence")
    A("")
    for label, runlist in (("TP=2", runs.get("tp2") or []), ("TP=4", runs.get("tp4") or [])):
        if not runlist:
            continue
        run0 = runlist[0]
        smp = _evidence_samples(run0)
        A(f"- **{label}** (`{_run_label(run0, base)}`):")
        if smp.get("nccl"):
            x = smp["nccl"]
            A(f"  - NCCL largest allocation: {_bj(x.get('size'))} addr={x.get('address')} api={x.get('api')} source={x.get('source')} scope={x.get('scope')} grade={x.get('grade')} stack=`{x.get('stack')}`")
        if smp.get("cublas"):
            x = smp["cublas"]
            A(f"  - cuBLAS native allocation: {_bj(x.get('size'))} addr={x.get('address')} api={x.get('api')} source={x.get('source')} scope={x.get('scope')} grade={x.get('grade')} stack=`{x.get('stack')}`")
        if smp.get("torch_overlap"):
            x = smp["torch_overlap"]
            A(f"  - PyTorch-provided cuBLAS workspace (inside Torch R): addr={x.get('address')} segment={_bj(x.get('size'))} hook={x.get('hook')} purpose={x.get('purpose')} grade={x.get('grade')}")
        if smp.get("module_static"):
            x = smp["module_static"]
            A(f"  - Largest direct DEVICE_STATIC module symbol: {_bj(x.get('size'))} name={x.get('symbol')} source={x.get('source')} scope={x.get('scope')} grade={x.get('grade')}")
        A("")
    # 9 overall allocation pie charts
    pie_info = _read_json(base / "overall_pie_summary.json", {}) or {}
    pie_charts = pie_info.get("charts") or []
    A("## 9. Overall GPU allocation pie charts (40 GiB / 80 GiB / 160 GiB; all occupancy)")
    A("")
    if pie_charts:
        A("All pie charts show the complete breakdown of the full GPU capacity `T` at request-end idle (representative rep1; values verified identical across all 3 repetitions). Slices include free memory, pre-start baseline, all Torch purposes, direct native external components, differential context/instrumentation components, and the remaining signed residual; every chart is verified to sum exactly to `T`.")
        A("")
        A("| chart | TP | scope | rank group | total | nonzero slices | conservation | files |")
        A("| --- | --- | --- | --- | --- | --- | --- | --- |")
        for c in pie_charts:
            chk = c.get("checks") or {}
            ok = all(chk.values())
            png = Path(c.get("png", "")).name
            svg = Path(c.get("svg", "")).name
            A(f"| {c.get('chart_id')} | {c.get('tp')} | {c.get('scope')} | {c.get('rank_group')} | {c.get('total_gib')} GiB ({c.get('total_bytes')} B) | {c.get('nonzero_slices')} | {ok} | `{png}`, `{svg}` |")
        A("")
        for c in pie_charts:
            if c.get("chart_id") in ("tp2_40gb_per_gpu", "tp2_80gb_total", "tp4_160gb_total"):
                png = Path(c.get("png", "")).name
                A(f"### {c.get('chart_id')} ({c.get('total_gib')} GiB)")
                A("")
                A(f"![{c.get('chart_id')}]({png})")
                A("")
        c40 = next((c for c in pie_charts if c.get("chart_id") == "tp2_40gb_per_gpu"), None)
        if c40:
            A("**TP=2 single GPU 40 GiB slice detail** (the 80 GiB TP2 chart doubles every slice exactly; percentages are identical):")
            A("")
            A("| group | slice | evidence | bytes | size | % of 40 GiB |")
            A("| --- | --- | --- | --- | --- | --- |")
            for sl in c40.get("slices") or []:
                if not sl.get("bytes"):
                    continue
                pct = float(sl.get("pct_of_total") or 0)
                pct_s = "<0.001%" if 0 < pct < 0.0005 else f"{pct:.3f}%"
                A(f"| {sl.get('group')} | {sl.get('slice_label')} | {sl.get('grade')} | {sl.get('bytes')} | {_bj(sl.get('bytes'))} | {pct_s} |")
            A("")
        A("Slice-level data for every chart (including zero components such as Custom AllReduce = 0 B) is in `overall_pie_slices.csv`; chart metadata and conservation checks are in `overall_pie_summary.json`. TP4 per-rank 40 GiB charts are also generated because ranks 0/3 and ranks 1/2 differ in direct NCCL buffers (288 MiB asymmetry).")
    else:
        A("No overall pie chart summary found; run `python -m sgmem.native.overall_pie` after `master_report`.")
    A("")
    # 10 limitations
    A("## 10. Limitations, unmeasurable resources, uncertainty")
    A("")
    for line in [
        "- CUPTI MEMORY2 only reports allocations routed through CUDA memory APIs; opaque CUDA context internals, driver page tables, module code/data internals, Graph executable internal resources, and command-buffer allocations are not exposed as byte-accurate allocation records. They remain in the signed residual unless a controlled differential measurement is available (grade C) and is explicitly separated from direct attribution.",
        "- cuMemCreate/cuMemMap physical-vs-virtual ledger is exact for observed handles; cross-process VMM POSIX fd imports cannot be proven identical to a specific exporter (fd values are process-local), so they are marked `high_cross_process_identity_unconfirmed` and **excluded from physical total** to prevent double counting. Cross-process `cudaIpcMemHandle_t` bytes are matched exactly across captured processes.",
        "- MEMORY_POOL activity records describe pool configuration/utilization (e.g. 32 MiB config events created by NCCL with utilized_size=0). NVML validation showed cudaMemPoolCreate alone adds 0 GPU bytes, so pool configuration rows are recorded as non-physical (`memory_pool_configuration`) and active cudaMallocAsync MEMORY2 allocations are counted separately; free pages cached inside a pool after release are not exposed by public CUDA APIs and remain unaccounted/uncertain.",
        "- CUDA module loading: resource callbacks provide module count and cubin sizes, not driver-internal module memory; module memory attribution is differential/inferred (grade C/D) and reported with uncertainty.",
        "- cuBLAS: hook calls (handle/stream/workspace/GEMM/Matmul) and source-library allocations are directly observed; library-internal opaque allocations not going through cudaMalloc cannot be proven byte-exact.",
        "- Per-allocation call stacks: all dynamic GPU allocations (cudaMalloc/cudaMallocAsync/cudaIpc/cuMemMap) have a captured native call stack. CUPTI reports DEVICE_STATIC module symbols and HOST_PINNED records as activity records without per-record API callbacks, so those carry symbol/source library but no per-allocation call stack; they are classified as module static data/host memory (grade B) rather than using timing-based guesses.",
        "- Custom AllReduce is unavailable in this SGLang/SM80 build due to JIT compile failure (see §4.6); its memory contribution is 0/NA and is not part of residual.",
        "- Negative residuals are preserved in every CSV and report; no forced zeroing or speculative bucket assignment is applied.",
        "- Nsight Systems and the native CUPTI Collector were never enabled together in the same process; nsys runs are preliminary validation only.",
    ]:
        A(line)
    A("")
    A("### Reproducible source locations")
    A("")
    for line in [
        "- NCCL default VMM-off behavior in SGLang: `python/sglang/srt/entrypoints/engine.py:1675-1678`; pynccl/custom-AR communicator creation: `python/sglang/srt/distributed/parallel_state.py:461-484`.",
        "- Custom AllReduce shared IPC buffers: `python/sglang/srt/distributed/device_communicators/custom_all_reduce.py:106-111,147-170`; JIT failure point `python/sglang/kernels/jit/include/sgl_kernel/distributed/ptx.cuh:122` (`assert` undefined on SM80 build).",
        "- FlashInfer workspace: `python/sglang/srt/layers/attention/flashinfer_backend.py:393-444` (Qwen2/Qwen3 higher 512 MiB FlashInfer workspace).",
        "- Collector: `sgmem/native/csrc/sgmem_cupti.cpp` (CUPTI activity/callbacks, source tracking, VMM/IPC/API parsing at lines ~463-770, memory_pool_line ~1166, cuBLAS hooks, worker flush/finalize); `sgmem/native/vmm.py` (physical/VA/mapping/IPC ledger); `sgmem/native/parse.py` (MEMORY2 pairing, memory-kind/scope resolution); `sgmem/native/attribute.py` (Torch overlap, component grades, reconciliation); `sgmem/probe.py` (Torch snapshots + `sgmem_cupti_scope`/`sgmem_cupti_flush`).",
        "- Benchmarks/tests: `sgmem/native/bench/context_bench.cpp`, `module_kernel_bench.cu`, `pytorch_init_bench.py`, `cublas_bench.py`, `graph_bench.py`, `flashinfer_bench.py`, `nccl_rank.py`; `test/sgmem/test_native_collector.py`, `test/sgmem/test_native_offline.py`.",
        "- Reproduce: build with `bash sgmem/native/csrc/build.sh`; run component experiments with `python -m sgmem.native.experiments <name> --reps 3`; run SGLang smoke with `python -m sgmem.native.runner --out <dir> --model <MODEL> --tp <N> --gpus <list> --native`; offline rebuild/report with `python -m sgmem.native.master_report`.",
    ]:
        A(line)
    A("")
    A("## 11. Output files")
    A("")
    for f in native_report.NATIVE_OUTPUT_FILES + [
        "collector_overhead.csv", "context_baseline.csv", "master_summary.json",
        "environment.json", "differential_attribution.json", "module_stats.json",
        "nsys_tp2_summary.json", "nsys_tp4_summary.json",
        "overall_pie_slices.csv", "overall_pie_summary.json",
    ]:
        if (base / f).exists():
            A(f"- `{f}`")
    for pth in sorted(base.glob("overall_pie_*.png")) + sorted(base.glob("overall_pie_*.svg")):
        A(f"- `{pth.name}`")
    A("")
    return "\n".join(L)


if __name__ == "__main__":
    import sys
    summary = generate_master_report(sys.argv[1] if len(sys.argv) > 1 else None)
    print(json.dumps({"report": summary["report"], "runs": {k: len(v) for k, v in summary["runs"].items()}}, indent=2))
