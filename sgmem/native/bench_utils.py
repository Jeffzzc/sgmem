"""Utilities for standalone NVML + native CUPTI microbenchmarks."""

from __future__ import annotations

import csv
import json
import os
import signal
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

from sgmem import common, orchestrator
from sgmem.native import attribute as native_attr
from sgmem.native import parse as native_parse
from sgmem.native import vmm as native_vmm

NATIVE_LIB = Path(__file__).resolve().parent / "build" / "libsgmem_cupti.so"


def _median(vals):
    vals = sorted(vals)
    if not vals:
        return None
    n = len(vals)
    return vals[n // 2] if n % 2 else (vals[n // 2 - 1] + vals[n // 2]) / 2.0


def read_nvml(path: Path) -> list[dict]:
    rows = []
    try:
        with open(path, "r", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                try:
                    rows.append(
                        {
                            "wall_ns": int(r["wall_ns"]),
                            "mono_ns": int(r["mono_ns"]),
                            "gpu_index": int(r["gpu_index"]),
                            "uuid": r.get("uuid"),
                            "total_bytes": int(r["total_bytes"]),
                            "free_bytes": int(r["free_bytes"]),
                            "used_bytes": int(r["used_bytes"]),
                        }
                    )
                except Exception:
                    continue
    except FileNotFoundError:
        pass
    rows.sort(key=lambda r: r["wall_ns"])
    return rows


def read_markers(path: Path) -> list[dict]:
    out = []
    try:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    out.append(json.loads(line))
                except Exception:
                    pass
    except FileNotFoundError:
        pass
    out.sort(key=lambda r: int(r.get("wall_ns") or 0))
    return out


def _window_median(samples: list[dict], t0: int, t1: int):
    vals = [s["used_bytes"] for s in samples if t0 <= s["wall_ns"] <= t1]
    return _median(vals), len(vals)


def analyze_nvml_phases(nvml_rows: list[dict], markers: list[dict], marker_prefix: str = "") -> dict:
    by_gpu = defaultdict(list)
    for r in nvml_rows:
        by_gpu[r["gpu_index"]].append(r)
    markers = [m for m in markers if not marker_prefix or str(m.get("phase", "")).startswith(marker_prefix)]
    out = {"gpus": {}, "markers": markers}
    start = next((m for m in markers if m.get("phase", "").endswith("process_start")), markers[0] if markers else None)
    exit_m = next((m for m in reversed(markers) if m.get("phase", "").endswith("process_exit")), markers[-1] if markers else None)
    for gpu, samples in by_gpu.items():
        samples.sort(key=lambda r: r["wall_ns"])
        if not samples:
            continue
        t_first = samples[0]["wall_ns"]
        t_last = samples[-1]["wall_ns"]
        t_start = int(start["wall_ns"]) if start else t_first
        t_exit = int(exit_m["wall_ns"]) if exit_m else t_last
        base_vals = [s["used_bytes"] for s in samples if t_first <= s["wall_ns"] <= t_start - 100_000_000]
        if len(base_vals) < 3:
            base_vals = [s["used_bytes"] for s in samples if s["wall_ns"] <= t_start][:max(1, 20)]
        baseline = _median(base_vals)
        phases = {}
        for i, m in enumerate(markers):
            ph = m.get("phase")
            t0 = int(m.get("wall_ns") or 0)
            t_next = int(markers[i + 1].get("wall_ns") or 0) if i + 1 < len(markers) else t_exit + 2_000_000_000
            a = t0 + 120_000_000
            b = min(t_next - 50_000_000, t0 + 1_200_000_000)
            if b <= a:
                a, b = t0, min(t_next, t0 + 300_000_000)
            med, n = _window_median(samples, a, b)
            phases[ph] = {
                "wall_ns": t0,
                "used_median_bytes": med,
                "delta_vs_baseline_bytes": (med - baseline) if (med is not None and baseline is not None) else None,
                "samples": n,
                "detail": m.get("detail", ""),
            }
        post_vals = [s["used_bytes"] for s in samples if s["wall_ns"] >= t_exit + 500_000_000]
        post_med = _median(post_vals)
        post_free = _median([s["free_bytes"] for s in samples if s["wall_ns"] >= t_exit + 500_000_000])
        peak = max((s["used_bytes"] for s in samples), default=None)
        out["gpus"][gpu] = {
            "uuid": samples[0].get("uuid"),
            "total_bytes": samples[0].get("total_bytes"),
            "baseline_used_median_bytes": baseline,
            "baseline_samples": len(base_vals),
            "peak_used_bytes": peak,
            "peak_delta_vs_baseline_bytes": (peak - baseline) if (peak is not None and baseline is not None) else None,
            "post_exit_used_median_bytes": post_med,
            "post_exit_free_median_bytes": post_free,
            "post_exit_delta_vs_baseline_bytes": (post_med - baseline) if (post_med is not None and baseline is not None) else None,
            "phases": phases,
            "sampling_span_ns": t_last - t_first,
            "samples_total": len(samples),
        }
    return out


def analyze_standalone_native(raw_dir: Path, phase_times: dict[str, int]) -> dict:
    raw = native_parse.read_raw_dir(raw_dir)
    api_events, _ = native_parse.collect_api_events(raw)
    paired = native_parse.pair_allocations(raw, api_events, {})
    vmm_res = native_vmm.build_vmm_and_ipc(raw, api_events, paired["allocations"], raw["memory_pool"], {})
    att = native_attr.build_attribution({}, raw, paired, api_events, vmm_res)
    allocations = att["allocations"]
    out = {"allocation_count": len(allocations), "phases": {}, "processes": paired["processes"], "vmm_summary": vmm_res["summary"]}
    # active physical allocations (Memory2 physical) at each phase time
    for ph, t in phase_times.items():
        if not t:
            continue
        active = []
        for a in allocations:
            if not a.get("is_physical", True):
                continue
            t0 = int(a.get("allocation_epoch_ns") or a.get("allocation_timestamp_ns") or 0)
            t1 = a.get("free_epoch_ns")
            if not t0 or t0 > t:
                continue
            if t1 is not None and int(t1) <= t:
                continue
            active.append(a)
        by_comp = defaultdict(int)
        by_src = defaultdict(int)
        for a in active:
            by_comp[a.get("component") or "unknown"] += int(a.get("allocation_size") or 0)
            by_src[a.get("source_library") or "unknown"] += int(a.get("allocation_size") or 0)
        out["phases"][ph] = {
            "timestamp_wall_ns": t,
            "active_allocation_count": len(active),
            "active_total_bytes": sum(int(a.get("allocation_size") or 0) for a in active),
            "active_by_component": dict(by_comp),
            "active_by_source": dict(by_src),
            "active_allocations_top": [
                {
                    "allocation_id": a.get("allocation_id"),
                    "size": a.get("allocation_size"),
                    "component": a.get("component"),
                    "source_library": a.get("source_library"),
                    "allocation_api": a.get("allocation_api"),
                    "stack": (a.get("native_call_stack") or [])[:5],
                    "address": a.get("allocation_address"),
                }
                for a in sorted(active, key=lambda x: -int(x.get("allocation_size") or 0))[:10]
            ],
        }
    # all allocations summary by source/component
    by_comp = defaultdict(int)
    by_src = defaultdict(int)
    for a in allocations:
        by_comp[a.get("component") or "unknown"] += int(a.get("allocation_size") or 0)
        by_src[a.get("source_library") or "unknown"] += int(a.get("allocation_size") or 0)
    out["total_allocated_by_component"] = dict(by_comp)
    out["total_allocated_by_source"] = dict(by_src)
    out["resource_events"] = raw["resource_events"]
    out["cublas_hooks"] = raw["cublas_hooks"]
    out["memory_pool"] = raw["memory_pool"]
    out["cublas_rows"] = att["cublas"]
    out["nccl_rows"] = att["nccl"]
    out["graph_rows"] = att["graph"]
    return out


def run_single_process_bench(
    *,
    out_dir: Path,
    cmd: list[str],
    gpus: list[int],
    env_extra: dict | None = None,
    collector: bool = True,
    rank: int = 0,
    baseline_s: float = 2.0,
    post_s: float = 2.5,
    timeout: float = 600.0,
    marker_name: str = "markers.jsonl",
    raw_subdir: str = "raw",
    library=None,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    marker_path = out_dir / marker_name
    raw_dir = out_dir / raw_subdir
    tokens = list(gpus)
    env = os.environ.copy()
    env.update({str(k): str(v) for k, v in (env_extra or {}).items()})
    env["CUDA_VISIBLE_DEVICES"] = ",".join(str(g) for g in gpus)
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["SGMEM_BENCH_MARKER"] = str(marker_path)
    if collector:
        preload = str(library or NATIVE_LIB)
        if env.get("LD_PRELOAD"):
            preload = preload + ":" + env["LD_PRELOAD"]
        env.update(
            {
                "LD_PRELOAD": preload,
                "SGMEM_CUPTI_ENABLE": "1",
                "SGMEM_CUPTI_OUT_DIR": str(out_dir),
                "SGMEM_CUPTI_LIB": str(library or NATIVE_LIB),
                "SGMEM_CUPTI_STACKS": "1",
                "SGMEM_CUPTI_ALLOCATION_SOURCE": "1",
                "SGMEM_CUPTI_API_TRACE": "1",
                "SGMEM_CUPTI_TP_RANK": str(rank),
            }
        )
        # NB: collector writes <SGMEM_CUPTI_OUT_DIR>/raw ; set out_dir to parent if raw_subdir != raw
        if raw_subdir != "raw":
            env["SGMEM_CUPTI_OUT_DIR"] = str(out_dir / raw_subdir)
            raw_dir = out_dir / raw_subdir / "raw"
        else:
            raw_dir = out_dir / "raw"
    log_path = out_dir / "target.log"
    sampler_proc, _, _ = orchestrator._start_nvml_sampler(out_dir, tokens)
    try:
        time.sleep(baseline_s)
        with open(log_path, "w", encoding="utf-8") as lf:
            t0 = time.time_ns()
            proc = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                rc = proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except Exception:
                    proc.kill()
                try:
                    rc = proc.wait(timeout=10)
                except Exception:
                    os.killpg(proc.pid, signal.SIGKILL)
                    rc = proc.wait(timeout=5)
        exit_wall_ns = time.time_ns()
        time.sleep(post_s)
    finally:
        orchestrator._stop_nvml_sampler(sampler_proc, out_dir)
    nvml_rows = read_nvml(out_dir / "nvml.csv")
    markers = read_markers(marker_path)
    nvml_analysis = analyze_nvml_phases(nvml_rows, markers)
    phase_times = {m.get("phase"): int(m.get("wall_ns") or 0) for m in markers if m.get("phase")}
    native_analysis = None
    if collector and raw_dir.exists():
        try:
            native_analysis = analyze_standalone_native(raw_dir, phase_times)
        except Exception as exc:
            native_analysis = {"error": f"{type(exc).__name__}: {exc}"}
    result = {
        "out_dir": str(out_dir),
        "cmd": cmd,
        "env_extra": {k: (str(v)[:200] if "PRELOAD" not in str(k) else str(v)) for k, v in (env_extra or {}).items()},
        "collector_enabled": collector,
        "returncode": rc,
        "start_wall_ns": t0,
        "exit_wall_ns": exit_wall_ns,
        "markers": markers,
        "nvml": nvml_analysis,
        "native": native_analysis,
        "raw_dir": str(raw_dir) if collector else None,
        "target_log": str(log_path),
    }
    (out_dir / "benchmark.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def run_nccl_process_group(
    *,
    out_dir: Path,
    world_size: int,
    gpus: list[int],
    sizes_mib: str = "1,16,64,256",
    env_extra: dict | None = None,
    collector: bool = True,
    baseline_s: float = 2.0,
    post_s: float = 2.5,
    timeout: float = 600.0,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    marker_path = out_dir / "markers.jsonl"
    port = orchestrator._pick_free_port("127.0.0.1")
    sampler_proc, nvml_meta, _ = orchestrator._start_nvml_sampler(out_dir, list(gpus))
    time.sleep(baseline_s)
    uuids = []
    try:
        from sgmem.native.runner import _gpu_uuids

        uuids = _gpu_uuids(gpus)
    except Exception:
        uuids = []
    procs = []
    logs = []
    env_base = os.environ.copy()
    env_base.update({str(k): str(v) for k, v in (env_extra or {}).items()})
    env_base["CUDA_VISIBLE_DEVICES"] = ",".join(str(g) for g in gpus)
    env_base["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env_base["SGMEM_BENCH_MARKER"] = str(marker_path)
    env_base["MASTER_ADDR"] = "127.0.0.1"
    env_base["MASTER_PORT"] = str(port)
    env_base["WORLD_SIZE"] = str(world_size)
    env_base["SGMEM_NCCL_SIZES_MIB"] = sizes_mib
    if collector:
        preload = str(NATIVE_LIB)
        if env_base.get("LD_PRELOAD"):
            preload = preload + ":" + env_base["LD_PRELOAD"]
        env_base.update(
            {
                "LD_PRELOAD": preload,
                "SGMEM_CUPTI_ENABLE": "1",
                "SGMEM_CUPTI_OUT_DIR": str(out_dir),
                "SGMEM_CUPTI_LIB": str(NATIVE_LIB),
                "SGMEM_CUPTI_STACKS": "1",
                "SGMEM_CUPTI_ALLOCATION_SOURCE": "1",
                "SGMEM_CUPTI_API_TRACE": "1",
                "SGMEM_CUPTI_GPU_UUIDS": ",".join(uuids),
            }
        )
    for rank in range(world_size):
        env = env_base.copy()
        env["RANK"] = str(rank)
        env["LOCAL_RANK"] = str(rank)
        env["SGMEM_CUPTI_TP_RANK"] = str(rank)
        lf = open(out_dir / f"rank{rank}.log", "w", encoding="utf-8")
        logs.append(lf)
        cmd = [sys.executable, str(Path(__file__).resolve().parent / "bench" / "nccl_rank.py")]
        p = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
        procs.append(p)
    t0 = time.time_ns()
    exit_codes = []
    try:
        for p in procs:
            exit_codes.append(p.wait(timeout=timeout))
    except subprocess.TimeoutExpired:
        for p in procs:
            try:
                os.killpg(p.pid, signal.SIGTERM)
            except Exception:
                p.kill()
        exit_codes = [p.wait(timeout=10) for p in procs]
    exit_wall_ns = time.time_ns()
    for lf in logs:
        lf.close()
    time.sleep(post_s)
    orchestrator._stop_nvml_sampler(sampler_proc, out_dir)
    nvml_rows = read_nvml(out_dir / "nvml.csv")
    markers = read_markers(marker_path)
    nvml_analysis = analyze_nvml_phases(nvml_rows, markers)
    # phases are per rank interleaved; compute aggregate marker times per phase (median)
    phase_times = {}
    by_phase = defaultdict(list)
    for m in markers:
        by_phase[m.get("phase")].append(int(m.get("wall_ns") or 0))
    for ph, ts in by_phase.items():
        phase_times[ph] = _median(ts)
    native_analysis = None
    if collector and (out_dir / "raw").exists():
        try:
            native_analysis = analyze_standalone_native(out_dir / "raw", phase_times)
        except Exception as exc:
            native_analysis = {"error": f"{type(exc).__name__}: {exc}"}
    result = {
        "out_dir": str(out_dir),
        "world_size": world_size,
        "gpus": gpus,
        "gpu_uuids": uuids,
        "env_extra": env_extra or {},
        "sizes_mib": sizes_mib,
        "returncodes": exit_codes,
        "markers": markers,
        "nvml": nvml_analysis,
        "native": native_analysis,
    }
    (out_dir / "benchmark.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result
