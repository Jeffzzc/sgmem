"""Offline report builder for sgmem results. No GPU, torch or inference imports."""

from __future__ import annotations

import json
import math
import statistics
import time
from collections import defaultdict
from pathlib import Path

from sgmem import analysis, common, pie

BREAKDOWN_HEADER = [
    "run_id",
    "snapshot",
    "rank",
    "pid",
    "uuid",
    "gpu_index",
    "time_ns",
    "pool",
    "pool_id",
    "purpose",
    "detail",
    "address_start",
    "address_end",
    "bytes",
    "requested_bytes",
    "state",
    "alloc_gen",
    "live",
    "shared",
    "graph_referenced",
    "evidence",
    "confidence",
    "row_role",
]
COVERAGE_HEADER = ["run_id", "item", "status", "evidence_files", "detail"]
RECON_HEADER = [
    "run_id",
    "rank",
    "gpu_index",
    "uuid",
    "checkpoint",
    "snapshot_mono_ns",
    "window_start_ns",
    "window_end_ns",
    "samples",
    "T_bytes",
    "F_median_bytes",
    "D_bytes",
    "R_bytes",
    "X_evidence_bytes",
    "X_actual_bytes",
    "E_bytes",
    "non_idle_bytes",
    "E_over_non_idle",
    "threshold_bytes",
    "within_threshold",
    "negative_residual",
    "torch_unclassified_active_bytes",
    "torch_reserved_stats_bytes",
    "snapshot_block_sum_bytes",
    "notes",
]

MIB = common.MIB
GIB = common.GIB


def _i(value, default=None):
    try:
        if value in (None, "", "None"):
            return default
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _f(value, default=None):
    try:
        if value in (None, "", "None"):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _b(value) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("1", "true", "yes")


def _fmt_bytes(n) -> str:
    if n is None:
        return "NA"
    n = int(n)
    if abs(n) >= GIB:
        return f"{n / GIB:.2f} GiB"
    if abs(n) >= MIB:
        return f"{n / MIB:.1f} MiB"
    if abs(n) >= 1024:
        return f"{n / 1024:.1f} KiB"
    return f"{n} B"


def _fmt_mib(n) -> str:
    if n is None:
        return "NA"
    return f"{int(n) / MIB:.2f}"


def _md_table(headers: list[str], rows: list[list]) -> str:
    out = []
    out.append("| " + " | ".join(str(h) for h in headers) + " |")
    out.append("| " + " | ".join("---" for _ in headers) + " |")
    for row in rows:
        out.append(
            "| "
            + " | ".join(str(c).replace("|", "\\|").replace("\n", " ") for c in row)
            + " |"
        )
    return "\n".join(out)


def _ev_list(run_dir: Path, names: list[str]) -> str:
    parts = []
    for name in names:
        if (run_dir / name).exists():
            parts.append(name)
        else:
            parts.append(f"{name} (missing)")
    return "; ".join(parts)


def _read_nvml(run_dir: Path):
    path = run_dir / "nvml.csv"
    rows = []
    error = None
    try:
        raw = common.read_csv_dicts(path)
        for r in raw:
            item = {
                "mono_ns": _i(r.get("mono_ns")),
                "wall_ns": _i(r.get("wall_ns")),
                "gpu_index": _i(r.get("gpu_index")),
                "uuid": (r.get("uuid") or "").strip(),
                "total_bytes": _i(r.get("total_bytes")),
                "free_bytes": _i(r.get("free_bytes")),
                "used_bytes": _i(r.get("used_bytes")),
                "driver_reserved_bytes": _i(r.get("driver_reserved_bytes")),
                "interval_ns": _i(r.get("interval_ns")),
            }
            if item["mono_ns"] is not None and item["uuid"]:
                rows.append(item)
    except FileNotFoundError:
        error = "nvml.csv missing"
    except Exception as exc:
        error = f"nvml.csv unreadable: {type(exc).__name__}: {exc}"
    return rows, error


def _read_processes(run_dir: Path):
    path = run_dir / "nvml_processes.csv"
    rows = []
    error = None
    try:
        raw = common.read_csv_dicts(path)
        for r in raw:
            rows.append(
                {
                    "mono_ns": _i(r.get("mono_ns")),
                    "uuid": (r.get("uuid") or "").strip(),
                    "gpu_index": _i(r.get("gpu_index")),
                    "pid": _i(r.get("pid")),
                    "used_bytes": _i(r.get("used_bytes"), 0),
                    "process_name": r.get("process_name") or "",
                    "rank": _i(r.get("rank")),
                }
            )
    except FileNotFoundError:
        error = "nvml_processes.csv missing"
    except Exception as exc:
        error = f"nvml_processes.csv unreadable: {type(exc).__name__}: {exc}"
    return rows, error


def _load_rank(run_dir: Path, rank: int) -> dict:
    files = {
        "proc": f"rank{rank}.proc.json",
        "pre": f"rank{rank}_snapshot_pre_capture.json",
        "ready": f"rank{rank}_snapshot_ready.json",
        "end": f"rank{rank}_snapshot_request_end.json",
        "steps": f"rank{rank}_steps.csv",
        "events": f"rank{rank}_events.jsonl",
        "history": f"rank{rank}_history.jsonl",
        "history_meta": f"rank{rank}_history_meta.json",
        "ready_ack": f"rank{rank}.ready.ack",
        "end_ack": f"rank{rank}.request_end.ack",
    }
    data = {}
    errors = []
    for key in ("proc", "pre", "ready", "end", "history_meta", "ready_ack", "end_ack"):
        path = run_dir / files[key]
        if path.exists():
            try:
                data[key] = common.read_json(path)
            except Exception as exc:
                errors.append(f"{files[key]} unreadable: {exc}")
                data[key] = None
        else:
            data[key] = None
    data["steps"] = []
    if (run_dir / files["steps"]).exists():
        try:
            for row in common.read_csv_dicts(run_dir / files["steps"]):
                row["step_idx"] = _i(row.get("step_idx"), 0)
                row["window_idx"] = _i(row.get("window_idx"), 0)
                row["phase"] = row.get("phase") or ""
                row["is_prefill"] = _b(row.get("is_prefill"))
                row["is_decode"] = _b(row.get("is_decode"))
                row["graph_hit"] = _b(row.get("graph_hit"))
                row["eager"] = _b(row.get("eager"))
                for k in (
                    "num_tokens",
                    "extend_tokens",
                    "decode_tokens",
                    "batch_size",
                    "padding",
                    "wall_start_us",
                    "wall_end_us",
                    "mono_start_ns",
                    "mono_end_ns",
                    "kv_used_tokens",
                    "kv_cached_tokens",
                    "kv_free_tokens",
                    "allocated",
                    "reserved",
                    "active",
                    "peak_allocated",
                    "peak_reserved",
                    "peak_active",
                    "num_alloc_retries",
                    "num_ooms",
                    "history_events",
                    "history_transient_peak_bytes",
                ):
                    row[k] = _i(row.get(k))
                for k in ("host_ms", "stream_ms", "kv_used_pages"):
                    row[k] = _f(row.get(k))
                data["steps"].append(row)
        except Exception as exc:
            errors.append(f"{files['steps']} unreadable: {exc}")
    data["events"] = []
    if (run_dir / files["events"]).exists():
        try:
            data["events"] = common.read_jsonl(run_dir / files["events"])
        except Exception as exc:
            errors.append(f"{files['events']} unreadable: {exc}")
    data["history_events"] = []
    if (run_dir / files["history"]).exists():
        try:
            data["history_events"] = common.read_jsonl(run_dir / files["history"])
        except Exception as exc:
            errors.append(f"{files['history']} unreadable: {exc}")
    data["files"] = files
    data["errors"] = errors
    data["present"] = {
        k: (run_dir / v).exists() for k, v in files.items()
    }
    return data


def _recompute_rank_history(rank_data: dict) -> dict:
    ready = rank_data.get("ready") or {}
    end = rank_data.get("end") or {}
    meta = rank_data.get("history_meta") or {}
    events = rank_data.get("history_events") or []
    steps = [s for s in rank_data.get("steps", []) if s.get("window_idx") == 1]
    if not steps:
        steps = rank_data.get("steps", [])
    samples = ((end.get("activation_evidence") or {}).get("samples")) or []
    out = {
        "present": bool(events),
        "event_count": len(events),
        "truncated": bool(meta.get("truncated")),
        "max_entries": meta.get("max_entries"),
        "replay": None,
        "verification": None,
        "step_peaks": {},
        "samples": samples,
        "anomalies": [],
        "counts": {},
        "consistency": None,
    }
    start_segments = ready.get("segments")
    end_segments = end.get("segments")
    if start_segments is None or end_segments is None or not events:
        return out
    try:
        replay = analysis.replay_history(start_segments, events)
        verification = analysis.verify_history(replay, end_segments)
        step_peaks = analysis.compute_step_history_peaks(replay, steps)
        enriched = analysis.analyze_samples(samples, replay)
        if meta.get("max_entries"):
            out["max_entries"] = meta.get("max_entries")
        if out["max_entries"] and len(events) >= int(out["max_entries"]):
            out["truncated"] = True
        saved_ver = (meta.get("verification") or {}).get("matched")
        out.update(
            {
                "replay": replay,
                "verification": verification,
                "step_peaks": step_peaks,
                "samples": enriched,
                "anomalies": replay.get("anomalies", []),
                "counts": replay.get("counts", {}),
                "consistency": {
                    "saved_verification_matched": saved_ver,
                    "recomputed_verification_matched": verification.get("matched"),
                    "consistent": saved_ver is None or saved_ver == verification.get("matched"),
                },
            }
        )
    except Exception as exc:
        out["recompute_error"] = f"{type(exc).__name__}: {exc}"
    return out


def _pool_segments_summary(snapshot: dict, pool_handle) -> dict:
    summary = analysis.summarize_segments(snapshot.get("segments"))
    handle = analysis.pool_to_str(pool_handle) if pool_handle is not None else None
    if handle and handle in summary["pools"]:
        return {"pool_id": handle, "matched": True, **summary["pools"][handle]}
    return {"pool_id": handle, "matched": False}


def generate_report(input_dir, out_dir=None) -> dict:
    run_dir = Path(input_dir).resolve()
    out_dir = Path(out_dir or input_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = run_dir / "manifest.json"
    errors = []
    try:
        manifest = common.read_json(manifest_path)
        if not isinstance(manifest, dict):
            raise ValueError("manifest.json is not a JSON object")
    except Exception as exc:
        manifest = None
        errors.append(f"manifest.json unreadable: {type(exc).__name__}: {exc}")
    if manifest is None:
        return _write_minimal_fail(run_dir, out_dir, errors)
    run_id = manifest.get("run_id") or run_dir.name
    params = manifest.get("params") or {}
    runtime = manifest.get("runtime") or {}
    timeline = manifest.get("timeline") or {}
    req_block = manifest.get("request") or {}
    req_result = req_block.get("result") or {}
    req_input = req_block.get("input") or {}
    tp = _i(params.get("tp"), _i(manifest.get("tp"), 1)) or 1
    if not tp and manifest.get("ranks"):
        tp = len(manifest["ranks"])
    expected_ranks = list(range(int(tp)))
    nvml_rows, nvml_error = _read_nvml(run_dir)
    proc_rows, proc_error = _read_processes(run_dir)
    coalesced = manifest.get("coalesced") or {}

    rank_data = {}
    for r in expected_ranks:
        rank_data[r] = _load_rank(run_dir, r)

    # Resolve per-GPU identity/T from snapshots, proc files, nvml meta.
    nvml_meta = common.read_json(run_dir / "nvml_meta.json", default={}) or {}
    nvml_gpus_by_uuid = {}
    for g in nvml_meta.get("gpus", []) or []:
        if g.get("uuid"):
            nvml_gpus_by_uuid[g["uuid"]] = g
    nvml_gpus_by_index = {}
    for g in nvml_meta.get("gpus", []) or []:
        if g.get("index") is not None:
            nvml_gpus_by_index[int(g["index"])] = g

    breakdown_rows = []
    coverage_rows = []
    rank_summaries = {}
    rank_errors = {}

    def add_cov(item, status, evidence, detail):
        coverage_rows.append(
            {
                "run_id": run_id,
                "item": item,
                "status": status,
                "evidence_files": evidence,
                "detail": detail,
            }
        )

    if manifest_path.exists() and manifest is not None:
        add_cov(
            "manifest",
            "PASS",
            _ev_list(run_dir, ["manifest.json"]),
            f"mode={manifest.get('mode')} status={manifest.get('status')}",
        )
    # NVML
    nvml_stats = []
    if not nvml_rows:
        add_cov("nvml_sampling", "FAIL", _ev_list(run_dir, ["nvml.csv"]), nvml_error or "no NVML rows")
    else:
        uuids = sorted({r["uuid"] for r in nvml_rows})
        for u in uuids:
            rows_u = [r for r in nvml_rows if r["uuid"] == u]
            intervals = [r["interval_ns"] for r in rows_u if r["interval_ns"] is not None]
            sorted_iv = sorted(intervals)
            p99 = sorted_iv[int(0.99 * (len(sorted_iv) - 1))] if sorted_iv else None
            gaps100 = sum(1 for x in intervals if x > 100_000_000)
            nvml_stats.append(
                {
                    "uuid": u,
                    "rows": len(rows_u),
                    "interval": analysis.interval_stats(intervals),
                    "interval_p99_ns": p99,
                    "interval_max_ns": max(intervals) if intervals else None,
                    "gaps_gt_100ms": gaps100,
                    "total_unique": sorted({r["total_bytes"] for r in rows_u if r["total_bytes"]}),
                    "first_mono_ns": rows_u[0]["mono_ns"],
                    "last_mono_ns": rows_u[-1]["mono_ns"],
                }
            )
        add_cov(
            "nvml_sampling",
            "PASS",
            _ev_list(run_dir, ["nvml.csv", "nvml_meta.json", "nvml_stop.json"]),
            f"{len(nvml_rows)} rows across {len(uuids)} GPUs; driver_reserved supported={nvml_meta.get('driver_reserved_supported')}; pynvml total/free/used; requested 10ms",
        )
        interval_ok = all(
            s["interval"]["median"] is not None
            and 5_000_000 <= s["interval"]["median"] <= 20_000_000
            for s in nvml_stats
        )
        interval_detail = "; ".join(
            f"{s['uuid']}: median={s['interval']['median']}ns min={s['interval']['min']}ns p99={s['interval_p99_ns']}ns max={s['interval_max_ns']}ns gaps>100ms={s['gaps_gt_100ms']}"
            for s in nvml_stats
        )
        if not interval_ok:
            add_cov(
                "nvml_interval",
                "PARTIAL",
                _ev_list(run_dir, ["nvml.csv", "nvml_stop.json", "nvml_meta.json"]),
                interval_detail + f"; requested={nvml_meta.get('interval_ms')}ms; median outside 5-20ms window (actual intervals recorded; see report section 1)",
            )
        else:
            add_cov(
                "nvml_interval",
                "PASS",
                _ev_list(run_dir, ["nvml.csv", "nvml_stop.json", "nvml_meta.json"]),
                interval_detail + f"; requested={nvml_meta.get('interval_ms')}ms; actual intervals recorded incl. any driver/CPU stall gaps",
            )

    service_pids = set()
    for r in expected_ranks:
        entry = rank_data[r].get("proc") or {}
        if entry.get("pid") is not None:
            service_pids.add(int(entry["pid"]))
        ready_ack = rank_data[r].get("ready_ack") or {}
        if ready_ack.get("pid") is not None:
            service_pids.add(int(ready_ack["pid"]))
    interference = {}
    if proc_rows:
        server_start = timeline.get("server_start_ns")
        server_exit = timeline.get("server_exit_ns")
        for row in proc_rows:
            if row.get("pid") is None or row["pid"] in service_pids:
                continue
            used = row.get("used_bytes") or 0
            if used <= 0:
                continue
            if server_start is not None and server_exit is not None:
                if not (server_start <= (row.get("mono_ns") or 0) <= server_exit):
                    continue
            key = (row["pid"], row.get("uuid"))
            item = interference.setdefault(
                key,
                {
                    "pid": row["pid"],
                    "uuid": row.get("uuid"),
                    "process_name": row.get("process_name"),
                    "max_used_bytes": 0,
                    "samples": 0,
                },
            )
            item["max_used_bytes"] = max(item["max_used_bytes"], used)
            item["samples"] += 1
        if proc_error:
            add_cov("nvml_processes", "PARTIAL", _ev_list(run_dir, ["nvml_processes.csv"]), proc_error)
        elif interference:
            add_cov(
                "nvml_processes",
                "PARTIAL",
                _ev_list(run_dir, ["nvml_processes.csv", "nvml.csv"]),
                f"other process interference: {list(interference.values())[:5]}",
            )
        else:
            add_cov(
                "nvml_processes",
                "PASS",
                _ev_list(run_dir, ["nvml_processes.csv"]),
                f"{len(proc_rows)} process samples; no non-service GPU process during run; service pids={sorted(service_pids)}",
            )
    else:
        add_cov(
            "nvml_processes",
            "PARTIAL",
            _ev_list(run_dir, ["nvml_processes.csv"]),
            proc_error or "no process samples",
        )

    # Request / server lifecycle
    input_count = _i(req_input.get("count"), _i(req_result.get("input_ids_count")))
    max_new_tokens = _i(params.get("max_new_tokens"), 128) or 128
    http_status = _i(req_result.get("http_status"))
    prompt_tokens = _i(req_result.get("prompt_tokens"), _i((req_result.get("meta_info") or {}).get("prompt_tokens")))
    completion_tokens = _i(
        req_result.get("completion_tokens"),
        _i((req_result.get("meta_info") or {}).get("completion_tokens")),
    )
    request_error = req_result.get("error")
    request_ok = (
        http_status == 200
        and request_error in (None, "")
        and (input_count is None or prompt_tokens == input_count)
        and completion_tokens == max_new_tokens
    )
    if manifest.get("mode") == "wrap" and not req_result:
        add_cov(
            "request_success",
            "NA",
            _ev_list(run_dir, ["manifest.json", "server.log"]),
            "wrap mode: caller owns workload; no request result recorded by sgmem",
        )
    elif request_ok:
        add_cov(
            "request_success",
            "PASS",
            _ev_list(run_dir, ["manifest.json", "request_response.json", "server.log"]),
            f"HTTP 200 prompt_tokens={prompt_tokens} completion_tokens={completion_tokens}",
        )
    else:
        add_cov(
            "request_success",
            "FAIL",
            _ev_list(run_dir, ["manifest.json", "request_response.json", "server.log"]),
            f"http_status={http_status} prompt_tokens={prompt_tokens} completion_tokens={completion_tokens} error={request_error}",
        )
    status = manifest.get("status")
    shutdown = manifest.get("shutdown") or {}
    if status == "failed":
        add_cov(
            "server_lifecycle",
            "FAIL",
            _ev_list(run_dir, ["manifest.json", "server.log"]),
            f"status=failed errors={manifest.get('errors')}",
        )
    elif shutdown.get("forced") or status == "completed_with_forced_shutdown":
        add_cov(
            "server_lifecycle",
            "PARTIAL",
            _ev_list(run_dir, ["manifest.json", "server.log"]),
            f"forced shutdown: {shutdown}",
        )
    elif status in ("completed", "completed_with_forced_shutdown"):
        add_cov(
            "server_lifecycle",
            "PASS",
            _ev_list(run_dir, ["manifest.json", "server.log"]),
            f"status={status} exit_code={timeline.get('exit_code')} shutdown={shutdown}",
        )
    elif status == "interrupted" and manifest.get("mode") == "wrap":
        add_cov(
            "server_lifecycle",
            "PASS",
            _ev_list(run_dir, ["manifest.json", "server.log"]),
            "wrap mode interrupted by caller signal",
        )
    else:
        add_cov(
            "server_lifecycle",
            "PARTIAL",
            _ev_list(run_dir, ["manifest.json", "server.log"]),
            f"status={status}",
        )
    kvc = (runtime.get("kvcached") or {})
    model_cfg = (((manifest.get("server_info") or {}).get("model_config_summary")) or {})
    env_ok = (
        not kvc.get("injected", False)
        and runtime.get("sglang_version") is not None
        and (not model_cfg or bool(model_cfg.get("architectures")))
    )
    add_cov(
        "environment",
        "PASS" if env_ok else "PARTIAL",
        _ev_list(run_dir, ["manifest.json"]),
        f"sglang={runtime.get('sglang_version')} commit={(runtime.get('git') or {}).get('commit')} kvcached_injected={kvc.get('injected')} torch={runtime.get('torch_version')} cuda={runtime.get('torch_cuda_version')} model_note={((manifest.get('model') or {}).get('note'))}",
    )

    # Service process NVML peaks (mapped by pid from rank files)
    pid_to_rank = {}
    for r in expected_ranks:
        entry = rank_data[r].get("proc") or {}
        if entry.get("pid") is not None:
            pid_to_rank[int(entry["pid"])] = r
        ack = rank_data[r].get("ready_ack") or {}
        if ack.get("pid") is not None:
            pid_to_rank[int(ack["pid"])] = r
    service_proc_peaks_map = {}
    for row in proc_rows:
        pid = row.get("pid")
        if pid is None or pid not in service_pids:
            continue
        key = (pid, row.get("uuid"))
        item = service_proc_peaks_map.setdefault(
            key,
            {
                "pid": pid,
                "rank": pid_to_rank.get(pid),
                "uuid": row.get("uuid"),
                "process_name": row.get("process_name"),
                "max_used_bytes": 0,
                "samples": 0,
            },
        )
        item["max_used_bytes"] = max(item["max_used_bytes"], int(row.get("used_bytes") or 0))
        item["samples"] += 1
    service_proc_peaks = list(service_proc_peaks_map.values())

    # Per-rank processing
    global_crosstab = {"ready": defaultdict(int), "request_end": defaultdict(int)}
    global_crosstab_rank = {"ready": defaultdict(int), "request_end": defaultdict(int)}
    global_unknown = {"ready": 0, "request_end": 0}
    gpu_rows_for_recon = []
    activation_global = []
    graph_global = []
    kv_global = []
    workspace_global = []
    comm_global = []
    allocator_global = []
    phase_peaks_global = []
    rank_presence_ok = True

    for r in expected_ranks:
        rd = rank_data[r]
        files = rd["files"]
        proc = rd.get("proc") or {}
        ready = rd.get("ready")
        end = rd.get("end")
        pre = rd.get("pre")
        ready_ack = rd.get("ready_ack") or {}
        end_ack = rd.get("end_ack") or {}
        rank_errors[r] = list(rd.get("errors") or [])
        missing_core = []
        for key in ("steps", "ready", "end"):
            if not rd["present"].get(key):
                missing_core.append(files[key])
        if not ready and not end and not rd["present"].get("steps"):
            rank_presence_ok = False
            add_cov(
                f"rank_{r}_data",
                "FAIL",
                _ev_list(run_dir, list(files.values())),
                f"rank {r} data missing/unreadable; errors={rank_errors[r]}",
            )
            continue
        present_optional_missing = [
            files[k] for k in ("proc", "pre", "events", "history", "history_meta") if not rd["present"].get(k)
        ]
        status_r = "PASS" if not missing_core and not present_optional_missing and not rank_errors[r] else "PARTIAL"
        if missing_core or rank_errors[r]:
            status_r = "PARTIAL" if not (missing_core and not ready and not end) else "FAIL"
        add_cov(
            f"rank_{r}_data",
            status_r,
            _ev_list(run_dir, list(files.values())),
            f"present={ {k: bool(rd['present'].get(k)) for k in rd['present']} }; errors={rank_errors[r]}",
        )
        # Identity
        uuid = (
            (ready or {}).get("uuid")
            or (end or {}).get("uuid")
            or proc.get("uuid")
            or ready_ack.get("uuid")
        )
        gpu_index = _i(
            (ready or {}).get("gpu_index"),
            _i((end or {}).get("gpu_index"), _i(proc.get("physical_gpu_index"), ready_ack.get("gpu_index"))),
        )
        pid = _i((ready or {}).get("pid"), _i(proc.get("pid"), ready_ack.get("pid")))
        if uuid and not judge_uuid(nvml_meta, uuid):
            if nvml_gpus_by_uuid and uuid not in nvml_gpus_by_uuid:
                rank_errors[r].append(f"rank UUID {uuid} not in nvml_meta")
        steps = rd.get("steps", [])
        events = rd.get("events", [])
        warmup_steps = [s for s in steps if s.get("phase") == "startup_warmup"]
        business_steps = [s for s in steps if s.get("phase") == "business"]
        business_prefill = [s for s in business_steps if s.get("is_prefill")]
        business_decode = [s for s in business_steps if s.get("is_decode")]
        eager_prefill_steps = [s for s in business_prefill if not s.get("graph_hit")]
        decode_graph_steps = [s for s in business_decode if s.get("graph_hit")]
        kv_summary_ready = (ready or {}).get("kv") or {}
        kv_summary_end = (end or {}).get("kv") or {}
        graph_end = (end or {}).get("graph") or {}
        replay_counts = graph_end.get("replay_counts") or {}
        business_replays = _i(replay_counts.get("business"), 0) or 0
        warmup_replays = _i(replay_counts.get("startup_warmup"), 0) or 0
        # history recompute
        hist = _recompute_rank_history(rd)
        history_present = hist.get("present")
        history_ok = (
            history_present
            and not hist.get("truncated")
            and bool((hist.get("verification") or {}).get("matched"))
        )
        # per-rank checks
        if not warmup_steps or not business_steps:
            add_cov(
                f"rank_{r}_steps_phase",
                "PARTIAL",
                _ev_list(run_dir, [files["steps"], files["events"]]),
                f"warmup_steps={len(warmup_steps)} business_steps={len(business_steps)}",
            )
        else:
            add_cov(
                f"rank_{r}_steps_phase",
                "PASS",
                _ev_list(run_dir, [files["steps"], files["events"]]),
                f"warmup_steps={len(warmup_steps)} business_steps={len(business_steps)} (prefill={len(business_prefill)} decode={len(business_decode)})",
            )
        # timing
        biz_stream_missing = [s for s in business_steps if s.get("stream_ms") is None]
        if business_steps and not biz_stream_missing:
            add_cov(
                f"rank_{r}_step_timing",
                "PASS",
                _ev_list(run_dir, [files["steps"]]),
                f"host_ms and CUDA-event stream_ms present for {len(business_steps)} business steps (no per-step sync)",
            )
        else:
            add_cov(
                f"rank_{r}_step_timing",
                "PARTIAL",
                _ev_list(run_dir, [files["steps"]]),
                f"missing stream_ms for {len(biz_stream_missing)} business steps",
            )
        # Eager prefill / decode replay
        if eager_prefill_steps:
            add_cov(
                f"rank_{r}_eager_prefill",
                "PASS",
                _ev_list(run_dir, [files["steps"], files["events"]]),
                f"business eager extend steps={len(eager_prefill_steps)}, extend_tokens={[s.get('extend_tokens') for s in eager_prefill_steps]}, host_ms={[round(s.get('host_ms') or 0, 2) for s in eager_prefill_steps]}, stream_ms={[round(s.get('stream_ms') or 0, 2) for s in eager_prefill_steps]}",
            )
        else:
            add_cov(
                f"rank_{r}_eager_prefill",
                "PARTIAL",
                _ev_list(run_dir, [files["steps"], files["events"]]),
                "no business eager prefill step observed",
            )
        replay_diff = business_replays - len(decode_graph_steps)
        if decode_graph_steps and business_replays > 0 and replay_diff == 0:
            add_cov(
                f"rank_{r}_decode_graph_replay",
                "PASS",
                _ev_list(run_dir, [files["steps"], files["events"], files["end"]]),
                f"decode graph_hit steps={len(decode_graph_steps)}, hook replay count={business_replays}, padding={sorted({s.get('padding') for s in decode_graph_steps})}",
            )
        else:
            add_cov(
                f"rank_{r}_decode_graph_replay",
                "PARTIAL",
                _ev_list(run_dir, [files["steps"], files["events"], files["end"]]),
                f"decode graph_hit steps={len(decode_graph_steps)}, hook replay count={business_replays}, diff={replay_diff}",
            )
        # History coverage
        hist_cons = hist.get("consistency") or {}
        consistency_detail = (
            f" saved_meta_verified={hist_cons.get('saved_verification_matched')} recomputed_verified={hist_cons.get('recomputed_verification_matched')} consistent={hist_cons.get('consistent')}"
        )
        if history_ok:
            add_cov(
                f"rank_{r}_history",
                "PASS",
                _ev_list(run_dir, [files["history"], files["history_meta"], files["ready"], files["end"]]),
                f"events={hist.get('event_count')} counts={hist.get('counts')} truncated={hist.get('truncated')} replay_matches_snapshot=True;{consistency_detail}",
            )
        else:
            status_h = "FAIL" if (rd["present"].get("history") and not hist.get("event_count") and not rd["present"].get("history_meta")) else "PARTIAL"
            if not history_present and not rd["present"].get("history"):
                status_h = "PARTIAL"
            add_cov(
                f"rank_{r}_history",
                status_h,
                _ev_list(run_dir, [files["history"], files["history_meta"], files["ready"], files["end"]]),
                f"present={history_present} events={hist.get('event_count')} truncated={hist.get('truncated')} verification={((hist.get('verification') or {}).get('matched'))} anomalies={len(hist.get('anomalies') or [])};{consistency_detail}",
            )
        # Snapshot conservation
        cons_ok_all = True
        cons_details = []
        for snap_name, snap in (("ready", ready), ("request_end", end), ("pre_capture", pre)):
            if not snap:
                if snap_name != "pre_capture":
                    cons_ok_all = False
                    cons_details.append(f"{snap_name}=missing")
                continue
            summ = analysis.summarize_segments(snap.get("segments"))
            stats = snap.get("stats") or {}
            block_sum = summ["block_bytes"]
            reserved_stats = _i(stats.get("reserved_bytes"))
            active_alloc = summ["active_allocated_bytes"]
            stats_alloc = _i(stats.get("allocated_bytes"))
            stats_active = _i(stats.get("active_bytes"))
            ok = (
                summ["conservation_ok"]
                and summ["segment_block_delta_bytes"] == 0
                and (reserved_stats is None or reserved_stats == block_sum)
                and (stats_alloc is None or stats_alloc == active_alloc)
                and (stats_active is None or stats_active == summ["active_bytes"])
            )
            cons_ok_all = cons_ok_all and ok
            cons_details.append(
                f"{snap_name}: active_alloc={active_alloc} awaiting={summ['active_awaiting_free_bytes']} (pending_free={summ['active_pending_free_bytes']}) inactive={summ['inactive_bytes']} block_sum={block_sum} reserved_stats={reserved_stats} stats_active={stats_active} delta={summ['segment_block_delta_bytes']} align={summ['internal_alignment_overhead_bytes']} ok={ok}"
            )
        add_cov(
            f"rank_{r}_snapshot_conservation",
            "PASS" if cons_ok_all else "PARTIAL",
            _ev_list(run_dir, [files["pre"], files["ready"], files["end"]]),
            " | ".join(cons_details),
        )
        # Attribution snapshots
        for snap_kind, snap in (("ready", ready), ("request_end", end)):
            if not snap:
                breakdown_rows.append(
                    {
                        "run_id": run_id,
                        "snapshot": snap_kind,
                        "rank": r,
                        "pid": pid,
                        "uuid": uuid,
                        "gpu_index": gpu_index,
                        "time_ns": None,
                        "pool": "missing",
                        "pool_id": "",
                        "purpose": "missing_snapshot",
                        "detail": f"{files['ready' if snap_kind == 'ready' else 'end']} missing",
                        "address_start": "",
                        "address_end": "",
                        "bytes": 0,
                        "requested_bytes": "",
                        "state": "missing",
                        "alloc_gen": "",
                        "live": False,
                        "shared": False,
                        "graph_referenced": False,
                        "evidence": "missing",
                        "confidence": "none",
                        "row_role": "missing",
                    }
                )
                continue
            graph_info = snap.get("graph") or {}
            decode_info = graph_info.get("decode") or {}
            pool_handle = decode_info.get("pool_handle")
            snap_res = analysis.match_snapshot_storages(
                snap,
                graph_pool_id=pool_handle,
                snapshot_kind=snap_kind,
                run_id=run_id,
                rank=r,
                pid=_i(snap.get("pid"), pid),
                uuid=snap.get("uuid") or uuid,
                gpu_index=_i(snap.get("gpu_index"), gpu_index),
                time_ns=snap.get("mono_ns"),
            )
            breakdown_rows.extend(snap_res["rows"])
            for key, val in snap_res["crosstab"].items():
                purpose, pool = key.split("||", 1)
                global_crosstab[snap_kind][(purpose, pool)] += val
                global_crosstab_rank[snap_kind][(purpose, pool, r)] += val
            global_unknown[snap_kind] += snap_res["unknown_active_bytes"]
        # weights evidence
        ready_weights = ((ready or {}).get("storages") or {}).get("weights") or []
        w_dedup = analysis.dedupe_storage_records(ready_weights)
        w_bytes = sum(int(x.get("storage_nbytes") or 0) for x in w_dedup)
        w_names = sum(len(x.get("names") or []) for x in w_dedup)
        tied = sum(1 for x in w_dedup if x.get("is_tied_or_view"))
        w_ok = bool(w_dedup) and w_bytes > 0
        add_cov(
            f"rank_{r}_weights_buffers",
            "PASS" if w_ok else "PARTIAL",
            _ev_list(run_dir, [files["ready"], files["end"]]),
            f"unique storages={len(w_dedup)} total_storage_bytes={w_bytes} tensor_names={w_names} tied_or_view_storages={tied}",
        )
        # KV evidence
        kv_ok = bool(kv_summary_ready.get("capacity_tokens")) and bool(kv_summary_ready.get("kv_storage_bytes"))
        max_kv_tokens = max([s.get("kv_used_tokens") or 0 for s in business_steps] + [0])
        max_kv_pages = max([s.get("kv_used_pages") or 0 for s in business_steps] + [0])
        win_stats = (end or {}).get("window_stats") or {}
        if win_stats:
            max_kv_tokens = max(max_kv_tokens, _i(win_stats.get("max_kv_used_tokens"), 0) or 0)
            max_kv_pages = max(max_kv_pages, _f(win_stats.get("max_kv_used_pages"), 0) or 0)
        kv_row = {
            "rank": r,
            "capacity_tokens": kv_summary_ready.get("capacity_tokens"),
            "total_pages": kv_summary_ready.get("total_pages"),
            "page_size": kv_summary_ready.get("page_size"),
            "max_total_tokens_runner": kv_summary_ready.get("max_total_num_tokens_runner"),
            "max_total_tokens_config": kv_summary_ready.get("max_total_tokens_config"),
            "kv_storage_bytes": kv_summary_ready.get("kv_storage_bytes"),
            "k_storage_bytes": kv_summary_ready.get("k_storage_bytes"),
            "v_storage_bytes": kv_summary_ready.get("v_storage_bytes"),
            "max_used_tokens": max_kv_tokens,
            "max_used_pages": max_kv_pages,
            "end_used_tokens": kv_summary_end.get("used_tokens"),
            "end_used_pages": kv_summary_end.get("used_pages"),
            "end_cached_tokens": kv_summary_end.get("cached_tokens"),
            "end_evictable_tokens": kv_summary_end.get("evictable_tokens"),
            "end_protected_tokens": kv_summary_end.get("protected_tokens"),
            "end_free_tokens": kv_summary_end.get("available_tokens"),
            "radix_cache_enabled": kv_summary_end.get("radix_cache_enabled"),
        }
        kv_global.append(kv_row)
        kv_reason = "ok"
        if not kv_ok:
            kv_reason = "missing capacity/KV storage bytes"
        elif max_kv_tokens <= 0:
            kv_reason = "no KV usage during business steps"
        add_cov(
            f"rank_{r}_kv",
            "PASS" if kv_ok and max_kv_tokens > 0 else "PARTIAL",
            _ev_list(run_dir, [files["ready"], files["end"], files["steps"]]),
            f"capacity_tokens={kv_row['capacity_tokens']} pages={kv_row['total_pages']} page_size={kv_row['page_size']} k_bytes={kv_row['k_storage_bytes']} v_bytes={kv_row['v_storage_bytes']} max_used_tokens={max_kv_tokens} max_used_pages={max_kv_pages} end_used_tokens={kv_row['end_used_tokens']} end_cached={kv_row['end_cached_tokens']} end_free={kv_row['end_free_tokens']} reason={kv_reason}",
        )
        # Activation evidence
        samples = hist.get("samples") or []
        qkv_samples = [s for s in samples if "qkv_proj" in str(s.get("module_name", ""))]
        mlp_samples = [s for s in samples if "gate_up_proj" in str(s.get("module_name", ""))]
        matched_samples = [s for s in samples if s.get("history_matched")]
        freed_samples = [s for s in samples if s.get("freed_within_request")]
        first_prefill = (end or {}).get("activation_evidence", {}).get("first_eager_prefill") or {}
        first_step_idx = first_prefill.get("step_idx")
        first_step_peak = hist.get("step_peaks", {}).get(str(first_step_idx)) if first_step_idx is not None else None
        whole_window_peak = ((end or {}).get("history_summary") or {}).get("replay", {}).get("transient_peak_bytes")
        torch_peak_delta = ((end or {}).get("peaks_since_reset") or {}).get("peak_allocated_delta_bytes")
        activation_ok = (
            bool(qkv_samples)
            and bool(mlp_samples)
            and bool(matched_samples)
            and not hist.get("truncated")
            and first_step_peak is not None
            and bool(first_step_peak.get("mapped"))
        )
        if not samples:
            act_status = "PARTIAL"
            act_detail = "no activation samples captured"
        elif hist.get("truncated"):
            act_status = "PARTIAL"
            act_detail = "history truncated; activation step peak NA, fallback to whole-request window peak + observed tensor sizes"
        elif activation_ok:
            act_status = "PASS"
            act_detail = (
                f"samples={len(samples)} qkv={len(qkv_samples)} mlp={len(mlp_samples)} history_matched={len(matched_samples)} freed_within_request={len(freed_samples)} "
                f"first_prefill_step={first_step_idx} first_step_transient_peak={first_step_peak.get('transient_peak_bytes') if first_step_peak else None} "
                f"whole_window_transient_peak={whole_window_peak} torch_peak_allocated_delta={torch_peak_delta}"
            )
        else:
            act_status = "PARTIAL"
            act_detail = (
                f"samples={len(samples)} qkv={len(qkv_samples)} mlp={len(mlp_samples)} matched={len(matched_samples)} truncated={hist.get('truncated')} "
                f"first_step_peak={first_step_peak}; fallback whole_window_transient_peak={whole_window_peak} torch_peak_allocated_delta={torch_peak_delta}"
            )
        add_cov(
            f"rank_{r}_activation",
            act_status,
            _ev_list(run_dir, [files["end"], files["history"], files["history_meta"]]),
            act_detail,
        )
        activation_global.append(
            {
                "rank": r,
                "sample_count": len(samples),
                "qkv_count": len(qkv_samples),
                "mlp_count": len(mlp_samples),
                "matched_count": len(matched_samples),
                "freed_within_request_count": len(freed_samples),
                "qkv_bytes": sorted({_i(s.get("storage_nbytes")) for s in qkv_samples if _i(s.get("storage_nbytes"))})[:4],
                "mlp_bytes": sorted({_i(s.get("storage_nbytes")) for s in mlp_samples if _i(s.get("storage_nbytes"))})[:4],
                "first_prefill_step": first_step_idx,
                "first_prefill_peak": first_step_peak,
                "whole_window_transient_peak": whole_window_peak,
                "whole_window_transient_peak_bytes": whole_window_peak,
                "torch_peak_allocated_delta": torch_peak_delta,
                "truncated": hist.get("truncated"),
                "sample_examples": [
                    {
                        "module_name": s.get("module_name"),
                        "module_type": s.get("module_type"),
                        "layer_index": s.get("layer_index"),
                        "shape": s.get("shape"),
                        "dtype": s.get("dtype"),
                        "nbytes": s.get("nbytes"),
                        "storage_nbytes": s.get("storage_nbytes"),
                        "data_ptr": s.get("storage_data_ptr"),
                        "step_idx": s.get("step_idx"),
                        "history_matched": s.get("history_matched"),
                        "alloc_gen": s.get("alloc_gen"),
                        "history_alloc_seq": s.get("history_alloc_seq"),
                        "allocation_site": s.get("allocation_site"),
                        "freed_within_request": s.get("freed_within_request"),
                        "lifetime_us": s.get("lifetime_us"),
                        "free_requested_time_us": s.get("free_requested_time_us"),
                        "free_completed_time_us": s.get("free_completed_time_us"),
                    }
                    for s in samples[:6]
                ],
            }
        )
        # append activation observed rows to breakdown
        for s in samples:
            sptr = _i(s.get("storage_data_ptr"), _i(s.get("data_ptr")))
            snbytes = _i(s.get("storage_nbytes"), _i(s.get("nbytes"), 0))
            event_pool = analysis.pool_to_str(s.get("history_pool_id")) if s.get("history_pool_id") is not None else "(0,0)"
            alloc_us = _i(s.get("history_alloc_time_us"))
            breakdown_rows.append(
                {
                    "run_id": run_id,
                    "snapshot": "window_observed",
                    "rank": r,
                    "pid": pid,
                    "uuid": uuid,
                    "gpu_index": gpu_index,
                    "time_ns": (alloc_us * 1000) if alloc_us else (end or {}).get("mono_ns"),
                    "pool": "default" if event_pool == "(0,0)" else f"other:{event_pool}",
                    "pool_id": event_pool,
                    "purpose": "activation",
                    "detail": f"{s.get('module_name')} {s.get('module_type')} shape={s.get('shape')} dtype={s.get('dtype')} step={s.get('step_idx')}",
                    "address_start": sptr,
                    "address_end": sptr + snbytes,
                    "bytes": snbytes,
                    "requested_bytes": s.get("nbytes"),
                    "state": "observed_freed" if s.get("freed_within_request") else "observed_allocated",
                    "alloc_gen": s.get("alloc_gen") or "",
                    "live": False,
                    "shared": False,
                    "graph_referenced": False,
                    "evidence": f"module_forward_hook+memory_history; site={s.get('allocation_site')}; history_matched={s.get('history_matched')}; lifetime_us={s.get('lifetime_us')}",
                    "confidence": "high" if s.get("history_matched") else "medium",
                    "row_role": "activation_observed",
                }
            )
        # history observed top allocations (sampling/logits/activation/other)
        replay = hist.get("replay")
        if replay:
            allocs = [
                ev for ev in replay.get("events", []) if ev.get("action") == "alloc"
            ]
            allocs.sort(key=lambda e: int(e.get("size") or 0), reverse=True)
            for ev in allocs[:24]:
                cat = ev.get("category") or "torch_other"
                purpose = {
                    "activation": "activation",
                    "sampling": "sampling",
                    "logits": "logits",
                }.get(cat, "torch_other_observed")
                frames = ev.get("frames") or []
                site = ""
                if frames:
                    site = f"{frames[0].get('filename')}:{frames[0].get('line')} ({frames[0].get('name')})"
                breakdown_rows.append(
                    {
                        "run_id": run_id,
                        "snapshot": "window_observed",
                        "rank": r,
                        "pid": pid,
                        "uuid": uuid,
                        "gpu_index": gpu_index,
                        "time_ns": int(ev.get("time_us") or 0) * 1000,
                        "pool": "default" if analysis.normalize_pool_id(ev.get("pool_id")) == (0, 0) else "other:" + analysis.pool_to_str(ev.get("pool_id")),
                        "pool_id": analysis.pool_to_str(ev.get("pool_id")),
                        "purpose": purpose,
                        "detail": f"history alloc category={cat}",
                        "address_start": int(ev.get("addr") or 0),
                        "address_end": int(ev.get("addr") or 0) + int(ev.get("size") or 0),
                        "bytes": int(ev.get("size") or 0),
                        "requested_bytes": int(ev.get("size") or 0),
                        "state": "observed_alloc",
                        "alloc_gen": ev.get("alloc_gen") or "",
                        "live": False,
                        "shared": False,
                        "graph_referenced": False,
                        "evidence": f"memory_history alloc; site={site}",
                        "confidence": "high" if frames else "medium",
                        "row_role": "history_observed_alloc",
                    }
                )
        # Workspace evidence
        ws_snap = (ready or {}).get("workspace") or {}
        ws_records = (((ready or {}).get("storages") or {}).get("workspace")) or []
        ws_bytes = sum(int(x.get("storage_nbytes") or 0) for x in ws_records)
        backends = ws_snap.get("backends") or []
        ws_proven_na = (not ws_records) and bool(backends) and all(
            "no persistent workspace" in str(b.get("note", "")) for b in backends
        )
        ws_status = "PASS" if ws_records and ws_bytes > 0 else ("NA" if ws_proven_na else "PARTIAL")
        ws_global_entry = {
            "rank": r,
            "records": [
                {
                    "detail": x.get("detail"),
                    "storage_nbytes": x.get("storage_nbytes"),
                    "storage_ptr": x.get("storage_ptr"),
                    "shape": x.get("shape"),
                    "dtype": x.get("dtype"),
                    "source": x.get("source"),
                    "graph_referenced": x.get("graph_referenced"),
                    "graph_reference_basis": x.get("graph_reference_basis"),
                }
                for x in ws_records
            ],
            "backends": backends,
            "gemm_workspace": ws_snap.get("gemm_workspace"),
            "attention_backend_str_prefill": ws_snap.get("attention_backend_str_prefill"),
            "attention_backend_str_decode": ws_snap.get("attention_backend_str_decode"),
        }
        workspace_global.append(ws_global_entry)
        add_cov(
            f"rank_{r}_workspace",
            ws_status,
            _ev_list(run_dir, [files["ready"], files["end"]]),
            f"records={len(ws_records)} bytes={ws_bytes} backends={[b.get('class') for b in backends]} note={'proven NA' if ws_proven_na else 'workspace buffer(s) located'}",
        )
        # Graph evidence
        dec_info = (((ready or {}).get("graph") or {}).get("decode")) or {}
        pre_info = (((ready or {}).get("graph") or {}).get("prefill")) or {}
        pool_handle = dec_info.get("pool_handle") or ((((end or {}).get("graph") or {}).get("decode")) or {}).get("pool_handle")
        pool_summary_ready = _pool_segments_summary(ready or {}, pool_handle)
        pool_summary_end = _pool_segments_summary(end or {}, pool_handle)
        static_records = [
            x
            for x in ((((ready or {}).get("storages") or {}).get("static_io")) or [])
            if x.get("graph_referenced")
        ]
        static_dedup = analysis.dedupe_storage_records(static_records)
        static_bytes = sum(int(x.get("storage_nbytes") or 0) for x in static_dedup)
        logits_records = ((((ready or {}).get("storages") or {}).get("logits")) or [])
        logits_ptrs = {int(x.get("storage_ptr")) for x in logits_records}
        static_shared_with_logits = sum(
            1 for x in static_dedup if int(x.get("storage_ptr")) in logits_ptrs
        )
        capture_count = dec_info.get("capture_count")
        capture_list = dec_info.get("capture_list") or []
        graph_ok = bool(
            capture_count
            and capture_list
            and pool_handle is not None
            and pool_summary_ready.get("matched")
            and (pool_summary_ready.get("reserved_bytes") or 0) > 0
            and business_replays > 0
            and static_bytes > 0
        )
        if not capture_count or not pool_handle or not pool_summary_ready.get("matched"):
            graph_status = "PARTIAL"
            graph_detail = f"capture_count={capture_count} pool_handle={pool_handle} pool_matched={pool_summary_ready.get('matched')} replay={business_replays} static_bytes={static_bytes}"
        elif graph_ok:
            graph_status = "PASS"
            graph_detail = (
                f"capture_list={capture_list} capture_count={capture_count} pool_handle={pool_handle} "
                f"pool_reserved={pool_summary_ready.get('reserved_bytes')} active_alloc={pool_summary_ready.get('active_allocated_bytes')} "
                f"awaiting={pool_summary_ready.get('active_awaiting_free_bytes')} inactive={pool_summary_ready.get('inactive_bytes')} "
                f"replays_startup={warmup_replays} replays_business={business_replays} static_io_bytes={static_bytes} shared_with_logits={static_shared_with_logits} prefill_graph={pre_info}"
            )
        else:
            graph_status = "PARTIAL"
            graph_detail = f"capture_list={capture_list} pool_handle={pool_handle} pool_matched={pool_summary_ready.get('matched')} replays={business_replays} static_bytes={static_bytes}"
        add_cov(
            f"rank_{r}_graph",
            graph_status,
            _ev_list(run_dir, [files["ready"], files["end"], files["steps"]]),
            graph_detail,
        )
        graph_global.append(
            {
                "rank": r,
                "decode": dec_info,
                "prefill": pre_info,
                "pool_summary_ready": pool_summary_ready,
                "pool_summary_end": pool_summary_end,
                "replays_startup": warmup_replays,
                "replays_business": business_replays,
                "decode_graph_hit_steps": len(decode_graph_steps),
                "static_io_storage_count": len(static_dedup),
                "static_io_bytes": static_bytes,
                "static_io_shared_with_logits_storages": static_shared_with_logits,
                "capture_delta_informational": ((((ready or {}).get("graph") or {}).get("capture_delta_informational"))),
            }
        )
        # Comm / sampling / logits
        comm_records = (((ready or {}).get("storages") or {}).get("communication")) or []
        comm_snap = (ready or {}).get("communication") or {}
        sampling_records = (((ready or {}).get("storages") or {}).get("sampling")) or []
        logits_storages = logits_records
        sampling_notes = ((ready or {}).get("logits_sampling") or {}).get("notes") or []
        sampling_hist_count = 0
        logits_hist_count = 0
        if replay:
            for ev in replay.get("events", []):
                if ev.get("action") == "alloc":
                    if ev.get("category") == "sampling":
                        sampling_hist_count += 1
                    elif ev.get("category") == "logits":
                        logits_hist_count += 1
        ca_groups = [g.get("group") for g in (comm_snap.get("groups") or []) if g.get("ca_comm_present")]
        other_comms = sorted({c for g in (comm_snap.get("groups") or []) for c in (g.get("other_comms") or [])})
        custom_ar_note = (
            f"custom all-reduce visible records={len(comm_records)} bytes={[x.get('storage_nbytes') for x in comm_records]}"
            if comm_records
            else "custom all-reduce: NA (no ca_comm initialized; runtime groups inspected: ca_comm_present=False"
            + (f"; other_comms={other_comms}" if other_comms else "")
            + "; see server.log for Setup Custom allreduce failure if any)"
        )
        csl_logits_ok = bool(logits_storages or logits_hist_count)
        csl_sampling_ok = bool(sampling_records or sampling_hist_count or sampling_notes)
        # A documented NA for custom all-reduce is acceptable as single-listing evidence;
        # NCCL/context/native allocations remain in residual E.
        csl_ok = csl_logits_ok and csl_sampling_ok and bool(comm_records or comm_snap.get("groups"))
        csl_status = "PASS" if csl_ok else "PARTIAL"
        add_cov(
            f"rank_{r}_comm_sampling_logits",
            csl_status,
            _ev_list(run_dir, [files["ready"], files["end"], files["history"], "server.log"]),
            f"{custom_ar_note}; ca_groups={ca_groups}; logits_records={len(logits_storages)} sampling_records={len(sampling_records)} sampling_history_allocs={sampling_hist_count} logits_history_allocs={logits_hist_count} notes={sampling_notes}; NCCL/context/native external -> residual E",
        )
        comm_global.append(
            {
                "rank": r,
                "comm_records": comm_records,
                "comm_groups": comm_snap.get("groups"),
                "nccl_note": comm_snap.get("nccl_note"),
                "logits_records": logits_storages,
                "sampling_records": sampling_records,
                "sampling_notes": sampling_notes,
                "sampling_history_allocs": sampling_hist_count,
                "logits_history_allocs": logits_hist_count,
            }
        )
        # Allocator evidence
        alloc_ready = analysis.summarize_segments((ready or {}).get("segments"))
        alloc_end = analysis.summarize_segments((end or {}).get("segments"))
        ready_stats = (ready or {}).get("stats") or {}
        end_stats = (end or {}).get("stats") or {}
        allocator_global.append(
            {
                "rank": r,
                "ready": {
                    "active_allocated": alloc_ready["active_allocated_bytes"],
                    "active_awaiting_free": alloc_ready["active_awaiting_free_bytes"],
                    "inactive": alloc_ready["inactive_bytes"],
                    "internal_alignment_overhead": alloc_ready["internal_alignment_overhead_bytes"],
                    "block_bytes": alloc_ready["block_bytes"],
                    "stats_reserved": ready_stats.get("reserved_bytes"),
                    "stats_allocated": ready_stats.get("allocated_bytes"),
                    "stats_active": ready_stats.get("active_bytes"),
                    "num_alloc_retries": ready_stats.get("num_alloc_retries"),
                    "num_ooms": ready_stats.get("num_ooms"),
                },
                "request_end": {
                    "active_allocated": alloc_end["active_allocated_bytes"],
                    "active_awaiting_free": alloc_end["active_awaiting_free_bytes"],
                    "inactive": alloc_end["inactive_bytes"],
                    "internal_alignment_overhead": alloc_end["internal_alignment_overhead_bytes"],
                    "block_bytes": alloc_end["block_bytes"],
                    "stats_reserved": end_stats.get("reserved_bytes"),
                    "stats_allocated": end_stats.get("allocated_bytes"),
                    "stats_active": end_stats.get("active_bytes"),
                    "num_alloc_retries": end_stats.get("num_alloc_retries"),
                    "num_ooms": end_stats.get("num_ooms"),
                },
            }
        )
        alloc_ok = alloc_ready["conservation_ok"] and alloc_end["conservation_ok"]
        add_cov(
            f"rank_{r}_allocator",
            "PASS" if alloc_ok else "PARTIAL",
            _ev_list(run_dir, [files["ready"], files["end"]]),
            f"ready active_alloc={alloc_ready['active_allocated_bytes']} awaiting={alloc_ready['active_awaiting_free_bytes']} inactive={alloc_ready['inactive_bytes']} align={alloc_ready['internal_alignment_overhead_bytes']} retries={ready_stats.get('num_alloc_retries')} ooms={ready_stats.get('num_ooms')}; end active_alloc={alloc_end['active_allocated_bytes']} awaiting={alloc_end['active_awaiting_free_bytes']} inactive={alloc_end['inactive_bytes']} align={alloc_end['internal_alignment_overhead_bytes']}",
        )
        # Phase peaks summary
        startup_peak = (ready or {}).get("startup_peak_stats") or ready_stats
        post_reset = (end or {}).get("post_reset_stats") or {}
        peaks = (end or {}).get("peaks_since_reset") or {}
        phase_peaks_global.append(
            {
                "rank": r,
                "startup_peak_allocated_bytes": _i(startup_peak.get("peak_allocated_bytes"), _i(startup_peak.get("allocated_bytes"))),
                "startup_peak_reserved_bytes": _i(startup_peak.get("peak_reserved_bytes"), _i(startup_peak.get("reserved_bytes"))),
                "post_reset_allocated_bytes": _i(post_reset.get("allocated_bytes")),
                "post_reset_reserved_bytes": _i(post_reset.get("reserved_bytes")),
                "business_peak_allocated_bytes": _i(peaks.get("peak_allocated_bytes"), _i(end_stats.get("peak_allocated_bytes"))),
                "business_peak_reserved_bytes": _i(peaks.get("peak_reserved_bytes"), _i(end_stats.get("peak_reserved_bytes"))),
                "business_peak_allocated_delta_bytes": _i(peaks.get("peak_allocated_delta_bytes")),
                "business_peak_reserved_delta_bytes": _i(peaks.get("peak_reserved_delta_bytes")),
                "first_prefill_transient_peak_bytes": first_step_peak.get("transient_peak_bytes") if first_step_peak else None,
                "whole_window_transient_peak_bytes": whole_window_peak,
                "torch_peak_allocated_delta_bytes": torch_peak_delta,
            }
        )
        rank_summaries[r] = {
            "uuid": uuid,
            "gpu_index": gpu_index,
            "pid": pid,
            "warmup_steps": len(warmup_steps),
            "business_steps": len(business_steps),
            "business_prefill_steps": len(business_prefill),
            "business_decode_steps": len(business_decode),
            "eager_prefill_steps": len(eager_prefill_steps),
            "decode_graph_hit_steps": len(decode_graph_steps),
            "replays_startup": warmup_replays,
            "replays_business": business_replays,
            "history": hist,
            "ready_stats": ready_stats,
            "end_stats": end_stats,
            "kv_ready": kv_summary_ready,
            "kv_end": kv_summary_end,
        }

    # Reconciliation
    recon_rows = []
    recon_by_rank = {}
    tl = timeline
    baseline_start = _i(tl.get("baseline_start_ns"))
    baseline_end = _i(tl.get("baseline_end_ns"))
    server_start = _i(tl.get("server_start_ns"))
    server_exit = _i(tl.get("server_exit_ns"))
    post_exit_end = _i(tl.get("post_exit_end_ns"))
    req_submit = _i(tl.get("request_submit_ns"))
    idle_end = _i(tl.get("idle_end_ns"))
    for r in expected_ranks:
        rd = rank_data[r]
        ready = rd.get("ready")
        end = rd.get("end")
        ready_ack = rd.get("ready_ack") or {}
        end_ack = rd.get("end_ack") or {}
        uuid = (ready or {}).get("uuid") or (end or {}).get("uuid") or ready_ack.get("uuid") or (rd.get("proc") or {}).get("uuid")
        gpu_index = _i((ready or {}).get("gpu_index"), _i(ready_ack.get("gpu_index"), (rd.get("proc") or {}).get("physical_gpu_index")))
        if not uuid and gpu_index is not None and gpu_index in nvml_gpus_by_index:
            uuid = nvml_gpus_by_index[gpu_index]["uuid"]
        if not uuid:
            # missing rank identity; still record failure row
            recon_rows.append(
                {
                    "run_id": run_id,
                    "rank": r,
                    "gpu_index": gpu_index,
                    "uuid": "",
                    "checkpoint": "ready",
                    "notes": "missing rank/uuid",
                }
            )
            add_cov(
                f"reconciliation_rank_{r}",
                "FAIL",
                _ev_list(run_dir, [f"rank{r}.proc.json", f"rank{r}_snapshot_ready.json"]),
                "missing uuid/rank identity",
            )
            continue
        rows_u = [x for x in nvml_rows if x["uuid"] == uuid]
        if not rows_u:
            add_cov(
                f"reconciliation_rank_{r}",
                "FAIL",
                _ev_list(run_dir, ["nvml.csv"]),
                f"no NVML rows for uuid {uuid}",
            )
            recon_rows.append(
                {
                    "run_id": run_id,
                    "rank": r,
                    "gpu_index": gpu_index,
                    "uuid": uuid,
                    "checkpoint": "ready",
                    "notes": "no nvml rows for uuid",
                }
            )
            continue
        total_vals = [x["total_bytes"] for x in rows_u if x["total_bytes"]]
        T = int(statistics.median(total_vals)) if total_vals else None
        base_win_start = baseline_start if baseline_start is not None else rows_u[0]["mono_ns"]
        base_win_end = server_start if server_start is not None else (baseline_end if baseline_end is not None else rows_u[-1]["mono_ns"])
        base_stats = analysis.stable_window_stats(rows_u, uuid, base_win_start, base_win_end)
        if T is None and base_stats["total_bytes"]["median"] is not None:
            T = int(base_stats["total_bytes"]["median"])
        F_base = base_stats["free_bytes"]["median"]
        D = (T - F_base) if (T is not None and F_base is not None) else None
        ready_mono = _i((ready or {}).get("mono_ns"), _i(ready_ack.get("ready_snapshot_mono_ns"), _i(ready_ack.get("mono_ns"))))
        ready_win_start = (ready_mono + int(0.1e9)) if ready_mono is not None else None
        ready_win_end = req_submit if req_submit is not None else (_i(tl.get("ready_idle_end_ns")))
        end_mono = _i((end or {}).get("mono_ns"), _i(end_ack.get("snapshot_mono_ns"), _i(end_ack.get("mono_ns"))))
        end_win_start = (end_mono + int(0.1e9)) if end_mono is not None else None
        end_win_end = idle_end if idle_end is not None else (server_exit if server_exit is not None else (end_mono + int(2e9) if end_mono is not None else None))
        post_win_start = (server_exit + int(0.1e9)) if server_exit is not None else None
        post_win_end = post_exit_end
        checkpoint_specs = [
            (
                "ready",
                ready_mono,
                ready_win_start,
                ready_win_end,
                ready,
                (ready or {}).get("segments"),
                "ready idle window aligned with ready snapshot",
            ),
            (
                "request_end_idle",
                end_mono,
                end_win_start,
                end_win_end,
                end,
                (end or {}).get("segments"),
                "request-end idle window aligned with request-end snapshot",
            ),
            (
                "post_exit",
                server_exit,
                post_win_start,
                post_win_end,
                None,
                None,
                "post-exit window (service exited, Torch reserved=0)",
            ),
        ]
        rank_recons = {}
        for ckpt, snap_mono, w_start, w_end, snap, segments, note in checkpoint_specs:
            if w_start is None or w_end is None or w_end <= w_start:
                row = {
                    "run_id": run_id,
                    "rank": r,
                    "gpu_index": gpu_index,
                    "uuid": uuid,
                    "checkpoint": ckpt,
                    "snapshot_mono_ns": snap_mono,
                    "window_start_ns": w_start,
                    "window_end_ns": w_end,
                    "notes": "stable window missing",
                }
                recon_rows.append(row)
                rank_recons[ckpt] = row
                add_cov(
                    f"reconciliation_{ckpt}_rank_{r}",
                    "PARTIAL",
                    _ev_list(run_dir, ["nvml.csv", "manifest.json"]),
                    "stable window missing",
                )
                continue
            stats = analysis.stable_window_stats(rows_u, uuid, w_start, w_end)
            F = stats["free_bytes"]["median"]
            T_ckpt = int(stats["total_bytes"]["median"]) if stats["total_bytes"]["median"] is not None else T
            if T_ckpt is not None and stats["total_bytes"]["median"] is not None:
                T = T_ckpt
            if D is None or F is None or T is None:
                row = {
                    "run_id": run_id,
                    "rank": r,
                    "gpu_index": gpu_index,
                    "uuid": uuid,
                    "checkpoint": ckpt,
                    "snapshot_mono_ns": snap_mono,
                    "window_start_ns": w_start,
                    "window_end_ns": w_end,
                    "samples": stats["sample_count"],
                    "T_bytes": T,
                    "F_median_bytes": F,
                    "D_bytes": D,
                    "notes": "baseline or free median missing",
                }
                recon_rows.append(row)
                rank_recons[ckpt] = row
                add_cov(
                    f"reconciliation_{ckpt}_rank_{r}",
                    "PARTIAL",
                    _ev_list(run_dir, ["nvml.csv", "manifest.json"]),
                    "baseline or free median missing",
                )
                continue
            if snap_mono is not None and w_start < snap_mono - int(0.5e9):
                note += "; window does not include snapshot"
            R = None
            if segments is not None:
                seg_sum = analysis.summarize_segments(segments)
                R = seg_sum["block_bytes"]
            elif ckpt == "post_exit":
                R = 0
            X = 0
            block_sum_for_row = R
            notes = note
            if R is None:
                notes += "; snapshot missing, R unavailable"
                rec = {
                    "T_bytes": T,
                    "F_bytes": F,
                    "D_bytes": D,
                    "R_bytes": None,
                    "X_evidence_bytes": X,
                    "X_actual_bytes": None,
                    "E_bytes": None,
                    "non_idle_bytes": T - F,
                    "E_over_non_idle": None,
                    "threshold_bytes": max(256 * MIB, int(0.02 * (T - F))),
                    "within_threshold": None,
                    "negative_residual": None,
                }
            else:
                rec = analysis.compute_reconciliation(
                    total_bytes=T,
                    free_bytes=int(F),
                    baseline_non_idle_bytes=int(D),
                    torch_reserved_bytes=int(R),
                    external_evidence_bytes=X,
                )
            unclassified = None
            if ckpt == "ready":
                unclassified = 0
                for row_b in breakdown_rows:
                    if row_b.get("rank") == r and row_b.get("snapshot") == "ready" and row_b.get("purpose") == "unknown_torch":
                        unclassified += int(row_b.get("bytes") or 0)
            elif ckpt == "request_end_idle":
                unclassified = 0
                for row_b in breakdown_rows:
                    if row_b.get("rank") == r and row_b.get("snapshot") == "request_end" and row_b.get("purpose") == "unknown_torch":
                        unclassified += int(row_b.get("bytes") or 0)
            row = {
                "run_id": run_id,
                "rank": r,
                "gpu_index": gpu_index,
                "uuid": uuid,
                "checkpoint": ckpt,
                "snapshot_mono_ns": snap_mono,
                "window_start_ns": w_start,
                "window_end_ns": w_end,
                "samples": stats["sample_count"],
                "T_bytes": T,
                "F_median_bytes": int(F),
                "D_bytes": int(D),
                "R_bytes": R,
                "X_evidence_bytes": X,
                "X_actual_bytes": None,
                "E_bytes": rec.get("E_bytes"),
                "non_idle_bytes": rec.get("non_idle_bytes"),
                "E_over_non_idle": rec.get("E_over_non_idle"),
                "threshold_bytes": rec.get("threshold_bytes"),
                "within_threshold": rec.get("within_threshold"),
                "negative_residual": rec.get("negative_residual"),
                "torch_unclassified_active_bytes": unclassified,
                "torch_reserved_stats_bytes": _i(((snap or {}).get("stats") or {}).get("reserved_bytes")),
                "snapshot_block_sum_bytes": block_sum_for_row,
                "notes": notes + "; X actual external allocation = NA (no external probe; X evidence confirmed 0)",
                "raw": rec,
            }
            recon_rows.append(row)
            rank_recons[ckpt] = row
            status_rec = "PASS"
            detail_rec = (
                f"T={_fmt_bytes(T)} F={_fmt_bytes(int(F))} D={_fmt_bytes(int(D))} R={_fmt_bytes(R)} X=0(actual NA) "
                f"E={_fmt_bytes(rec.get('E_bytes'))} E/(T-F)={rec.get('E_over_non_idle')} threshold={_fmt_bytes(rec.get('threshold_bytes'))} within={rec.get('within_threshold')} unclassified_torch={_fmt_bytes(unclassified)} samples={stats['sample_count']}"
            )
            if rec.get("E_bytes") is None or not rec.get("within_threshold"):
                status_rec = "PARTIAL"
                detail_rec += f"; residual exceeds threshold or missing: {notes}"
            elif rec.get("negative_residual"):
                detail_rec += "; negative residual preserved and flagged for investigation"
            add_cov(
                f"reconciliation_{ckpt}_rank_{r}",
                status_rec,
                _ev_list(run_dir, ["nvml.csv", "manifest.json", f"rank{r}_snapshot_{'ready' if ckpt == 'ready' else 'request_end'}.json"] if ckpt != "post_exit" else ["nvml.csv", "manifest.json"]),
                detail_rec,
            )
            if ckpt == "post_exit":
                delta_free = int(F) - int(F_base)
                reclaim_ok = abs(delta_free) <= max(128 * MIB, int(0.01 * T))
                add_cov(
                    f"post_exit_reclaim_rank_{r}",
                    "PASS" if reclaim_ok else "PARTIAL",
                    _ev_list(run_dir, ["nvml.csv", "manifest.json"]),
                    f"post-exit free={_fmt_bytes(int(F))} baseline_free={_fmt_bytes(int(F_base))} delta={_fmt_bytes(delta_free)}",
                )
        recon_by_rank[r] = rank_recons
    # add post_exit_reclaim as PARTIAL if missing rows
    for r in expected_ranks:
        if not any(c["item"] == f"post_exit_reclaim_rank_{r}" for c in coverage_rows):
            add_cov(
                f"post_exit_reclaim_rank_{r}",
                "PARTIAL",
                _ev_list(run_dir, ["nvml.csv", "manifest.json"]),
                "post-exit window unavailable",
            )

    # Missing expected ranks present?
    ranks_present = [
        r for r in expected_ranks if rank_data[r]["present"].get("steps") or rank_data[r]["present"].get("ready") or rank_data[r]["present"].get("end")
    ]
    if len(ranks_present) < len(expected_ranks):
        missing = [r for r in expected_ranks if r not in ranks_present]
        add_cov(
            "all_ranks_present",
            "FAIL",
            _ev_list(run_dir, [f"rank{r}_steps.csv" for r in expected_ranks]),
            f"expected ranks 0..{tp - 1}; missing ranks {missing}",
        )
    else:
        add_cov(
            "all_ranks_present",
            "PASS",
            _ev_list(run_dir, [f"rank{r}_steps.csv" for r in expected_ranks]),
            f"all {len(expected_ranks)} ranks have data",
        )

    # Overall status
    statuses = [c["status"] for c in coverage_rows]
    if any(s == "FAIL" for s in statuses):
        overall = "FAIL"
    elif any(s == "PARTIAL" for s in statuses):
        overall = "PARTIAL"
    else:
        overall = "PASS"

    # Write CSV outputs
    common.write_csv_rows(out_dir / "breakdown.csv", BREAKDOWN_HEADER, breakdown_rows)
    common.write_csv_rows(out_dir / "coverage.csv", COVERAGE_HEADER, coverage_rows)
    common.write_csv_rows(out_dir / "reconciliation.csv", RECON_HEADER, recon_rows)

    # NVML sampled whole-GPU peaks per phase
    nvml_phase_peaks = []
    phase_windows = [
        ("baseline", _i(timeline.get("baseline_start_ns")), _i(timeline.get("server_start_ns"))),
        ("startup", _i(timeline.get("server_start_ns")), _i(timeline.get("ready_detected_ns"))),
        ("ready_idle", _i(timeline.get("ready_ack_ns")), _i(timeline.get("request_submit_ns"))),
        ("request", _i(timeline.get("request_submit_ns")), _i(timeline.get("request_response_ns"))),
        ("request_end_idle", _i(timeline.get("request_response_ns")), _i(timeline.get("idle_end_ns"))),
        ("post_exit", _i(timeline.get("server_exit_ns")), _i(timeline.get("post_exit_end_ns"))),
    ]
    seen_peak_uuids = []
    for r in expected_ranks:
        rd = rank_data[r]
        uuid = ((rd.get("ready") or {}).get("uuid") or (rd.get("end") or {}).get("uuid")
                or (rd.get("ready_ack") or {}).get("uuid") or (rd.get("proc") or {}).get("uuid"))
        if not uuid or uuid in seen_peak_uuids:
            continue
        seen_peak_uuids.append(uuid)
        rows_u = [x for x in nvml_rows if x["uuid"] == uuid]
        for phase, a, b in phase_windows:
            if a is None or b is None or b < a:
                continue
            used_vals = [
                int(x["used_bytes"]) for x in rows_u
                if a <= (x.get("mono_ns") or 0) <= b and x.get("used_bytes") is not None
            ]
            if not used_vals:
                continue
            nvml_phase_peaks.append({
                "rank": r,
                "uuid": uuid,
                "phase": phase,
                "window_start_ns": a,
                "window_end_ns": b,
                "samples": len(used_vals),
                "sampled_peak_used_bytes": max(used_vals),
                "median_used_bytes": int(statistics.median(used_vals)),
                "note": "NVML sampled peak (10ms sampling)",
            })

    # Pie chart from ready snapshot aggregated across GPUs
    pie_slices = _build_pie_slices(
        expected_ranks, rank_data, recon_by_rank, breakdown_rows, nvml_rows
    )
    total_T = sum(int(s["bytes"]) for s in pie_slices)
    if total_T <= 0:
        total_T = sum(int(x.get("total_bytes") or 0) for x in nvml_meta.get("gpus", []) or [])
    title = f"Global GPU memory at ready — {len(expected_ranks)}x GPU total {_fmt_bytes(total_T)}"
    subtitle = f"run={run_id} tp={tp} model={((manifest.get('model') or {}).get('used_path')) or 'NA'} (X external actual=NA; residual E signed)"
    pie_info = None
    try:
        pie_info = pie.draw_pie(
            out_dir / "memory_pie.png",
            out_dir / "memory_pie.svg",
            title=title,
            subtitle=subtitle,
            slices=pie_slices,
        )
    except Exception as exc:
        errors.append(f"pie chart failed: {type(exc).__name__}: {exc}")

    # Build markdown report
    report_text = _render_markdown(
        manifest=manifest,
        runtime=runtime,
        params=params,
        model=manifest.get("model") or {},
        run_id=run_id,
        tp=tp,
        expected_ranks=expected_ranks,
        rank_summaries=rank_summaries,
        rank_data=rank_data,
        coverage_rows=coverage_rows,
        recon_rows=recon_rows,
        recon_by_rank=recon_by_rank,
        breakdown_rows=breakdown_rows,
        global_crosstab=global_crosstab,
        global_unknown=global_unknown,
        activation_global=activation_global,
        kv_global=kv_global,
        graph_global=graph_global,
        workspace_global=workspace_global,
        comm_global=comm_global,
        allocator_global=allocator_global,
        phase_peaks_global=phase_peaks_global,
        nvml_stats=nvml_stats,
        nvml_meta=nvml_meta,
        interference=interference,
        service_proc_peaks=service_proc_peaks,
        nvml_phase_peaks=nvml_phase_peaks,
        pie_slices=pie_slices,
        pie_info=pie_info,
        overall=overall,
        errors=errors,
        timeline=timeline,
        req_result=req_result,
        req_input=req_input,
        request_ok=request_ok,
        status=status,
        service_pids=service_pids,
    )
    if not (run_dir / "native/raw").is_dir() and not (run_dir / "native_raw").is_dir() and recon_rows:
        from sgmem import visuals
        sections = visuals.build(run_dir, out_dir, breakdown_rows, recon_rows)
        if sections:
            visuals.publish(out_dir, sections, (manifest.get("model") or {}).get("used_path"), tp)
            report_text += "\n" + sections
    (out_dir / "report.md").write_text(report_text, encoding="utf-8")
    return {
        "run_id": run_id,
        "overall": overall,
        "coverage": coverage_rows,
        "reconciliation": recon_rows,
        "report": str(out_dir / "report.md"),
    }


def judge_uuid(nvml_meta, uuid):
    return bool(nvml_meta.get("gpus")) and any(g.get("uuid") == uuid for g in nvml_meta.get("gpus", []))


def _build_pie_slices(expected_ranks, rank_data, recon_by_rank, breakdown_rows, nvml_rows):
    sums = defaultdict(int)
    total_T = 0
    for r in expected_ranks:
        rec = recon_by_rank.get(r, {}).get("ready")
        if not rec:
            continue
        T = _i(rec.get("T_bytes"))
        F = _i(rec.get("F_median_bytes"))
        D = _i(rec.get("D_bytes"))
        R = _i(rec.get("R_bytes"))
        E = _i(rec.get("E_bytes"))
        if T is None:
            continue
        total_T += T
        if F is not None:
            sums["free (NVML)"] += F
        if D is not None:
            sums["baseline non-idle (D)"] += D
        if R is not None:
            for row in breakdown_rows:
                if row.get("rank") != r or row.get("snapshot") != "ready":
                    continue
                purpose = str(row.get("purpose"))
                val = _i(row.get("bytes"), 0) or 0
                if purpose == "inactive_free":
                    sums["Torch reserved inactive/free"] += val
                elif purpose == "unknown_torch":
                    sums["Torch unclassified active"] += val
                elif purpose.startswith("shared("):
                    sums[purpose] += val
                else:
                    sums[purpose] += val
        if E is not None and E > 0:
            sums["residual E (unattributed external/context)"] += E
        elif E is not None and E < 0:
            sums["negative residual E (see report)"] += E
    order = [
        "weights",
        "persistent_buffer",
        "kv_cache",
        "kv_metadata",
        "workspace",
        "static_io",
        "logits",
        "communication",
        "sampling",
        "shared(logits+static_io)",
        "Torch unclassified active",
        "Torch reserved inactive/free",
        "baseline non-idle (D)",
        "residual E (unattributed external/context)",
        "free (NVML)",
    ]
    slices = []
    idx = 0
    for label in order:
        val = sums.get(label, 0)
        if val > 0:
            slices.append(
                {
                    "label": label,
                    "bytes": int(val),
                    "color": pie.PALETTE[idx % len(pie.PALETTE)],
                }
            )
            idx += 1
    for label, val in sums.items():
        if label not in order and val > 0:
            slices.append(
                {
                    "label": label,
                    "bytes": int(val),
                    "color": pie.PALETTE[idx % len(pie.PALETTE)],
                }
            )
            idx += 1
    return slices


def _render_markdown(**kw) -> str:
    manifest = kw["manifest"]
    runtime = kw["runtime"]
    params = kw["params"]
    model = kw["model"]
    run_id = kw["run_id"]
    tp = kw["tp"]
    expected_ranks = kw["expected_ranks"]
    rank_summaries = kw["rank_summaries"]
    rank_data = kw["rank_data"]
    coverage_rows = kw["coverage_rows"]
    recon_rows = kw["recon_rows"]
    recon_by_rank = kw["recon_by_rank"]
    breakdown_rows = kw["breakdown_rows"]
    global_crosstab = kw["global_crosstab"]
    activation_global = kw["activation_global"]
    kv_global = kw["kv_global"]
    graph_global = kw["graph_global"]
    workspace_global = kw["workspace_global"]
    comm_global = kw["comm_global"]
    allocator_global = kw["allocator_global"]
    phase_peaks_global = kw["phase_peaks_global"]
    nvml_stats = kw["nvml_stats"]
    nvml_meta = kw["nvml_meta"]
    interference = kw["interference"]
    pie_slices = kw["pie_slices"]
    overall = kw["overall"]
    errors = kw["errors"]
    timeline = kw["timeline"]
    req_result = kw["req_result"]
    req_input = kw["req_input"]
    request_ok = kw["request_ok"]
    status = kw["status"]
    lines = []
    lines.append(f"# sgmem memory report — {run_id}")
    lines.append("")
    lines.append(f"**Overall status: {overall}**")
    lines.append("")
    lines.append(f"- run_id: `{run_id}`  mode: `{manifest.get('mode')}`  status: `{status}`")
    lines.append(
        f"- model used: `{model.get('used_path')}`  requested: `{model.get('requested_path')}`"
    )
    if model.get("note"):
        lines.append(f"- model path note: {model.get('note')}")
    lines.append(
        f"- params: TP={tp} DP={params.get('dp')} PP={params.get('pp')} dtype={params.get('dtype')} context_length={params.get('context_length')} max_total_tokens={params.get('max_total_tokens')} max_running_requests={params.get('max_running_requests')} chunked_prefill_size={params.get('chunked_prefill_size')} decode_graph={params.get('cuda_graph_backend_decode')} bs_decode={params.get('cuda_graph_bs_decode')} prefill_graph={params.get('cuda_graph_backend_prefill')}"
    )
    lines.append(
        f"- server: host={params.get('host')} port={params.get('port')} gpus={params.get('gpus')} command=`{' '.join(str(x) for x in (manifest.get('server_cmd') or []))}`"
    )
    git = runtime.get("git") or {}
    lines.append(
        f"- environment: sglang={runtime.get('sglang_version')} path=`{runtime.get('sglang_import_path')}` commit={git.get('commit')} torch={runtime.get('torch_version')} cuda={runtime.get('torch_cuda_version')} allocator={runtime.get('torch_allocator_backend')} driver={nvml_meta.get('driver_version')} cuda_driver={nvml_meta.get('cuda_driver_version')} kvcached={runtime.get('kvcached')}"
    )
    lines.append(
        f"- request: HTTP {req_result.get('http_status')} prompt_tokens={req_result.get('prompt_tokens')} completion_tokens={req_result.get('completion_tokens')} input_seed={req_input.get('seed')} input_count={req_input.get('count')} input_sha256={req_input.get('sha256')} request_ok={request_ok}"
    )
    if errors:
        lines.append(f"- report warnings: {errors}")
    lines.append("")
    lines.append("## 1. GPU hardware and NVML sampling")
    gpu_rows = []
    for g in nvml_meta.get("gpus", []) or []:
        gpu_rows.append(
            [
                g.get("index"),
                g.get("name"),
                g.get("uuid"),
                _fmt_bytes(g.get("total_bytes")),
                _fmt_bytes(g.get("free_bytes")),
                _fmt_bytes(g.get("used_bytes")),
                "NA" if g.get("driver_reserved_bytes") is None else _fmt_bytes(g["driver_reserved_bytes"]),
            ]
        )
    lines.append(
        _md_table(
            ["GPU", "name", "UUID", "total", "free@start", "used@start", "driver_reserved"],
            gpu_rows,
        )
    )
    lines.append("")
    if nvml_stats:
        lines.append(
            "NVML (standalone process) sampling: "
            + "; ".join(
                f"{s['uuid']} rows={s['rows']} median_interval={s['interval']['median']}ns min={s['interval']['min']}ns p99={s['interval_p99_ns']}ns max={s['interval_max_ns']}ns gaps>100ms={s['gaps_gt_100ms']}"
                for s in nvml_stats
            )
            + f". driver_reserved supported={nvml_meta.get('driver_reserved_supported')} ({nvml_meta.get('driver_reserved_note')})."
        )
    else:
        lines.append("NVML sampling data missing.")
    lines.append(
        f"Process interference: {list(interference.values())[:10] if interference else 'none observed during run'}"
    )
    lines.append("")
    lines.append("## 2. Per-GPU capacity and reconciliation")
    lines.append(
        "Formula: `E = T - F - D - R - X`, where T=GPU capacity, F=median free in stable window, D=pre-start non-idle baseline, R=deduped Torch reserved from snapshot (all pools), X=0 confirmed (actual external allocation = NA), E=signed residual. Stable windows are aligned to the snapshot time using NVML medians."
    )
    lines.append("")
    rec_table = []
    for row in recon_rows:
        if not row.get("uuid"):
            rec_table.append(
                [
                    row.get("rank"),
                    row.get("gpu_index"),
                    row.get("checkpoint"),
                    "NA",
                    "NA",
                    "NA",
                    "NA",
                    "NA",
                    "NA",
                    "NA",
                    "NA",
                    "NA",
                    "missing/uuid",
                ]
            )
            continue
        rec_table.append(
            [
                row.get("rank"),
                row.get("gpu_index"),
                row.get("checkpoint"),
                _fmt_bytes(row.get("T_bytes")),
                _fmt_bytes(row.get("F_median_bytes")),
                _fmt_bytes(row.get("D_bytes")),
                _fmt_bytes(row.get("R_bytes")),
                "0 (actual NA)" if row.get("X_evidence_bytes") is not None else "NA",
                _fmt_bytes(row.get("E_bytes")),
                row.get("E_over_non_idle"),
                _fmt_bytes(row.get("threshold_bytes")),
                row.get("within_threshold"),
                _fmt_bytes(row.get("torch_unclassified_active_bytes")),
            ]
        )
    lines.append(
        _md_table(
            ["rank", "GPU", "checkpoint", "T", "F median", "D", "R", "X", "E", "E/(T-F)", "threshold", "within", "Torch unclassified active"],
            rec_table,
        )
    )
    lines.append("")
    lines.append(
        "Torch reserved conservation is also checked per snapshot: R equals active_allocated + active_awaiting_free + inactive blocks (alignment is already inside block sizes). Whole-GPU peaks below are NVML sampled peaks (10 ms sampling)."
    )
    lines.append("")
    lines.append("## 3. Purpose x pool cross table")
    for snap_kind in ("ready", "request_end"):
        lines.append(f"### {snap_kind} snapshot (all ranks aggregated, MiB)")
        rows_ct = []
        entries = global_crosstab[snap_kind]
        pools = sorted({pool for (_, pool) in entries})
        purposes = sorted({purpose for (purpose, _) in entries})
        for purpose in purposes:
            vals = []
            total = 0
            for pool in pools:
                v = entries.get((purpose, pool), 0)
                vals.append(_fmt_mib(v))
                total += v
            rows_ct.append([purpose, *vals, _fmt_mib(total)])
        if rows_ct:
            lines.append(_md_table(["purpose", *pools, "total"], rows_ct))
        else:
            lines.append("_No snapshot rows available._")
        lines.append("")
    lines.append(
        "Graph is a pool dimension (`default` vs `graph_private`); Activation and Workspace are purpose dimensions. Blocks claimed by multiple purposes are marked `shared(...)` and counted once per simultaneously live block; out-of-pool buffers referenced by the graph appear under their purpose (e.g. `static_io` / `logits`) with `graph_referenced=True`."
    )
    lines.append("")
    lines.append("## 4. Per-rank phases and peaks")
    step_rows = []
    for r in expected_ranks:
        rs = rank_summaries.get(r)
        if not rs:
            step_rows.append([r, "MISSING", "NA", "NA", "NA", "NA", "NA", "NA", "NA"])
            continue
        step_rows.append(
            [
                r,
                rs["warmup_steps"],
                rs["business_steps"],
                rs["eager_prefill_steps"],
                rs["business_decode_steps"],
                rs["decode_graph_hit_steps"],
                rs["replays_startup"],
                rs["replays_business"],
                f"{rs['uuid']} (GPU {rs['gpu_index']})",
            ]
        )
    lines.append(
        _md_table(
            ["rank", "warmup steps", "business steps", "eager prefill", "decode steps", "decode graph hits", "replays(warmup)", "replays(business)", "uuid"],
            step_rows,
        )
    )
    lines.append("")
    # compact per-rank step summary (full per-step rows remain in rank*_steps.csv)
    summary_rows = []
    for r in expected_ranks:
        steps_r = rank_data[r].get("steps", [])
        warm = [x for x in steps_r if x.get("phase") == "startup_warmup"]
        biz = [x for x in steps_r if x.get("phase") == "business"]
        pre = [x for x in biz if x.get("is_prefill")]
        dec = [x for x in biz if x.get("is_decode")]
        dec_graph = [x for x in dec if x.get("graph_hit")]
        pre_desc = "; ".join(
            f"step{x.get('step_idx')}:{x.get('num_tokens')}tok,ext={x.get('extend_tokens')},host={round(x.get('host_ms') or 0,2)}ms,stream={round(x.get('stream_ms') or 0,2) if x.get('stream_ms') is not None else 'NA'}ms,graph={x.get('graph_hit')}"
            for x in pre
        )
        dec_host = [x.get("host_ms") for x in dec if x.get("host_ms") is not None]
        dec_stream = [x.get("stream_ms") for x in dec if x.get("stream_ms") is not None]
        summary_rows.append(
            [
                r,
                f"{len(warm)} (extend={sum(1 for x in warm if x.get('is_prefill'))}, decode={sum(1 for x in warm if x.get('is_decode'))})",
                len(biz),
                pre_desc or "none",
                f"n={len(dec)}, tokens={sum(int(x.get('decode_tokens') or 0) for x in dec)}, batch={sorted({x.get('batch_size') for x in dec})}, padding={sorted({x.get('padding') for x in dec})}, graph_hits={len(dec_graph)}, host_ms_median={round(statistics.median(dec_host),3) if dec_host else 'NA'}, stream_ms_median={round(statistics.median(dec_stream),3) if dec_stream else 'NA'}",
                f"startup={rank_summaries.get(r, {}).get('replays_startup')} business={rank_summaries.get(r, {}).get('replays_business')}",
            ]
        )
    lines.append(
        "Step summary (host_ms is host-only CPU time; stream_ms is CUDA-event stream time recorded asynchronously outside capture; full per-step rows incl. every extend/decode token count, batch, padding, graph_hit and timing are in `rank*_steps.csv`):"
    )
    lines.append("")
    if summary_rows:
        lines.append(
            _md_table(
                ["rank", "warmup steps (marked separately)", "business steps", "business eager prefill chunks", "business decode summary", "graph replay hook counts"],
                summary_rows,
            )
        )
    else:
        lines.append("_No steps recorded._")
    lines.append("")
    peaks_rows = []
    for p in phase_peaks_global:
        peaks_rows.append(
            [
                p.get("rank"),
                _fmt_bytes(p.get("startup_peak_allocated_bytes")),
                _fmt_bytes(p.get("startup_peak_reserved_bytes")),
                _fmt_bytes(p.get("business_peak_allocated_bytes")),
                _fmt_bytes(p.get("business_peak_reserved_bytes")),
                _fmt_bytes(p.get("business_peak_allocated_delta_bytes")),
                _fmt_bytes(p.get("first_prefill_transient_peak_bytes")),
                _fmt_bytes(p.get("whole_window_transient_peak_bytes")),
                _fmt_bytes(p.get("torch_peak_allocated_delta_bytes")),
            ]
        )
    lines.append("### Torch phase peaks (startup peak saved before reset; business peak after reset)")
    lines.append(
        _md_table(
            ["rank", "startup peak allocated", "startup peak reserved", "business peak allocated", "business peak reserved", "business peak delta allocated", "first eager prefill step transient peak (history)", "whole request window transient peak (history)", "torch peak allocated delta"],
            peaks_rows,
        )
    )
    lines.append("")
    lines.append("### Whole-GPU NVML sampled peaks (10 ms sampling)")
    nvml_peak_rows = []
    for p in kw.get("nvml_phase_peaks") or []:
        nvml_peak_rows.append([
            p.get("rank"),
            p.get("phase"),
            p.get("samples"),
            _fmt_bytes(p.get("sampled_peak_used_bytes")),
            _fmt_bytes(p.get("median_used_bytes")),
            p.get("note"),
        ])
    if nvml_peak_rows:
        lines.append(_md_table(["rank", "phase", "samples", "sampled peak used", "median used", "note"], nvml_peak_rows))
    else:
        lines.append("_NVML phase windows unavailable._")
    lines.append("")
    lines.append("## 5. Evidence details")
    lines.append("### 5.1 KV cache")
    kv_rows = []
    for k in kv_global:
        kv_rows.append(
            [
                k["rank"],
                k["capacity_tokens"],
                k["total_pages"],
                k["page_size"],
                k["max_total_tokens_runner"],
                k["max_total_tokens_config"],
                _fmt_bytes(k["kv_storage_bytes"]),
                _fmt_bytes(k["k_storage_bytes"]),
                _fmt_bytes(k["v_storage_bytes"]),
                k["max_used_tokens"],
                round(k["max_used_pages"] or 0, 3),
                k["end_used_tokens"],
                k["end_used_pages"],
                k["end_cached_tokens"],
                k["end_free_tokens"],
                k["radix_cache_enabled"],
            ]
        )
    lines.append(
        _md_table(
            ["rank", "capacity tokens", "capacity pages", "page size", "max_total_num_tokens(runner)", "max_total_tokens(config)", "K+V storage", "K storage", "V storage", "max used tokens", "max used pages", "end used tokens", "end used pages", "end cached tokens", "end free tokens", "radix"],
            kv_rows,
        )
    )
    lines.append("")
    lines.append("### 5.2 Activation evidence")
    lines.append(
        "Module hooks record real tensor metadata for `qkv_proj` and `gate_up_proj` on the first eager prefill only (no tensor refs retained). Torch memory history (`stacks='python'`, bounded) is replayed from ready to request end; transient peaks are live-bytes peaks from replay, not forward-return diffs. If history is truncated, the step peak is NA and the whole-window peak + observed tensor sizes are reported."
    )
    lines.append("")
    act_rows = []
    for a in activation_global:
        first_pk = a.get("first_prefill_peak") or {}
        act_rows.append(
            [
                a["rank"],
                a["sample_count"],
                f"{a['qkv_count']} {a['qkv_bytes']}",
                f"{a['mlp_count']} {a['mlp_bytes']}",
                a["matched_count"],
                a["freed_within_request_count"],
                a["first_prefill_step"],
                _fmt_bytes(first_pk.get("transient_peak_bytes")) if first_pk else "NA",
                _fmt_bytes(a.get("whole_window_transient_peak_bytes")),
                _fmt_bytes(a.get("torch_peak_allocated_delta")),
                a.get("truncated"),
            ]
        )
    lines.append(
        _md_table(
            ["rank", "samples", "qkv samples (storage bytes)", "mlp samples (storage bytes)", "history matched", "freed within request", "first prefill step", "first prefill step transient peak", "whole-request transient peak", "torch peak delta", "history truncated"],
            act_rows,
        )
    )
    lines.append("")
    ex_rows = []
    for a in activation_global:
        for s in a.get("sample_examples", [])[:2]:
            ex_rows.append(
                [
                    a["rank"],
                    s.get("module_name"),
                    s.get("shape"),
                    s.get("dtype"),
                    _fmt_bytes(s.get("storage_nbytes")),
                    s.get("data_ptr"),
                    s.get("alloc_gen"),
                    s.get("allocation_site"),
                    s.get("freed_within_request"),
                    s.get("lifetime_us"),
                ]
            )
    if ex_rows:
        lines.append(
            _md_table(
                ["rank", "module", "shape", "dtype", "storage bytes", "storage ptr", "alloc_gen", "allocation site (history frames)", "freed within request", "lifetime_us"],
                ex_rows,
            )
        )
        lines.append("")
    lines.append("### 5.3 Workspace")
    ws_rows = []
    for w in workspace_global:
        if not w["records"]:
            ws_rows.append(
                [w["rank"], "NA", "NA", "NA", "NA", "NA", "NA", "NA"]
            )
        for rec in w["records"]:
            ws_rows.append(
                [
                    w["rank"],
                    rec.get("detail"),
                    _fmt_bytes(rec.get("storage_nbytes")),
                    rec.get("storage_ptr"),
                    rec.get("shape"),
                    rec.get("dtype"),
                    rec.get("graph_referenced"),
                    rec.get("source"),
                ]
            )
        if w.get("gemm_workspace"):
            ws_rows.append(
                [
                    w["rank"],
                    "GEMM workspace",
                    w["gemm_workspace"].get("status"),
                    "",
                    "",
                    "",
                    "",
                    w["gemm_workspace"].get("evidence"),
                ]
            )
    lines.append(
        _md_table(
            ["rank", "holder/attr", "size", "storage ptr", "shape", "dtype", "graph_referenced", "source/evidence"],
            ws_rows,
        )
    )
    lines.append("")
    lines.append("### 5.4 CUDA Graph")
    gr_rows = []
    for g in graph_global:
        dec = g.get("decode") or {}
        pool = g.get("pool_summary_ready") or {}
        gr_rows.append(
            [
                g["rank"],
                dec.get("capture_count"),
                dec.get("capture_list"),
                dec.get("pool_handle"),
                pool.get("matched"),
                _fmt_bytes(pool.get("reserved_bytes")),
                _fmt_bytes(pool.get("active_allocated_bytes")),
                _fmt_bytes(pool.get("active_awaiting_free_bytes")),
                _fmt_bytes(pool.get("inactive_bytes")),
                f"{g['replays_startup']}/{g['replays_business']} (steps graph_hit={g['decode_graph_hit_steps']})",
                f"{g['static_io_storage_count']} / {_fmt_bytes(g['static_io_bytes'])} (shared w/ logits={g['static_io_shared_with_logits_storages']})",
                (dec.get("capture_bs"), dec.get("max_bs")),
                g.get("capture_delta_informational"),
            ]
        )
    lines.append(
        _md_table(
            ["rank", "capture count", "capture list", "pool handle", "pool matched", "graph pool reserved", "active", "awaiting", "inactive", "replays startup/business", "static IO storages / bytes", "capture_bs/max_bs", "capture delta (informational only, NOT private pool size)"],
            gr_rows,
        )
    )
    lines.append(
        "The graph private pool is identified by its `segment_pool_id` (pool handle); shared pools are counted once by pool id. Static I/O buffers live in the default pool and can be referenced by captured graphs; capture before/after delta is not named the graph private pool."
    )
    lines.append("")
    lines.append("### 5.5 Communication, sampling, logits")
    csl_rows = []
    for c in comm_global:
        ca_groups = [g.get("group") for g in (c["comm_groups"] or []) if g.get("ca_comm_present")]
        other_comms = sorted({x for g in (c["comm_groups"] or []) for x in (g.get("other_comms") or [])})
        if c["comm_records"]:
            comm_cell = f"custom all-reduce visible={[(x.get('detail'), x.get('storage_nbytes')) for x in c['comm_records']]}"
        else:
            comm_cell = f"custom all-reduce NA (ca_comm not initialized; other_comms={other_comms}; see server.log)"
        csl_rows.append(
            [
                c["rank"],
                comm_cell,
                f"buffers={[(x.get('detail'), x.get('storage_nbytes')) for x in c['logits_records']]}; history logits allocs={c['logits_history_allocs']}",
                f"persistent={len(c['sampling_records'])}; history sampling allocs={c['sampling_history_allocs']}; notes={c['sampling_notes']}",
            ]
        )
    lines.append(
        _md_table(
            ["rank", "custom all-reduce / comm", "logits", "sampling"],
            csl_rows,
        )
    )
    lines.append(
        "NCCL communicators, CUDA context and native cudaMalloc buffers (including CustomAllreduce create_shared_buffer) have no independent measurement here; they remain in residual E and are marked unknown rather than classified."
    )
    lines.append("")
    lines.append("### 5.6 Allocator and snapshot conservation")
    al_rows = []
    for a in allocator_global:
        for name in ("ready", "request_end"):
            v = a[name]
            al_rows.append(
                [
                    a["rank"],
                    name,
                    _fmt_bytes(v["active_allocated"]),
                    _fmt_bytes(v["active_awaiting_free"]),
                    _fmt_bytes(v["inactive"]),
                    _fmt_bytes(v["block_bytes"]),
                    _fmt_bytes(v["internal_alignment_overhead"]),
                    _fmt_bytes(v["stats_reserved"]),
                    _fmt_bytes(v["stats_allocated"]),
                    v["num_alloc_retries"],
                    v["num_ooms"],
                ]
            )
    lines.append(
        _md_table(
            ["rank", "snapshot", "active_allocated", "active_awaiting_free", "inactive", "block sum (R)", "internal alignment overhead", "stats reserved", "stats allocated", "retries", "ooms"],
            al_rows,
        )
    )
    lines.append(
        "Native allocator R equals active_allocated + active_awaiting_free + inactive blocks; internal alignment is already included in block sizes. Invisible allocator items are NA."
    )
    lines.append("")
    lines.append("## 6. Coverage checklist and acceptance")
    cov_rows = []
    for c in coverage_rows:
        cov_rows.append([c["item"], c["status"], c["evidence_files"], c["detail"]])
    lines.append(_md_table(["item", "status", "evidence files", "detail"], cov_rows))
    lines.append("")
    fail_items = [c for c in coverage_rows if c["status"] == "FAIL"]
    partial_items = [c for c in coverage_rows if c["status"] == "PARTIAL"]
    lines.append(f"### Acceptance result: **{overall}**")
    if fail_items:
        lines.append("FAIL items:")
        for c in fail_items:
            lines.append(f"- `{c['item']}`: {c['detail']} (evidence: {c['evidence_files']})")
    if partial_items:
        lines.append("PARTIAL items:")
        for c in partial_items:
            lines.append(f"- `{c['item']}`: {c['detail']} (evidence: {c['evidence_files']})")
    if not fail_items and not partial_items:
        lines.append("All checklist items passed.")
    lines.append("")
    lines.append("## 7. Largest unknown items and next minimal diagnostic")
    unknown_rows = []
    for r in expected_ranks:
        for snap_kind in ("ready", "request_end"):
            ub = [
                row
                for row in breakdown_rows
                if row.get("rank") == r and row.get("snapshot") == snap_kind and row.get("purpose") == "unknown_torch"
            ]
            ub.sort(key=lambda x: int(x.get("bytes") or 0), reverse=True)
            for row in ub[:3]:
                unknown_rows.append(
                    [
                        r,
                        snap_kind,
                        row.get("pool"),
                        int(row.get("address_start") or 0),
                        _fmt_bytes(row.get("bytes")),
                        row.get("evidence"),
                    ]
                )
    if unknown_rows:
        lines.append(
            _md_table(
                ["rank", "snapshot", "pool", "address", "bytes", "evidence"],
                unknown_rows[:24],
            )
        )
    else:
        lines.append("No unclassified active Torch blocks.")
    lines.append("")
    residual_rows = []
    for r in expected_ranks:
        for ckpt in ("ready", "request_end_idle"):
            rec = recon_by_rank.get(r, {}).get(ckpt)
            if rec:
                residual_rows.append(
                    [
                        r,
                        ckpt,
                        _fmt_bytes(rec.get("E_bytes")),
                        rec.get("E_over_non_idle"),
                        rec.get("within_threshold"),
                    ]
                )
    if residual_rows:
        lines.append(
            _md_table(["rank", "checkpoint", "residual E", "E/(T-F)", "within threshold"], residual_rows)
        )
        lines.append("")
    sp = kw.get("service_proc_peaks") or []
    if sp:
        lines.append("NVML service-process sampled peaks (mapped by rank PID; includes Torch reserved + external CUDA context/NCCL allocations):")
        lines.append("")
        lines.append(
            _md_table(
                ["rank", "pid", "process", "uuid", "NVML sampled peak used", "samples"],
                [
                    [
                        x.get("rank"),
                        x.get("pid"),
                        x.get("process_name"),
                        x.get("uuid"),
                        _fmt_bytes(x.get("max_used_bytes")),
                        x.get("samples"),
                    ]
                    for x in sp
                ],
            )
        )
        lines.append("")
    lines.append(
        "Next minimal diagnostic: inspect the largest unclassified Torch blocks in `rank*_snapshot_*.json` (address/size and surrounding storage mapping), verify no other GPU process appeared in `nvml_processes.csv`, and re-check the residual E stable window. Only if external allocation attribution is still required after those checks, run a targeted CUPTI capture for M1; do not classify residual E by forcing categories."
    )
    lines.append("")
    lines.append("## 8. Global GPU memory pie chart")
    lines.append("![Global GPU memory](memory_pie.png)")
    lines.append("")
    lines.append(
        f"Total pie bytes = {_fmt_bytes(sum(int(s['bytes']) for s in pie_slices))}; slices (ready snapshot, all GPUs aggregated): "
        + "; ".join(f"{s['label']}={_fmt_bytes(s['bytes'])}" for s in pie_slices)
    )
    lines.append("")
    lines.append("## 9. Files")
    lines.append(
        "manifest.json, nvml.csv, nvml_processes.csv, nvml_meta.json, server.log, per-rank steps/events/snapshots/history, breakdown.csv, coverage.csv, reconciliation.csv, report.md, memory_pie.png, memory_pie.svg, request_input_ids.json, request_response.json"
    )
    lines.append("")
    return "\n".join(lines)


def _write_minimal_fail(run_dir: Path, out_dir: Path, errors: list[str]) -> dict:
    run_id = run_dir.name
    common.write_csv_rows(out_dir / "breakdown.csv", BREAKDOWN_HEADER, [])
    cov = [
        {
            "run_id": run_id,
            "item": "manifest",
            "status": "FAIL",
            "evidence_files": "manifest.json (missing/unreadable)",
            "detail": "; ".join(errors),
        }
    ]
    common.write_csv_rows(out_dir / "coverage.csv", COVERAGE_HEADER, cov)
    common.write_csv_rows(out_dir / "reconciliation.csv", RECON_HEADER, [])
    text = (
        f"# sgmem memory report — {run_id}\n\n**Overall status: FAIL**\n\n"
        f"Raw manifest records unreadable: {'; '.join(errors)}\n\n"
        "Evidence: manifest.json (missing/unreadable).\n"
    )
    (out_dir / "report.md").write_text(text, encoding="utf-8")
    return {"run_id": run_id, "overall": "FAIL", "coverage": cov, "reconciliation": []}
