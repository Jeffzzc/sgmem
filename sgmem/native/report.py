"""Write native attribution outputs and per-run report."""

from __future__ import annotations

import csv
import json
import os
from collections import defaultdict
from pathlib import Path

from sgmem.native import parse as native_parse
from sgmem.native import attribute as native_attr

MIB = 1024 * 1024
GIB = 1024 * 1024 * 1024


def _fmt_bytes(n):
    try:
        n = int(n)
    except Exception:
        return ""
    sign = "-" if n < 0 else ""
    v = abs(n)
    if v >= GIB:
        return f"{sign}{v / GIB:.3f} GiB"
    if v >= MIB:
        return f"{sign}{v / MIB:.2f} MiB"
    if v >= 1024:
        return f"{sign}{v / 1024:.1f} KiB"
    return f"{sign}{v} B"


def _sanitize_jsonable(obj):
    if isinstance(obj, dict):
        return {k: _sanitize_jsonable(v) for k, v in obj.items() if not str(k).startswith("_")}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_jsonable(x) for x in obj]
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)


def _write_csv(path: Path, rows: list[dict], fields: list[str] | None = None):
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
                if isinstance(v, (dict, list, tuple)):
                    v = json.dumps(v, ensure_ascii=False)
                out[k] = v
            w.writerow(out)


def _write_jsonl(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(_sanitize_jsonable(r), ensure_ascii=False) + "\n")


ALLOCATION_JSON_FIELDS = [
    "allocation_id",
    "generation",
    "record_type",
    "timestamp_ns",
    "timestamp_epoch_ns",
    "free_timestamp_ns",
    "free_epoch_ns",
    "lifetime_ns",
    "pid",
    "tid",
    "tp_rank",
    "is_tp_worker",
    "gpu_uuid",
    "gpu_uuid_source",
    "device_id",
    "context_id",
    "stream_id",
    "correlation_id",
    "allocation_address",
    "allocation_address_u64",
    "allocation_size",
    "allocation_api",
    "allocation_result",
    "free_api",
    "free_result",
    "free_correlation_id",
    "source_library",
    "source_library_path",
    "native_call_stack",
    "stack_modules",
    "semantic_scope",
    "semantic_scope_raw",
    "is_async",
    "memory_kind",
    "memory_kind_name",
    "is_gpu_memory",
    "is_device_static",
    "memory_name",
    "pool_type",
    "pool_address",
    "pool_release_threshold",
    "pool_size_or_pid",
    "pool_utilized_size",
    "pc",
    "paired",
    "component",
    "component_label",
    "owner",
    "purpose",
    "purpose_label",
    "allocator",
    "lifetime_class",
    "evidence_grade",
    "evidence_basis",
    "attribution_confidence",
    "physical_id",
    "counts_as_physical",
    "is_physical",
    "vmm_kind",
    "vmm_caller_source",
    "vmm_caller_stack",
    "torch_overlap",
    "torch_overlap_ready",
    "torch_overlap_request_end",
    "torch_segment_purpose",
    "torch_segment_pool",
    "torch_graph_referenced",
    "cublas_workspace_hook_match",
    "allocator_dimension",
    "purpose_dimension",
    "owner_dimension",
]


def build_allocation_output_rows(allocations: list[dict]) -> list[dict]:
    out = []
    for a in allocations:
        row = {}
        row["allocation_id"] = a.get("allocation_id")
        row["generation"] = a.get("generation")
        row["record_type"] = a.get("record_type") or "memory2_allocation"
        row["timestamp_ns"] = a.get("allocation_timestamp_ns")
        row["timestamp_epoch_ns"] = a.get("allocation_epoch_ns")
        row["free_timestamp_ns"] = a.get("free_timestamp_ns")
        row["free_epoch_ns"] = a.get("free_epoch_ns")
        row["lifetime_ns"] = a.get("free_lifetime_ns")
        for k in (
            "pid",
            "tid",
            "tp_rank",
            "is_tp_worker",
            "gpu_uuid",
            "gpu_uuid_source",
            "device_id",
            "context_id",
            "stream_id",
            "correlation_id",
            "allocation_address",
            "allocation_address_u64",
            "allocation_size",
            "allocation_api",
            "allocation_result",
            "free_api",
            "free_result",
            "free_correlation_id",
            "source_library",
            "source_library_path",
            "native_call_stack",
            "stack_modules",
            "semantic_scope",
            "semantic_scope_raw",
            "is_async",
            "memory_kind",
            "memory_kind_name",
            "is_gpu_memory",
            "is_device_static",
            "memory_name",
            "pool_type",
            "pool_address",
            "pool_release_threshold",
            "pool_size_or_pid",
            "pool_utilized_size",
            "pc",
            "paired",
            "component",
            "component_label",
            "owner",
            "purpose",
            "purpose_label",
            "allocator",
            "lifetime_class",
            "evidence_grade",
            "evidence_basis",
            "attribution_confidence",
            "physical_id",
            "counts_as_physical",
            "is_physical",
            "vmm_kind",
            "vmm_caller_source",
            "vmm_caller_stack",
            "torch_overlap",
            "torch_overlap_ready",
            "torch_overlap_request_end",
            "torch_graph_referenced",
        ):
            row[k] = a.get(k)
        if a.get("torch_segment_purposes") is not None:
            row["torch_segment_purpose"] = a.get("torch_segment_purposes")
        row["torch_segment_pool"] = a.get("torch_segment_pool")
        hook = a.get("cublas_workspace_hook_match")
        if hook:
            row["cublas_workspace_hook_match"] = {
                "api": hook.get("api"),
                "handle": hook.get("handle"),
                "workspace_ptr": hex(int(hook.get("workspace_ptr") or 0)),
                "workspace_size": hook.get("workspace_size"),
                "wall_ns": hook.get("wall_ns"),
            }
        row["allocator_dimension"] = a.get("allocator_dimension")
        row["purpose_dimension"] = a.get("purpose_dimension")
        row["owner_dimension"] = a.get("owner_dimension")
        out.append(row)
    return out


NATIVE_OUTPUT_FILES = [
    "native_allocations.jsonl",
    "native_api_trace.jsonl",
    "allocation_sources.csv",
    "vmm_physical_ledger.csv",
    "ipc_mapping.csv",
    "nccl_memory.csv",
    "cublas_memory.csv",
    "graph_memory.csv",
    "context_baseline.csv",
    "attribution_evidence.csv",
    "full_reconciliation.csv",
    "resource_counts.csv",
    "unknown_allocations.csv",
    "breakdown.csv",
    "collector_coverage.csv",
    "allocation_timeline.csv",
    "allocation_timeline.svg",
    "report.md",
]


def build_timeline_rows(allocations: list[dict], rank_info: dict | None = None) -> list[dict]:
    """Cumulative physical allocation/free timeline per rank and component."""
    events = []
    for a in allocations:
        if not a.get("is_physical", True):
            continue
        t0 = a.get("allocation_epoch_ns") or a.get("allocation_timestamp_ns")
        t1 = a.get("free_epoch_ns") or a.get("free_timestamp_ns")
        size = int(a.get("allocation_size") or 0)
        if not t0 or size <= 0:
            continue
        events.append(
            {
                "timestamp_ns": int(t0),
                "pid": a.get("pid"),
                "tp_rank": a.get("tp_rank"),
                "gpu_uuid": a.get("gpu_uuid"),
                "event": "alloc",
                "component": a.get("component"),
                "purpose": a.get("purpose"),
                "allocation_id": a.get("allocation_id"),
                "address": a.get("allocation_address"),
                "size": size,
                "delta_bytes": size,
            }
        )
        if t1 is not None:
            events.append(
                {
                    "timestamp_ns": int(t1),
                    "pid": a.get("pid"),
                    "tp_rank": a.get("tp_rank"),
                    "gpu_uuid": a.get("gpu_uuid"),
                    "event": "free",
                    "component": a.get("component"),
                    "purpose": a.get("purpose"),
                    "allocation_id": a.get("allocation_id"),
                    "address": a.get("allocation_address"),
                    "size": size,
                    "delta_bytes": -size,
                }
            )
    events.sort(key=lambda r: (r["timestamp_ns"], r["pid"] if r["pid"] is not None else -1))
    active = defaultdict(int)
    active_comp = defaultdict(int)
    out = []
    for ev in events:
        key = (ev["pid"], ev["tp_rank"], ev["component"])
        active[key] += ev["delta_bytes"]
        active_comp[ev["component"]] += ev["delta_bytes"]
        row = dict(ev)
        row["active_bytes_pid_component"] = active[key]
        row["active_bytes_component_all"] = active_comp[ev["component"]]
        row["active_bytes_all"] = sum(active.values())
        out.append(row)
    return out


def write_timeline_svg(path: Path, timeline_rows: list[dict], title: str = "Native allocation/free timeline"):
    if not timeline_rows:
        path.write_text("<svg xmlns='http://www.w3.org/2000/svg' width='900' height='120'><text x='20' y='40'>No timeline events</text></svg>", encoding="utf-8")
        return
    # aggregate active bytes over time per rank (total active physical)
    events_by_rank = defaultdict(list)
    for r in timeline_rows:
        events_by_rank[r.get("tp_rank")].append(r)
    ranks = sorted(events_by_rank.keys(), key=lambda x: (x is None, x))
    series = {}
    tmin = None
    tmax = None
    for rk in ranks:
        cur = 0
        pts = []
        for ev in events_by_rank[rk]:
            cur += int(ev.get("delta_bytes") or 0)
            ts = int(ev.get("timestamp_ns") or 0)
            pts.append((ts, cur))
            tmin = ts if tmin is None else min(tmin, ts)
            tmax = ts if tmax is None else max(tmax, ts)
        series[rk] = pts
    if tmin is None or tmax is None or tmax <= tmin:
        tmax = (tmin or 0) + 1
    W, H = 1100, 420
    left, right, top, bottom = 80, 30, 40, 60
    pw, ph = W - left - right, H - top - bottom
    max_y = max(1, max((v for pts in series.values() for _, v in pts), default=1))
    colors = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf", "#8c564b", "#e377c2"]
    parts = [
        f"<svg xmlns='http://www.w3.org/2000/svg' width='{W}' height='{H}' font-family='sans-serif'>",
        f"<rect width='{W}' height='{H}' fill='white'/>",
        f"<text x='{left}' y='24' font-size='16' font-weight='bold'>{title}</text>",
        f"<line x1='{left}' y1='{top+ph}' x2='{left+pw}' y2='{top+ph}' stroke='#333'/>",
        f"<line x1='{left}' y1='{top}' x2='{left}' y2='{top+ph}' stroke='#333'/>",
        f"<text x='10' y='{top+10}' font-size='11'>{_fmt_bytes(max_y)}</text>",
        f"<text x='10' y='{top+ph}' font-size='11'>0 B</text>",
        f"<text x='{left}' y='{H-18}' font-size='11'>time (relative to first event; span {_fmt_bytes(tmax-tmin) if False else ((tmax-tmin)/1e9):.1f} s)</text>",
    ]
    for idx, rk in enumerate(ranks):
        pts = series[rk]
        poly = []
        for ts, val in pts:
            x = left + (ts - tmin) / (tmax - tmin) * pw
            y = top + ph - (val / max_y) * ph
            poly.append(f"{x:.1f},{y:.1f}")
        color = colors[idx % len(colors)]
        if poly:
            parts.append(f"<polyline fill='none' stroke='{color}' stroke-width='1.6' points='{' '.join(poly)}'/>")
        parts.append(f"<text x='{left+10+idx*100}' y='{top+16}' font-size='11' fill='{color}'>rank {rk}</text>")
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def _coverage_rows(raw: dict, paired: dict, run_context: dict, analysis: dict) -> list[dict]:
    rows = []
    processes = paired.get("processes") or []
    rank_info = (run_context or {}).get("rank_info") or {}
    pid_to_rank = {info.get("pid"): r for r, info in rank_info.items()}
    tp = ((run_context.get("manifest") or {}).get("params") or {}).get("tp")
    expected_ranks = sorted(set(rank_info) | set(range(int(tp or 0))))
    worker_procs = {}
    for p in processes:
        if p.get("is_tp_worker") and p.get("tp_rank") is not None:
            worker_procs.setdefault(int(p["tp_rank"]), []).append(p)
    for rank in expected_ranks:
        procs = worker_procs.get(rank) or []
        ok = bool(procs) and rank in rank_info and all(p.get("enable_ok") and p.get("allocation_count") for p in procs)
        ok = ok and any(r["rank"] == rank and r["snapshot_wall_ns"] for r in analysis["reconciliation"])
        finalized = all(p.get("finalized") for p in procs) if procs else False
        dropped = sum(int(p.get("dropped_records") or 0) for p in procs)
        rows.append(
            {
                "check": f"rank_{rank}_worker_captured",
                "status": "PASS" if ok and finalized and dropped == 0 else ("PARTIAL" if ok else "FAIL"),
                "rank": rank,
                "pid": procs[0]["pid"] if procs else "",
                "detail": f"collector_started={ok} finalized={finalized} dropped_records={dropped} allocations={sum(p.get('allocation_count', 0) for p in procs)} pids={[p['pid'] for p in procs]}",
            }
        )
    # all processes dropped
    total_dropped = sum(int(p.get("dropped_records") or 0) for p in processes if p.get("finalized"))
    unfinalized = [p["pid"] for p in processes if not p.get("finalized")]
    rows.append(
        {
            "check": "cupti_dropped_records_reported",
            "status": "PASS" if processes and not total_dropped and all(p.get("finalized") for p in processes) else "PARTIAL",
            "rank": "",
            "pid": "",
            "detail": f"total_dropped_records={total_dropped} finalized_processes={sum(1 for p in processes if p.get('finalized'))}/{len(processes)} unfinalized={unfinalized}",
        }
    )
    # source library captured
    src_known = sum(1 for a in analysis["allocations"] if a.get("source_library"))
    rows.append(
        {
            "check": "allocation_source_tracking",
            "status": "PASS" if src_known > 0 else "PARTIAL",
            "rank": "",
            "pid": "",
            "detail": f"allocations_with_source_library={src_known}/{len(analysis['allocations'])}",
        }
    )
    # stack captured (DEVICE_STATIC/HOST_PINNED activity records come from module loading/pinned
    # mappings and carry no per-allocation API callback; all dynamic GPU allocations must have stacks)
    stack_eligible = [
        a for a in analysis["allocations"]
        if a.get("memory_kind_name") not in ("device_static", "host_pinned", "host_pageable")
    ]
    stack_known = sum(1 for a in stack_eligible if a.get("native_call_stack"))
    exempt = len(analysis["allocations"]) - len(stack_eligible)
    rows.append(
        {
            "check": "native_call_stack_captured",
            "status": "PASS" if stack_known == len(stack_eligible) else "PARTIAL",
            "rank": "",
            "pid": "",
            "detail": f"dynamic_allocations_with_stack={stack_known}/{len(stack_eligible)}; static_or_host_pinned_without_callback_stack={exempt}",
        }
    )
    # torch double-count check on ready/request_end reconciliation rows
    for row in analysis.get("reconciliation") or []:
        if row.get("checkpoint") == "post_exit":
            continue
        overlap = row.get("torch_overlap_active_bytes", 0)
        R = row.get("R_bytes", 0)
        unknown = row.get("direct_unknown_native_bytes", 0)
        rows.append(
            {
                "check": f"torch_vs_cupti_no_double_count_rank_{row['rank']}_{row['checkpoint']}",
                "status": "PASS" if overlap == R and row["snapshot_wall_ns"] else "PARTIAL",
                "rank": row["rank"],
                "pid": "",
                "detail": f"native_allocations_overlapping_torch_segments={_fmt_bytes(overlap)} R={_fmt_bytes(R)} excluded_from_X_direct=True",
            }
        )
        rows.append(
            {
                "check": f"remaining_residual_rank_{row['rank']}_{row['checkpoint']}",
                "status": "PASS" if row.get("within_threshold") else "PARTIAL",
                "rank": row["rank"],
                "pid": "",
                "detail": f"E_new={_fmt_bytes(row.get('E_new_bytes'))} threshold={_fmt_bytes(row.get('threshold_bytes'))} direct_coverage={row.get('direct_coverage')} remaining_unknown_ratio={row.get('remaining_unknown_ratio')} direct_unknown_native={_fmt_bytes(unknown)}",
            }
        )
    # vmm / ipc summary
    vmm_summary = (analysis.get("vmm_summary") or {})
    rows.append(
        {
            "check": "vmm_ipc_ledger",
            "status": "PASS",
            "rank": "",
            "pid": "",
            "detail": json.dumps(vmm_summary),
        }
    )
    return rows


def build_per_run_report(
    *,
    run_id: str,
    run_dir: str | None,
    model: str,
    tp: int,
    gpus: list,
    analysis: dict,
    paired: dict,
    raw: dict,
    run_meta: dict | None = None,
) -> str:
    run_meta = run_meta or {}
    lines = []
    lines.append(f"# Native CUDA memory attribution report — {run_id}")
    lines.append("")
    lines.append(f"- model: `{model}`")
    lines.append(f"- TP={tp}  gpus={gpus}  run_dir=`{run_dir}`")
    lines.append(f"- collector: C++ CUPTI MEMORY2/MEMORY_POOL/DRIVER/RUNTIME/CONTEXT/EXTERNAL_CORRELATION, allocation source tracking, CUDA Driver/Runtime callbacks, Resource callbacks, CUDA VMM/IPC, cuBLAS hooks")
    lines.append("- formula: `E_new = T - F - D - R - X_direct - X_diff`; negative residual is preserved; Torch-overlapping native allocations are excluded from `X_direct` because they are already in `R`.")
    lines.append("")
    # Collector coverage
    lines.append("## 1. Collector coverage and dropped records")
    lines.append("")
    lines.append("| rank | pid | finalized | dropped | memory records | api records total/written | activity records | flush |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for p in paired.get("processes") or []:
        if not p.get("is_tp_worker"):
            continue
        lines.append(
            f"| {p.get('tp_rank')} | {p.get('pid')} | {p.get('finalized')} | {p.get('dropped_records')} | {p.get('memory_records')} | {p.get('api_records_total')}/{p.get('api_records_written')} | {p.get('activity_records')} | {p.get('flush_result')} |"
        )
    non_workers = [p for p in (paired.get("processes") or []) if not p.get("is_tp_worker")]
    if non_workers:
        lines.append("")
        lines.append(f"Non-worker processes captured (launcher/tokenizer/etc.): {[(p.get('pid'), p.get('process_name'), p.get('allocation_count')) for p in non_workers]}")
    lines.append("")
    # Reconciliation table
    lines.append("## 2. Per-GPU reconciliation")
    lines.append("")
    lines.append("| rank | GPU | checkpoint | T | F | D | R | X_direct | X_diff | E_new | E_new/(T-F) | E_new/non_idle | direct cov | diff cov | direct unknown native |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for r in analysis.get("reconciliation") or []:
        if r.get("checkpoint") == "post_exit":
            continue
        lines.append(
            "| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
                r.get("rank"), r.get("gpu_index"), r.get("checkpoint"),
                _fmt_bytes(r.get("T_bytes")), _fmt_bytes(r.get("F_median_bytes")),
                _fmt_bytes(r.get("D_bytes")), _fmt_bytes(r.get("R_bytes")),
                _fmt_bytes(r.get("X_direct_bytes")), _fmt_bytes(r.get("X_diff_bytes")),
                _fmt_bytes(r.get("E_new_bytes")),
                f"{(r.get('E_new_over_T_minus_F') or 0):.4f}",
                f"{(r.get('E_new_over_non_idle') or 0):.4f}",
                f"{(r.get('direct_coverage') or 0):.4f}",
                f"{(r.get('differential_coverage') or 0):.4f}",
                _fmt_bytes(r.get("direct_unknown_native_bytes")),
            )
        )
    lines.append("")
    # External breakdown per checkpoint
    lines.append("## 3. External attribution breakdown (direct, per rank/checkpoint)")
    lines.append("")
    lines.append("A zero means no directly attributed bytes. Differential estimates and signed unknowns appear separately.")
    direct_names = [key for key in native_attr.COMPONENT_ORDER if key != "remaining_unknown"]
    lines.append("")
    lines.append("| rank | checkpoint | " + " | ".join(direct_names) + " | direct unknown |")
    lines.append("| --- | --- | " + " | ".join("---" for _ in direct_names) + " | --- |")
    for r in analysis.get("reconciliation") or []:
        if r.get("checkpoint") == "post_exit":
            continue
        vals = [_fmt_bytes(r.get(f"ext_{c}_bytes", 0)) if r.get(f"ext_{c}_bytes", 0) else "0" for c in direct_names]
        lines.append(f"| {r.get('rank')} | {r.get('checkpoint')} | " + " | ".join(vals) + f" | {_fmt_bytes(r.get('direct_unknown_native_bytes'))} |")
    lines.append("")
    lines += ["### Differential and remaining memory", "",
              "| Rank | Checkpoint | Context (C) | Collector (C) | Signed residual (U) |",
              "|---|---|---:|---:|---:|"]
    for r in analysis["reconciliation"]:
        if r["checkpoint"] != "post_exit":
            context = _fmt_bytes(r.get("diff_cuda_context_bytes")) or "unmeasured"
            collector = _fmt_bytes(r.get("diff_collector_instrumentation_bytes")) or "unmeasured"
            lines.append(f"| {r['rank']} | {r['checkpoint']} | {context} | {collector} | {_fmt_bytes(r['E_new_bytes'])} |")
    lines.append("")
    lines.append("## 4. Torch purpose × pool (existing profiler, already inside R)")
    lines.append("")
    lines.append("| rank | checkpoint | weights | kv_cache | workspace | static_io/shared | persistent_buffer | unknown_torch | inactive_free | graph_private pool |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for r in analysis.get("reconciliation") or []:
        if r.get("checkpoint") == "post_exit":
            continue
        t = lambda k: r.get(f"torch_{k}_bytes", 0)
        lines.append(
            f"| {r.get('rank')} | {r.get('checkpoint')} | {_fmt_bytes(t('weights'))} | {_fmt_bytes(t('kv_cache'))} | {_fmt_bytes(t('workspace'))} | {_fmt_bytes(t('static_io')+t('shared(logits+static_io)'))} | {_fmt_bytes(t('persistent_buffer'))} | {_fmt_bytes(t('unknown_torch'))} | {_fmt_bytes(t('inactive_free'))} | {_fmt_bytes(t('graph_private'))} |"
        )
    lines.append("")
    # VMM/IPC
    vmm_summary = analysis.get("vmm_summary") or {}
    lines.append("## 5. VMM / IPC physical ledger")
    lines.append("")
    lines.append(f"- summary: `{json.dumps(vmm_summary)}`")
    lines.append("- VA reservations are never counted as physical memory; multiple mappings of one physical handle are counted once; imported handles linked by export handle are not double counted; unconfirmed cross-process imports are flagged with uncertainty.")
    lines.append("")
    # Graph / cublas / NCCL summaries
    lines.append("## 6. Component evidence summaries")
    lines.append("")
    lines.append("### NCCL")
    lines.append("")
    nccl = analysis.get("nccl") or []
    if nccl:
        lines.append("| kind | rank | bytes | api | source | scope | grade |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- |")
        for r in nccl[:60]:
            lines.append(f"| {r.get('record_kind')} | {r.get('rank')} | {_fmt_bytes(r.get('bytes'))} | {r.get('api')} | {r.get('source_library')} | {r.get('semantic_scope')} | {r.get('evidence_grade')} |")
    else:
        lines.append("- No direct NCCL allocations observed in this capture.")
    lines.append("")
    lines.append("### cuBLAS / cuBLASLt")
    lines.append("")
    cublas = analysis.get("cublas") or []
    if cublas:
        lines.append("| kind | rank | api | bytes | workspace ptr | workspace source | source library | grade |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
        for r in cublas[:60]:
            lines.append(f"| {r.get('record_kind')} | {r.get('rank')} | {r.get('api')} | {_fmt_bytes(r.get('bytes'))} | {r.get('workspace_ptr')} | {r.get('workspace_source')} | {r.get('source_library')} | {r.get('evidence_grade')} |")
    else:
        lines.append("- No cuBLAS/cuBLASLt activity observed in this capture.")
    lines.append("")
    lines.append("### CUDA Graph")
    lines.append("")
    graph = analysis.get("graph") or []
    if graph:
        lines.append("| rank | checkpoint | category | bytes | grade | measurement | detail |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- |")
        for r in graph[:80]:
            lines.append(f"| {r.get('rank')} | {r.get('checkpoint')} | {r.get('category')} | {_fmt_bytes(r.get('bytes'))} | {r.get('evidence_grade')} | {r.get('measurement')} | {r.get('detail')} |")
    else:
        lines.append("- No graph rows.")
    lines.append("")
    # Unknown allocations
    lines.append("## 7. Unknown allocations and residual")
    lines.append("")
    unknown = analysis.get("unknown") or []
    lines.append(f"- unknown rows: {len(unknown)}")
    top_unknown = sorted([u for u in unknown if u.get("category") == "direct_native_unclassified"], key=lambda x: -int(x.get("size_bytes") or 0))[:20]
    if top_unknown:
        lines.append("| rank | checkpoint | address | bytes | source | api | scope | grade | stack |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for u in top_unknown:
            lines.append(f"| {u.get('rank')} | {u.get('checkpoint')} | {u.get('address')} | {_fmt_bytes(u.get('size_bytes'))} | {u.get('source_library')} | {u.get('allocation_api')} | {u.get('semantic_scope')} | {u.get('evidence_grade')} | {(u.get('stack') or '')[:120]} |")
    for r in analysis.get("reconciliation") or []:
        if r.get("checkpoint") == "post_exit":
            continue
        lines.append(f"- rank {r['rank']} {r['checkpoint']}: remaining signed residual E_new = {_fmt_bytes(r.get('E_new_bytes'))}; `E_new/(T-F)`={r.get('E_new_over_T_minus_F')}; direct unknown native = {_fmt_bytes(r.get('direct_unknown_native_bytes'))}")
    lines.append("")
    # Allocation sources top
    lines.append("## 8. Allocation sources (top by total requested bytes)")
    lines.append("")
    src_rows = analysis.get("allocation_sources") or []
    if src_rows:
        lines.append("| source library | count | total requested | peak live | unfreed at exit | apis | scopes |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- |")
        for r in src_rows[:25]:
            lines.append(f"| {r.get('source_library')} | {r.get('allocation_count')} | {_fmt_bytes(r.get('total_requested_bytes'))} | {_fmt_bytes(r.get('peak_live_bytes'))} | {_fmt_bytes(r.get('unfreed_bytes_at_end'))} | {r.get('apis')} | {r.get('scopes')} |")
    lines.append("")
    lines.append("## 9. Files")
    lines.append("")
    for f in NATIVE_OUTPUT_FILES:
        lines.append(f"- `{f}`")
    lines.append("")
    return "\n".join(lines)


def emit_native_outputs(
    *,
    run_dir: str | os.PathLike | None,
    tables_dir=None,
    out_dir: str | os.PathLike,
    run_id: str,
    model: str,
    tp: int,
    gpus: list,
    raw_dir: str | os.PathLike | None = None,
    differential: dict | None = None,
    context_baseline_rows: list[dict] | None = None,
    run_meta: dict | None = None,
) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    run_context = native_parse.load_run_context(run_dir, tables_dir)
    if raw_dir is None:
        if run_dir:
            raw_dir = Path(run_dir) / "native" / "raw"
            if not raw_dir.exists():
                raw_dir = Path(run_dir) / "native_raw"
        else:
            raw_dir = out / "raw"
    raw = native_parse.read_raw_dir(raw_dir)
    api_events, _ = native_parse.collect_api_events(raw)
    paired = native_parse.pair_allocations(raw, api_events, run_context)
    vmm_result = vmm_mod.build_vmm_and_ipc(
        raw, api_events, paired["allocations"], raw["memory_pool"], run_context
    )
    analysis = native_attr.build_attribution(
        run_context, raw, paired, api_events, vmm_result, differential
    )
    analysis["vmm_summary"] = vmm_result.get("summary")
    # allocation sources
    src_rows = native_parse.summarize_sources(analysis["allocations"], paired["processes"])
    src_comp = defaultdict(set)
    for a in analysis["allocations"]:
        key = a.get("source_library") or ("unknown_stack:" + ",".join((a.get("stack_modules") or [])[:1]))
        if a.get("component"):
            src_comp[key].add(a["component"])
    for r in src_rows:
        r["components"] = ";".join(sorted(src_comp.get(r["source_library"], set())))
    analysis["allocation_sources"] = src_rows

    # Write outputs
    alloc_rows = build_allocation_output_rows(analysis["allocations"])
    _write_jsonl(out / "native_allocations.jsonl", alloc_rows)
    trace = native_parse.build_native_api_trace(raw, analysis["allocations"], run_context)
    _write_jsonl(out / "native_api_trace.jsonl", trace)
    _write_csv(
        out / "allocation_sources.csv",
        src_rows,
        fields=["source_library", "allocation_count", "total_requested_bytes", "peak_live_bytes", "unfreed_bytes_at_end", "apis", "scopes", "components", "largest_sample"],
    )
    ledger_rows = [{k: v for k, v in r.items() if not str(k).startswith("_")} for r in analysis["ledger"]]
    _write_csv(out / "vmm_physical_ledger.csv", ledger_rows, vmm_mod.LEDGER_FIELDS)
    _write_csv(out / "ipc_mapping.csv", analysis["ipc"], vmm_mod.IPC_FIELDS)
    _write_csv(
        out / "nccl_memory.csv",
        analysis["nccl"],
        fields=["record_kind", "rank", "gpu_uuid", "pid", "allocation_id", "address", "bytes", "api", "source_library", "semantic_scope", "evidence_grade", "evidence_basis", "allocated_epoch_ns", "freed_epoch_ns", "lifetime_class", "native_call_stack"],
    )
    _write_csv(
        out / "cublas_memory.csv",
        analysis["cublas"],
        fields=["record_kind", "rank", "gpu_uuid", "pid", "allocation_id", "address", "bytes", "api", "source_library", "hook_api", "handle", "workspace_ptr", "workspace_size", "workspace_source", "semantic_scope", "evidence_grade", "evidence_basis", "native_call_stack"],
    )
    _write_csv(
        out / "graph_memory.csv",
        analysis["graph"],
        fields=["rank", "checkpoint", "gpu_uuid", "category", "bytes", "evidence_grade", "measurement", "detail"],
    )
    _write_csv(
        out / "attribution_evidence.csv",
        analysis["evidence"],
        fields=["rank", "gpu_uuid", "checkpoint", "component", "component_label", "bytes", "allocation_count", "evidence_grade", "measurement_method", "source_libraries", "allocation_apis", "semantic_scopes", "samples", "limitations"],
    )
    recon_fields = []
    seen_rf = set()
    for r in analysis["reconciliation"]:
        for k in r.keys():
            if k not in seen_rf:
                seen_rf.add(k)
                recon_fields.append(k)
    if not recon_fields:
        recon_fields = ["rank", "gpu_index", "uuid", "checkpoint", "T_bytes", "F_median_bytes", "D_bytes", "R_bytes", "X_direct_bytes", "X_diff_bytes", "E_new_bytes", "threshold_bytes", "within_threshold"]
    _write_csv(out / "full_reconciliation.csv", analysis["reconciliation"], fields=recon_fields)
    _write_csv(
        out / "unknown_allocations.csv",
        analysis["unknown"],
        fields=["rank", "gpu_uuid", "checkpoint", "category", "allocation_id", "pid", "address", "size_bytes", "component", "source_library", "allocation_api", "semantic_scope", "evidence_grade", "stack", "reason"],
    )
    _write_csv(
        out / "breakdown.csv",
        analysis["breakdown"],
        fields=["rank", "gpu_uuid", "checkpoint", "dimension", "component", "owner", "allocator", "purpose", "pool", "bytes", "evidence_grade", "source", "detail"],
    )
    cov_rows = _coverage_rows(raw, paired, run_context, analysis)
    _write_csv(out / "collector_coverage.csv", cov_rows)
    if context_baseline_rows is None:
        context_baseline_rows = [
            {"rank": r["rank"], "gpu_uuid": r["uuid"], "checkpoint": r["checkpoint"],
             "context_overhead_bytes": r.get("diff_cuda_context_bytes"),
             "collector_bytes": r.get("diff_collector_instrumentation_bytes"),
             "method": "controlled differential (C)"}
            for r in analysis["reconciliation"] if r.get("diff_cuda_context_bytes") is not None
        ]
    if context_baseline_rows:
        _write_csv(out / "context_baseline.csv", context_baseline_rows)
    else:
        _write_csv(
            out / "context_baseline.csv",
            [],
            fields=["experiment", "method", "rank", "gpu_uuid", "baseline_bytes", "after_context_bytes", "after_stream_event_bytes", "post_exit_bytes", "context_overhead_bytes", "notes"],
        )
    timeline = build_timeline_rows(analysis["allocations"])
    _write_csv(out / "allocation_timeline.csv", timeline)
    write_timeline_svg(out / "allocation_timeline.svg", timeline, title=f"Native physical allocation timeline — TP{tp} ({run_id})")
    report_md = build_per_run_report(
        run_id=run_id,
        run_dir=str(run_dir) if run_dir else None,
        model=model,
        tp=tp,
        gpus=gpus,
        analysis=analysis,
        paired=paired,
        raw=raw,
        run_meta=run_meta,
    )
    from sgmem.native.summary import overview
    extra = overview(out, analysis, run_context, raw)
    before, marker, charts = extra.partition("## Complete GPU memory breakdown")
    if marker:
        from sgmem import visuals
        visuals.publish(out, marker + charts, model, tp)
        report_md = report_md.replace("## 1. Collector coverage", marker + charts + "\n## 1. Collector coverage", 1)
    report_md += "\n" + before + "\n"
    (out / "report.md").write_text(report_md, encoding="utf-8")
    # machine-readable summary
    summary = {
        "run_id": run_id,
        "run_dir": str(Path(run_dir).resolve()) if run_dir else None,
        "model": model,
        "raw_dir": raw["raw_dir"],
        "out_dir": str(out.resolve()),
        "tp": tp,
        "gpus": gpus,
        "allocation_count": len(analysis["allocations"]),
        "processes": paired["processes"],
        "anomalies": paired["anomalies"],
        "vmm_summary": vmm_result.get("summary"),
        "totals": analysis["totals"],
        "reconciliation": analysis["reconciliation"],
        "coverage": cov_rows,
        "files": NATIVE_OUTPUT_FILES,
    }
    (out / "native_summary.json").write_text(json.dumps(_sanitize_jsonable(summary), indent=2, ensure_ascii=False), encoding="utf-8")
    return {
        "summary": summary,
        "analysis": analysis,
        "paired": paired,
        "raw": raw,
        "vmm_result": vmm_result,
        "api_events": api_events,
    }


# Imported late to avoid circular import ordering.
from sgmem.native import vmm as vmm_mod  # noqa: E402


def _cli_main(argv=None) -> int:
    import argparse

    p = argparse.ArgumentParser(prog="python -m sgmem.native.report", description="Offline native CUDA attribution report builder")
    p.add_argument("--run-dir", required=True, help="existing sgmem run directory")
    p.add_argument("--out", default=None, help="output directory (default: <run-dir>/native)")
    p.add_argument("--raw-dir", default=None, help="native raw directory (default: <run-dir>/native/raw)")
    p.add_argument("--differential", default=None, help="optional differential_attribution.json")
    p.add_argument("--model", default=None)
    p.add_argument("--tp", type=int, default=None)
    p.add_argument("--gpus", default=None, help="comma separated physical gpu indices")
    p.add_argument("--run-id", default=None)
    args = p.parse_args(argv)
    run_dir = Path(args.run_dir).resolve()
    manifest = {}
    try:
        manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    except Exception:
        pass
    params = manifest.get("params") or {}
    model_info = manifest.get("model") or {}
    model = args.model or model_info.get("used_path") or ""
    tp = args.tp if args.tp is not None else int(params.get("tp") or 1)
    gpus = [int(x) for x in args.gpus.split(",") if x.strip()] if args.gpus else (params.get("gpus") or list(range(tp)))
    raw_dir = args.raw_dir or str(run_dir / "native" / "raw")
    out_dir = args.out or str(run_dir / "native")
    differential = None
    if args.differential:
        differential = json.loads(Path(args.differential).read_text(encoding="utf-8"))
    res = emit_native_outputs(
        run_dir=run_dir,
        out_dir=out_dir,
        run_id=args.run_id or manifest.get("run_id") or run_dir.name,
        model=model,
        tp=tp,
        gpus=gpus,
        raw_dir=raw_dir,
        differential=differential,
    )
    print(json.dumps({
        "out_dir": str(Path(out_dir).resolve()),
        "report": str(Path(out_dir).resolve() / "report.md"),
        "allocations": res["summary"]["allocation_count"],
        "reconciliation": res["summary"]["reconciliation"],
        "coverage": {r.get("status"): sum(1 for x in res["summary"]["coverage"] if x.get("status") == r.get("status")) for r in res["summary"]["coverage"]},
    }, indent=2, default=str))
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(_cli_main())
