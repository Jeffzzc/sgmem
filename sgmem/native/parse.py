"""Parse native CUPTI raw logs and pair allocation/free events.

The native collector spools raw JSONL per process.  This module performs the
offline pairing that does not need CUDA or torch:

  * pair MEMORY2 allocation/release records into allocation lifetimes;
  * resolve API name/result/stack from CUPTI callback + activity records;
  * attribute GPU UUID / TP rank / semantic scope / source library;
  * expose API callback events for the VMM/IPC ledger and API trace.

No CUDA libraries are imported here.
"""

from __future__ import annotations

import csv
import glob
import json
import os
from collections import Counter, defaultdict
from pathlib import Path


def _load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    try:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                if isinstance(obj, dict):
                    rows.append(obj)
    except FileNotFoundError:
        return []
    return rows


def _load_json(path: Path, default=None):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def _read_csv(path: Path) -> list[dict]:
    try:
        with open(path, "r", encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))
    except Exception:
        return []


def load_run_context(run_dir: str | os.PathLike | None, tables_dir=None) -> dict:
    """Load existing sgmem run artifacts if present."""
    ctx = {
        "run_dir": str(Path(run_dir).resolve()) if run_dir else None,
        "manifest": {},
        "rank_info": {},
        "rank_by_pid": {},
        "snapshots": {},
        "reconciliation": [],
        "breakdown_rows": [],
        "nvml_gpus": [],
    }
    if not run_dir:
        return ctx
    rd = Path(run_dir)
    ctx["manifest"] = _load_json(rd / "manifest.json", {}) or {}
    for path in sorted(rd.glob("rank*.proc.json")):
        data = _load_json(path, {}) or {}
        try:
            rank = int(data.get("rank", data.get("tp_rank", -1)))
        except Exception:
            continue
        if rank < 0:
            continue
        pid = data.get("pid")
        info = {
            "rank": rank,
            "pid": int(pid) if pid is not None else None,
            "uuid": data.get("uuid"),
            "gpu_index": data.get("physical_gpu_index", data.get("gpu_index")),
            "local_gpu_id": data.get("local_gpu_id"),
            "device_name": data.get("device_name"),
            "cuda_visible_devices": data.get("cuda_visible_devices"),
        }
        ctx["rank_info"][rank] = info
        if pid is not None:
            ctx["rank_by_pid"][int(pid)] = info
    for rank in ctx["rank_info"]:
        for kind in ("ready", "request_end", "pre_capture", "post_capture"):
            path = rd / f"rank{rank}_snapshot_{kind}.json"
            if path.exists():
                ctx["snapshots"][(rank, kind)] = _load_json(path, {}) or {}
    tables = Path(tables_dir) if tables_dir else rd
    ctx["reconciliation"] = _read_csv(tables / "reconciliation.csv")
    ctx["breakdown_rows"] = _read_csv(tables / "breakdown.csv")
    ctx["custom_buffers"] = {}
    for (rank, _), snap in ctx["snapshots"].items():
        for group in (snap.get("communication") or {}).get("groups", []):
            for tensor in group.get("visible_tensors", []):
                key = (ctx["rank_info"][rank]["pid"], tensor["storage_ptr"])
                ctx["custom_buffers"].setdefault(key, []).append((snap["wall_ns"], tensor["attr"]))
    for rank in ctx["rank_info"]:
        for ev in _load_jsonl(rd / f"rank{rank}_events.jsonl"):
            if ev.get("name") != "custom_allreduce_init_end":
                continue
            for name, ptr in ev["detail"].get("local_storage", {}).items():
                if ptr:
                    key = (ev["pid"], int(ptr))
                    ctx["custom_buffers"].setdefault(key, []).append((ev["wall_ns"], name))
    nvml_meta = _load_json(rd / "nvml_meta.json", {}) or {}
    ctx["nvml_gpus"] = nvml_meta.get("gpus") or []
    ctx["nvml_meta"] = nvml_meta
    return ctx


def _normalize_source(path: str) -> tuple[str, str]:
    if not path:
        return "", ""
    return os.path.basename(path), path


MEMORY_KIND_NAMES = {
    0: "unknown",
    1: "host_pageable",
    2: "host_pinned",
    3: "device",
    4: "device_array",
    5: "managed",
    6: "device_static",
    7: "managed_static",
}


def memory_kind_name(kind) -> str:
    try:
        return MEMORY_KIND_NAMES.get(int(kind), f"kind_{kind}")
    except Exception:
        return "unknown"


def is_gpu_memory_kind(kind) -> bool:
    try:
        k = int(kind)
    except Exception:
        return False
    return k in (3, 4, 5, 6, 7)


def _stack_modules(stack: list) -> list[str]:
    out = []
    for frame in stack or []:
        if not isinstance(frame, str):
            continue
        mod = frame.split("+0x")[0] if "+0x" in frame else frame
        out.append(os.path.basename(mod))
    return out


def read_raw_dir(raw_dir: str | os.PathLike) -> dict:
    rd = Path(raw_dir)
    files = sorted(glob.glob(str(rd / "native_*.jsonl")))
    raw = {
        "raw_dir": str(rd.resolve()) if rd.exists() else str(rd),
        "files": [str(Path(f).resolve()) for f in files],
        "rows": [],
        "by_pid": defaultdict(list),
        "meta": {},
        "enable": {},
        "stop": {},
        "scopes": defaultdict(list),
        "memory2": [],
        "memory_pool": [],
        "api_activity": [],
        "api_callback": [],
        "resource_events": [],
        "cublas_hooks": [],
        "context_events": [],
        "external_correlation": [],
        "parse_errors": 0,
    }
    for f in files:
        rows = _load_jsonl(Path(f))
        for row in rows:
            raw["rows"].append(row)
            pid = row.get("pid")
            if pid is not None:
                raw["by_pid"][int(pid)].append(row)
            kind = row.get("kind")
            if kind == "collector_meta":
                raw["meta"][int(row.get("pid", 0))] = row
            elif kind == "collector_enable":
                raw["enable"][int(row.get("pid", 0))] = row
            elif kind == "collector_stop":
                raw["stop"][int(row.get("pid", 0))] = row
            elif kind == "scope":
                raw["scopes"][int(row.get("pid", 0))].append(row)
            elif kind == "api_callback":
                raw["api_callback"].append(row)
            elif kind == "resource_event":
                raw["resource_events"].append(row)
            elif kind == "cublas_hook":
                raw["cublas_hooks"].append(row)
            elif kind == "activity":
                act = row.get("activity")
                if act == "memory2":
                    raw["memory2"].append(row)
                elif act == "memory_pool":
                    raw["memory_pool"].append(row)
                elif act == "api_activity":
                    raw["api_activity"].append(row)
                elif act == "context":
                    raw["context_events"].append(row)
                elif act == "external_correlation":
                    raw["external_correlation"].append(row)
    for pid in raw["scopes"]:
        raw["scopes"][pid].sort(key=lambda r: r.get("wall_ns") or 0)
    return raw


def _scope_for_time(raw: dict, pid: int, epoch_ns: int | None, raw_scope: str | None,
                    run_context: dict | None) -> str:
    # CUPTI activity records are processed asynchronously; current_scope at
    # processing time is not the allocation-time scope.  Prefer the scope
    # timeline when it exists; only fall back to raw_scope if no marker covers.
    timeline = raw["scopes"].get(pid) or []
    best = None
    if epoch_ns:
        for ev in timeline:
            if int(ev.get("wall_ns") or 0) <= int(epoch_ns):
                best = ev.get("scope")
            else:
                break
    if best:
        return str(best)
    generic = {None, "", "unscoped", "collector_constructed"}
    if raw_scope not in generic:
        return str(raw_scope)
    if timeline:
        if run_context and run_context.get("run_dir"):
            return "startup_pre_scheduler"
        return "pre_scope"
    if run_context and run_context.get("run_dir"):
        return "startup_pre_scheduler"
    return "pre_scope"


def collect_api_events(raw: dict) -> tuple[list[dict], dict]:
    """Pair driver/runtime API callback enter/exit records.

    Returns (api_events, maps) where maps contains correlation lookups used for
    enrichment of allocations and VMM ledger construction.
    """
    grouped: dict[tuple, dict] = {}
    for row in raw["api_callback"]:
        pid = int(row.get("pid") or 0)
        domain = row.get("domain") or "driver"
        corr = row.get("correlation_id")
        if corr is None:
            continue
        key = (pid, domain, int(corr))
        ent = grouped.setdefault(key, {"pid": pid, "domain": domain, "correlation_id": int(corr)})
        site = row.get("site")
        if site == "enter":
            ent.setdefault("enter", row)
            ent.setdefault("wall_enter_ns", row.get("wall_ns"))
            ent.setdefault("mono_enter_ns", row.get("mono_ns"))
            ent["api"] = row.get("api")
            ent["cbid"] = row.get("cbid")
            ent["stack"] = row.get("native_call_stack") or []
            ent["scope"] = row.get("semantic_scope") or ""
            ent["tid"] = row.get("tid")
            ent["tp_rank_raw"] = row.get("tp_rank")
            ent["context_uid"] = row.get("context_uid")
            ent["context_ptr"] = row.get("context_ptr")
            ent.setdefault("params", {}).update(row.get("params") or {})
        elif site == "exit":
            ent["exit"] = row
            ent.setdefault("wall_exit_ns", row.get("wall_ns"))
            ent.setdefault("mono_exit_ns", row.get("mono_ns"))
            ent["api"] = row.get("api") or ent.get("api")
            ent["cbid"] = row.get("cbid", ent.get("cbid"))
            ent["result"] = row.get("result")
            ent.setdefault("params", {}).update(row.get("params") or {})
            if row.get("native_call_stack"):
                ent["stack"] = row.get("native_call_stack")
            if row.get("semantic_scope"):
                ent["scope"] = row.get("semantic_scope")
            if row.get("tid") is not None:
                ent["tid"] = row.get("tid")
            ent["tp_rank_raw"] = row.get("tp_rank", ent.get("tp_rank_raw"))
            ent["context_uid"] = row.get("context_uid", ent.get("context_uid"))
            ent["context_ptr"] = row.get("context_ptr", ent.get("context_ptr"))
    events = []
    for key, ent in grouped.items():
        # ignore enter-only/exit-only malformed? keep with available data
        params = ent.get("params") or {}
        events.append(
            {
                "pid": ent["pid"],
                "domain": ent["domain"],
                "correlation_id": ent["correlation_id"],
                "api": ent.get("api"),
                "cbid": ent.get("cbid"),
                "result": ent.get("result"),
                "params": params,
                "stack": ent.get("stack") or [],
                "scope": ent.get("scope") or "",
                "tid": ent.get("tid"),
                "tp_rank_raw": ent.get("tp_rank_raw"),
                "context_uid": ent.get("context_uid"),
                "context_ptr": ent.get("context_ptr"),
                "wall_ns": ent.get("wall_enter_ns") or ent.get("wall_exit_ns"),
                "wall_enter_ns": ent.get("wall_enter_ns"),
                "wall_exit_ns": ent.get("wall_exit_ns"),
                "mono_enter_ns": ent.get("mono_enter_ns"),
                "mono_exit_ns": ent.get("mono_exit_ns"),
                "has_enter": "enter" in ent,
                "has_exit": "exit" in ent,
            }
        )
    events.sort(key=lambda e: (e.get("wall_ns") or 0, e["pid"], e["correlation_id"]))
    return events, grouped


def _api_lookup_for_corr(pid: int, corr: int | None, domain: str | None,
                          grouped: dict, api_activity: dict) -> dict:
    if corr is None:
        return {}
    domains = [domain] if domain else ["runtime", "driver"]
    for dom in domains:
        key = (pid, dom, int(corr))
        if key in grouped:
            ent = grouped[key]
            out = {
                "api": ent.get("api"),
                "domain": dom,
                "result": ent.get("result"),
                "stack": ent.get("stack") or [],
                "tid": ent.get("tid"),
                "scope": ent.get("scope"),
                "context_uid": ent.get("context_uid"),
                "params": ent.get("params") or {},
                "wall_ns": ent.get("wall_enter_ns") or ent.get("wall_exit_ns"),
                "source": "api_callback",
            }
            # fill missing api/result/stack/tid from activity map
            act = api_activity.get((pid, dom, int(corr)))
            if act:
                out["api"] = out.get("api") or act.get("api")
                if out.get("result") is None:
                    out["result"] = act.get("return_value")
                if not out.get("stack"):
                    out["stack"] = []
                if not out.get("tid"):
                    out["tid"] = act.get("tid")
            return out
        act = api_activity.get((pid, dom, int(corr)))
        if act:
            return {
                "api": act.get("api"),
                "domain": dom,
                "result": act.get("return_value"),
                "stack": [],
                "tid": act.get("tid"),
                "scope": None,
                "context_uid": None,
                "params": {},
                "wall_ns": act.get("epoch_est_ns") or act.get("start_ns"),
                "source": "api_activity",
            }
    return {}


def pair_allocations(raw: dict, api_events: list[dict], run_context: dict | None = None) -> dict:
    """Pair MEMORY2 allocations/releases and enrich allocation records."""
    run_context = run_context or {}
    rank_by_pid = run_context.get("rank_by_pid") or {}
    rank_info = run_context.get("rank_info") or {}
    grouped, _ = collect_api_events(raw)

    api_activity: dict[tuple, dict] = {}
    for row in raw["api_activity"]:
        pid = int(row.get("pid") or 0)
        dom = row.get("domain") or "runtime"
        corr = row.get("correlation_id")
        if corr is None:
            continue
        api_activity[(pid, dom, int(corr))] = row

    # visible UUIDs from collector metadata (device id ordinal within process)
    visible_uuids: dict[int, list[str]] = {}
    for pid, meta in raw["meta"].items():
        raw_list = meta.get("gpu_uuids_env") or ""
        visible_uuids[pid] = [u.strip() for u in raw_list.split(",") if u.strip()]

    anomalies: list[dict] = []
    # Separate alloc/release records, sorted by timestamp per process.
    mem_rows = sorted(
        raw["memory2"],
        key=lambda r: (
            int(r.get("pid") or 0),
            int(r.get("timestamp_ns") or 0),
            int(r.get("address_u64") or 0),
            0 if r.get("operation") == "allocation" else 1,
        ),
    )
    live_by_pid_addr: dict[tuple, list[dict]] = defaultdict(list)
    allocations: list[dict] = []
    ipc_release_events: list[dict] = []
    seq_by_pid = defaultdict(int)
    gen_by_addr = defaultdict(int)

    def _resolve_scope(pid: int, raw_scope: str | None, epoch_ns: int | None) -> str:
        return _scope_for_time(raw, pid, epoch_ns, raw_scope, run_context)

    def _uuid_for(pid: int, device_id: int) -> tuple[str, str]:
        uuids = visible_uuids.get(pid) or []
        if 0 <= device_id < len(uuids):
            return uuids[device_id], "collector_visible_order"
        info = rank_by_pid.get(pid)
        if info and info.get("uuid"):
            return info["uuid"], "rank_proc_file"
        return "", "unknown"

    def _rank_for(pid: int, raw_rank) -> tuple[int | None, bool]:
        info = rank_by_pid.get(pid)
        if info is not None:
            return int(info["rank"]), True
        if raw_rank is not None and int(raw_rank) >= 0:
            return int(raw_rank), True
        return None, False

    for row in mem_rows:
        pid = int(row.get("pid") or 0)
        addr = int(row.get("address_u64") or 0)
        ctxid = row.get("context_id")
        if addr == 0:
            continue
        op = row.get("operation")
        if op == "allocation":
            seq_by_pid[pid] += 1
            gen_by_addr[(pid, ctxid, addr)] += 1
            alloc = {
                "allocation_id": f"p{pid}-a{seq_by_pid[pid]}",
                "generation": gen_by_addr[(pid, ctxid, addr)],
                "pid": pid,
                "tid": row.get("tid") or 0,
                "device_id": row.get("device_id"),
                "context_id": ctxid,
                "stream_id": row.get("stream_id"),
                "correlation_id": row.get("correlation_id"),
                "allocation_address": row.get("address"),
                "allocation_address_u64": addr,
                "allocation_size": int(row.get("bytes") or 0),
                "allocation_timestamp_ns": row.get("timestamp_ns"),
                "allocation_epoch_ns": row.get("epoch_est_ns")
                or (
                    int(row.get("timestamp_ns") or 0)
                    + int((raw["meta"].get(pid) or {}).get("calibration_offset_ns") or 0)
                    if row.get("timestamp_ns")
                    else None
                ),
                "allocation_api": row.get("allocation_api"),
                "allocation_result": row.get("allocation_result"),
                "allocation_correlation_id": row.get("correlation_id"),
                "source_library": "",
                "source_library_path": row.get("source") or "",
                "native_call_stack": row.get("native_call_stack") or [],
                "semantic_scope_raw": row.get("semantic_scope"),
                "semantic_scope": row.get("semantic_scope"),
                "allocation_result_raw": row.get("allocation_result"),
                "is_async": bool(row.get("is_async")),
                "memory_kind": row.get("memory_kind"),
                "memory_kind_name": memory_kind_name(row.get("memory_kind")),
                "is_gpu_memory": is_gpu_memory_kind(row.get("memory_kind")),
                "is_device_static": memory_kind_name(row.get("memory_kind")) == "device_static",
                "pool_type": row.get("pool_type"),
                "pool_address": row.get("pool_address"),
                "pool_release_threshold": row.get("pool_release_threshold"),
                "pool_size_or_pid": row.get("pool_size_or_pid"),
                "pool_utilized_size": row.get("pool_utilized_size"),
                "memory_name": row.get("name") or "",
                "pc": row.get("pc") or "",
                "free_timestamp_ns": None,
                "free_epoch_ns": None,
                "free_lifetime_ns": None,
                "free_api": None,
                "free_result": None,
                "free_correlation_id": None,
                "paired": False,
                "record_type": "memory2_allocation",
            }
            src_base, src_path = _normalize_source(alloc["source_library_path"])
            alloc["source_library"] = src_base
            alloc["source_library_path"] = src_path
            # API resolution for allocation
            api_info = _api_lookup_for_corr(pid, alloc["correlation_id"], None, grouped, api_activity)
            if not alloc.get("allocation_api") and api_info.get("api"):
                alloc["allocation_api"] = api_info.get("api")
            if alloc.get("allocation_result") is None and api_info.get("result") is not None:
                alloc["allocation_result"] = api_info.get("result")
            if not alloc.get("native_call_stack") and api_info.get("stack"):
                alloc["native_call_stack"] = api_info.get("stack") or []
            if not alloc.get("tid") and api_info.get("tid"):
                alloc["tid"] = api_info.get("tid")
            if api_info.get("scope") and (
                not alloc.get("semantic_scope")
                or alloc.get("semantic_scope") in ("collector_constructed", "unscoped")
            ):
                alloc["semantic_scope"] = api_info.get("scope")
            alloc["allocation_api_source"] = api_info.get("source")
            alloc["allocation_api_domain"] = api_info.get("domain")
            # semantic scope
            alloc["semantic_scope"] = _resolve_scope(
                pid, alloc.get("semantic_scope"), alloc.get("allocation_epoch_ns")
            )
            uuid_val, uuid_src = _uuid_for(pid, int(alloc.get("device_id") or 0))
            alloc["gpu_uuid"] = uuid_val
            alloc["gpu_uuid_source"] = uuid_src
            rank_val, is_worker = _rank_for(pid, (raw["meta"].get(pid) or {}).get("tp_rank"))
            alloc["tp_rank"] = rank_val
            alloc["is_tp_worker"] = is_worker
            live_by_pid_addr[(pid, ctxid, addr)].append(alloc)
            allocations.append(alloc)
        elif op == "release":
            candidates = live_by_pid_addr.get((pid, ctxid, addr)) or []
            if not candidates:
                # try ignoring context mismatch
                for key in list(live_by_pid_addr.keys()):
                    if key[0] == pid and key[2] == addr and live_by_pid_addr[key]:
                        candidates = live_by_pid_addr[key]
                        break
            if not candidates:
                release_api = row.get("allocation_api") or ""
                if "IpcCloseMemHandle" in release_api:
                    # Imported CUDA IPC mappings are tracked in ipc_mapping.csv /
                    # vmm_physical_ledger.csv; CUPTI emits a MEMORY2 release when
                    # the imported VA is closed without a local physical allocation.
                    ipc_release_events.append(
                        {
                            "pid": pid,
                            "address": row.get("address"),
                            "address_u64": addr,
                            "bytes": row.get("bytes"),
                            "timestamp_ns": row.get("timestamp_ns"),
                            "epoch_est_ns": row.get("epoch_est_ns"),
                            "correlation_id": row.get("correlation_id"),
                            "api": release_api,
                            "context_id": ctxid,
                            "device_id": row.get("device_id"),
                        }
                    )
                    continue
                anomalies.append(
                    {
                        "type": "unmatched_release",
                        "pid": pid,
                        "address": row.get("address"),
                        "bytes": row.get("bytes"),
                        "timestamp_ns": row.get("timestamp_ns"),
                        "api": release_api,
                    }
                )
                continue
            # prefer same size
            pick_idx = None
            for i in range(len(candidates) - 1, -1, -1):
                if int(candidates[i].get("allocation_size") or 0) == int(row.get("bytes") or 0):
                    pick_idx = i
                    break
            if pick_idx is None:
                anomalies.append(
                    {
                        "type": "release_size_mismatch",
                        "pid": pid,
                        "address": row.get("address"),
                        "alloc_bytes": [c.get("allocation_size") for c in candidates],
                        "release_bytes": row.get("bytes"),
                    }
                )
                pick_idx = len(candidates) - 1
            alloc = candidates.pop(pick_idx)
            free_epoch = row.get("epoch_est_ns") or (
                int(row.get("timestamp_ns") or 0)
                + int((raw["meta"].get(pid) or {}).get("calibration_offset_ns") or 0)
                if row.get("timestamp_ns")
                else None
            )
            alloc["free_timestamp_ns"] = row.get("timestamp_ns")
            alloc["free_epoch_ns"] = free_epoch
            alloc["free_correlation_id"] = row.get("correlation_id")
            alloc["free_api"] = row.get("allocation_api")
            alloc["free_result"] = row.get("allocation_result")
            alloc["paired"] = True
            finfo = _api_lookup_for_corr(pid, row.get("correlation_id"), None, grouped, api_activity)
            if not alloc.get("free_api") and finfo.get("api"):
                alloc["free_api"] = finfo.get("api")
            if alloc.get("free_result") is None and finfo.get("result") is not None:
                alloc["free_result"] = finfo.get("result")
            if alloc.get("allocation_timestamp_ns") is not None and row.get("timestamp_ns") is not None:
                alloc["free_lifetime_ns"] = int(row["timestamp_ns"]) - int(alloc["allocation_timestamp_ns"])
    # anything left live has no free
    for key, cands in live_by_pid_addr.items():
        for alloc in cands:
            alloc["paired"] = False
    allocations.sort(key=lambda a: (a.get("allocation_epoch_ns") or 0, a["pid"], a["allocation_id"]))
    # stack module names for classification convenience
    for alloc in allocations:
        alloc["stack_modules"] = _stack_modules(alloc.get("native_call_stack") or [])

    # process metadata / coverage
    pids = sorted(set(list(raw["meta"].keys()) + [a["pid"] for a in allocations]))
    processes = []
    for pid in pids:
        meta = raw["meta"].get(pid, {})
        en = raw["enable"].get(pid, {})
        stop = raw["stop"].get(pid, {})
        rank_val, is_worker = _rank_for(pid, meta.get("tp_rank"))
        mem_count = sum(1 for a in allocations if a["pid"] == pid)
        processes.append(
            {
                "pid": pid,
                "tp_rank": rank_val,
                "is_tp_worker": is_worker,
                "process_name": meta.get("process_name"),
                "cmdline": meta.get("cmdline"),
                "start_wall_ns": meta.get("start_wall_ns"),
                "start_mono_ns": meta.get("start_mono_ns"),
                "cupti_version": meta.get("cupti_version"),
                "cupti_ts_start_ok": meta.get("cupti_ts_start_ok"),
                "allocation_source_enabled": meta.get("allocation_source"),
                "stacks_enabled": meta.get("stacks"),
                "enable_ok": en.get("ok"),
                "enable_errors": en.get("errors") or [],
                "stopped": bool(stop),
                "finalized": bool(stop),
                "dropped_records": stop.get("dropped_records"),
                "dropped_query_result": stop.get("dropped_query_result"),
                "flush_result": stop.get("flush_result"),
                "flush_calls_ok": stop.get("flush_calls_ok"),
                "flush_count": stop.get("flush_count"),
                "buffers_requested": stop.get("buffers_requested"),
                "buffers_completed": stop.get("buffers_completed"),
                "activity_records": stop.get("activity_records"),
                "memory_records": stop.get("memory_records"),
                "api_records_total": stop.get("api_records_total"),
                "api_records_written": stop.get("api_records_written"),
                "callback_resource_events": stop.get("callback_resource_events"),
                "allocation_count": mem_count,
                "log_path": meta.get("log_path"),
            }
        )
    return {
        "allocations": allocations,
        "anomalies": anomalies,
        "ipc_release_events": ipc_release_events,
        "processes": processes,
        "api_events": api_events,
        "api_activity": api_activity,
        "visible_uuids": visible_uuids,
    }


def build_native_api_trace(raw: dict, allocations: list[dict], run_context: dict | None = None) -> list[dict]:
    """Normalize raw callback/activity/resource/cublas/pool/scope rows into one trace."""
    run_context = run_context or {}
    rank_by_pid = run_context.get("rank_by_pid") or {}
    trace: list[dict] = []
    for row in raw["api_callback"]:
        pid = int(row.get("pid") or 0)
        info = rank_by_pid.get(pid) or {}
        trace.append(
            {
                "kind": "api_callback",
                "timestamp_ns": row.get("wall_ns"),
                "wall_ns": row.get("wall_ns"),
                "mono_ns": row.get("mono_ns"),
                "pid": pid,
                "tid": row.get("tid"),
                "tp_rank": info.get("rank") if info else row.get("tp_rank"),
                "gpu_uuid": info.get("uuid") or "",
                "domain": row.get("domain"),
                "api": row.get("api"),
                "cbid": row.get("cbid"),
                "site": row.get("site"),
                "correlation_id": row.get("correlation_id"),
                "context_uid": row.get("context_uid"),
                "context_ptr": row.get("context_ptr"),
                "result": row.get("result"),
                "params": row.get("params") or {},
                "semantic_scope": row.get("semantic_scope"),
                "native_call_stack": row.get("native_call_stack") or [],
            }
        )
    for row in raw["api_activity"]:
        pid = int(row.get("pid") or 0)
        info = rank_by_pid.get(pid) or {}
        trace.append(
            {
                "kind": "api_activity",
                "timestamp_ns": row.get("start_ns"),
                "wall_ns": row.get("epoch_est_ns"),
                "pid": pid,
                "tid": row.get("tid"),
                "tp_rank": info.get("rank") if info else row.get("tp_rank"),
                "gpu_uuid": info.get("uuid") or "",
                "domain": row.get("domain"),
                "api": row.get("api"),
                "cbid": row.get("cbid"),
                "correlation_id": row.get("correlation_id"),
                "start_ns": row.get("start_ns"),
                "end_ns": row.get("end_ns"),
                "return_value": row.get("return_value"),
            }
        )
    for row in raw["resource_events"]:
        pid = int(row.get("pid") or 0)
        info = rank_by_pid.get(pid) or {}
        out = dict(row)
        out["kind"] = "resource_event"
        out["timestamp_ns"] = row.get("wall_ns")
        out["tp_rank"] = info.get("rank") if info else row.get("tp_rank")
        out["gpu_uuid"] = info.get("uuid") or ""
        trace.append(out)
    for row in raw["cublas_hooks"]:
        pid = int(row.get("pid") or 0)
        info = rank_by_pid.get(pid) or {}
        out = dict(row)
        out["kind"] = "cublas_hook"
        out["timestamp_ns"] = row.get("wall_ns")
        out["tp_rank"] = info.get("rank") if info else row.get("tp_rank")
        out["gpu_uuid"] = info.get("uuid") or ""
        trace.append(out)
    for row in raw["memory_pool"]:
        pid = int(row.get("pid") or 0)
        info = rank_by_pid.get(pid) or {}
        out = dict(row)
        out["kind"] = "activity"
        out["activity"] = "memory_pool"
        out["timestamp_ns"] = row.get("timestamp_ns")
        out["tp_rank"] = info.get("rank") if info else row.get("tp_rank")
        out["gpu_uuid"] = info.get("uuid") or ""
        trace.append(out)
    for row in raw["context_events"]:
        out = dict(row)
        out["kind"] = "activity"
        out["activity"] = "context"
        out["timestamp_ns"] = row.get("timestamp_ns")
        trace.append(out)
    for row in raw["scopes"] and [x for lst in raw["scopes"].values() for x in lst] or []:
        pid = int(row.get("pid") or 0)
        info = rank_by_pid.get(pid) or {}
        out = dict(row)
        out["kind"] = "scope"
        out["timestamp_ns"] = row.get("wall_ns")
        out["tp_rank"] = info.get("rank") if info else row.get("tp_rank")
        out["gpu_uuid"] = info.get("uuid") or ""
        trace.append(out)
    for pid, row in raw["meta"].items():
        out = dict(row)
        out["timestamp_ns"] = row.get("start_wall_ns")
        out["gpu_uuid"] = ""
        trace.append(out)
    for pid, row in raw["enable"].items():
        out = dict(row)
        out["timestamp_ns"] = row.get("wall_ns")
        out["gpu_uuid"] = ""
        trace.append(out)
    for pid, row in raw["stop"].items():
        out = dict(row)
        out["timestamp_ns"] = row.get("stop_wall_ns")
        out["gpu_uuid"] = ""
        trace.append(out)
    trace.sort(key=lambda r: (r.get("timestamp_ns") or 0, str(r.get("pid"))))
    return trace


def summarize_sources(allocations: list[dict], processes: list[dict]) -> list[dict]:
    """Aggregate allocations by source library (allocation lifetime total/peak)."""
    import bisect

    by_src: dict[str, list[dict]] = defaultdict(list)
    for a in allocations:
        key = a.get("source_library") or ("unknown_stack:" + ",".join((a.get("stack_modules") or [])[:1]))
        by_src[key].append(a)
    rows = []
    for src, lst in sorted(by_src.items(), key=lambda kv: -sum(int(x.get("allocation_size") or 0) for x in kv[1])):
        total = sum(int(x.get("allocation_size") or 0) for x in lst)
        # peak live bytes
        events = []
        for a in lst:
            t0 = a.get("allocation_epoch_ns") or a.get("allocation_timestamp_ns") or 0
            t1 = a.get("free_epoch_ns") or a.get("free_timestamp_ns")
            events.append((int(t0), 1, int(a.get("allocation_size") or 0)))
            if t1 is not None:
                events.append((int(t1), -1, -int(a.get("allocation_size") or 0)))
        events.sort(key=lambda x: (x[0], x[1]))
        cur = peak = 0
        for _, _, delta in events:
            cur += delta
            peak = max(peak, cur)
        leftovers = sorted([x for x in lst if not x.get("paired")], key=lambda x: -int(x["allocation_size"] or 0))
        apis = Counter(x.get("allocation_api") or "unknown" for x in lst)
        scopes = Counter(x.get("semantic_scope") or "unknown" for x in lst)
        samples = []
        for x in sorted(lst, key=lambda x: -int(x["allocation_size"] or 0))[:5]:
            samples.append(
                {
                    "address": x.get("allocation_address"),
                    "bytes": x.get("allocation_size"),
                    "api": x.get("allocation_api"),
                    "scope": x.get("semantic_scope"),
                    "lifetime_ns": x.get("free_lifetime_ns"),
                    "stack": (x.get("native_call_stack") or [])[:4],
                }
            )
        rows.append(
            {
                "source_library": src,
                "allocation_count": len(lst),
                "total_requested_bytes": total,
                "peak_live_bytes": peak,
                "unfreed_bytes_at_end": sum(int(x.get("allocation_size") or 0) for x in leftovers),
                "apis": ";".join(f"{k}:{v}" for k, v in apis.most_common()),
                "scopes": ";".join(f"{k}:{v}" for k, v in scopes.most_common(8)),
                "largest_sample": json.dumps(samples, ensure_ascii=False),
            }
        )
    return rows
