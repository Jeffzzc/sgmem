"""Pure-Python memory analysis: snapshot summaries, history replay, attribution,
and reconciliation. No torch / GPU imports so report and tests stay offline."""

from __future__ import annotations

import bisect
import statistics
from collections import defaultdict

WAITING_STATES = ("active_awaiting_free", "active_pending_free")
ACTIVE_STATES = ("active_allocated",) + WAITING_STATES
DEFAULT_POOL = (0, 0)


def normalize_pool_id(pool_id):
    if pool_id is None:
        return DEFAULT_POOL
    if isinstance(pool_id, (list, tuple)):
        return tuple(normalize_pool_id(x) for x in pool_id)
    return pool_id


def pool_to_str(pool_id) -> str:
    p = normalize_pool_id(pool_id)
    return "(" + ",".join(str(x) for x in p) + ")"


def _block_int(block: dict, key: str) -> int:
    try:
        return int(block.get(key) or 0)
    except (TypeError, ValueError):
        return 0


def summarize_blocks(blocks: list[dict]) -> dict:
    by_state = defaultdict(int)
    state_count = defaultdict(int)
    block_bytes = 0
    active_requested = 0
    alignment_overhead = 0
    for block in blocks:
        size = _block_int(block, "size")
        req = _block_int(block, "requested_size")
        state = str(block.get("state", "unknown"))
        by_state[state] += size
        state_count[state] += 1
        block_bytes += size
        if state in ACTIVE_STATES:
            active_requested += req
            if req > 0 and size > req:
                alignment_overhead += size - req
    active_allocated = by_state.get("active_allocated", 0)
    active_awaiting_only = by_state.get("active_awaiting_free", 0)
    active_pending_free = by_state.get("active_pending_free", 0)
    awaiting_total = active_awaiting_only + active_pending_free
    inactive = by_state.get("inactive", 0)
    other = block_bytes - active_allocated - awaiting_total - inactive
    return {
        "block_bytes": block_bytes,
        "block_count": len(blocks),
        "state_bytes": dict(by_state),
        "state_counts": dict(state_count),
        "active_allocated_bytes": active_allocated,
        "active_awaiting_free_bytes": awaiting_total,
        "active_awaiting_free_only_bytes": active_awaiting_only,
        "active_pending_free_bytes": active_pending_free,
        "inactive_bytes": inactive,
        "other_state_bytes": other,
        "active_bytes": active_allocated + awaiting_total,
        "active_requested_bytes": active_requested,
        "internal_alignment_overhead_bytes": alignment_overhead,
        "active_plus_awaiting_plus_inactive_bytes": active_allocated
        + awaiting_total
        + inactive,
        "conservation_ok": other == 0,
    }


def summarize_segments(segments: list[dict] | None) -> dict:
    segments = segments or []
    pools = {}
    all_blocks = []
    reserved = 0
    seg_count = 0
    for seg in segments:
        seg_count += 1
        pool_id = normalize_pool_id(seg.get("segment_pool_id"))
        pool = pools.setdefault(
            pool_to_str(pool_id),
            {
                "pool_id": list(pool_id),
                "segment_count": 0,
                "reserved_bytes": 0,
                "segment_reported_allocated_bytes": 0,
                "segment_reported_active_bytes": 0,
                "blocks": [],
            },
        )
        pool["segment_count"] += 1
        total_size = int(seg.get("total_size") or 0)
        reserved += total_size
        pool["reserved_bytes"] += total_size
        pool["segment_reported_allocated_bytes"] += int(
            seg.get("allocated_size") or 0
        )
        pool["segment_reported_active_bytes"] += int(seg.get("active_size") or 0)
        blocks = seg.get("blocks") or []
        pool["blocks"].extend(blocks)
        all_blocks.extend(blocks)
    summary = summarize_blocks(all_blocks)
    for pool_key, pool in pools.items():
        ps = summarize_blocks(pool.pop("blocks"))
        pool.update(
            {
                "block_bytes": ps["block_bytes"],
                "block_count": ps["block_count"],
                "active_allocated_bytes": ps["active_allocated_bytes"],
                "active_awaiting_free_bytes": ps["active_awaiting_free_bytes"],
                "inactive_bytes": ps["inactive_bytes"],
                "active_bytes": ps["active_bytes"],
                "state_bytes": ps["state_bytes"],
                "internal_alignment_overhead_bytes": ps[
                    "internal_alignment_overhead_bytes"
                ],
                "segment_block_delta_bytes": pool["reserved_bytes"]
                - ps["block_bytes"],
                "conservation_ok": ps["conservation_ok"],
            }
        )
    summary.update(
        {
            "segment_count": seg_count,
            "reserved_segment_bytes": reserved,
            "segment_block_delta_bytes": reserved - summary["block_bytes"],
            "pools": pools,
        }
    )
    return summary


def trim_frames(frames, limit: int = 14) -> list[dict]:
    out = []
    for frame in frames or []:
        if not isinstance(frame, dict):
            continue
        out.append(
            {
                "name": str(frame.get("name", ""))[:300],
                "filename": str(frame.get("filename", ""))[:500],
                "line": frame.get("line", 0),
            }
        )
        if len(out) >= limit:
            break
    return out


def flatten_traces(device_traces) -> list[dict]:
    events = []
    if not device_traces:
        return events
    for dev_idx, trace in enumerate(device_traces):
        if not trace:
            continue
        for raw in trace:
            if not isinstance(raw, dict):
                continue
            action = raw.get("action")
            if action is None:
                continue
            events.append(
                {
                    "device": dev_idx,
                    "action": str(action),
                    "addr": int(raw.get("addr") or 0),
                    "size": int(raw.get("size") or 0),
                    "stream": raw.get("stream", 0),
                    "time_us": int(raw.get("time_us") or 0),
                    "pool_id": list(normalize_pool_id(raw.get("pool_id"))),
                    "compile_context": raw.get("compile_context"),
                    "user_metadata": raw.get("user_metadata"),
                    "frames": trim_frames(raw.get("frames")),
                }
            )
    return events


def classify_frames(frames: list[dict] | None) -> str:
    if not frames:
        return "no_frames"
    text = " ".join(
        f"{f.get('filename', '')} {f.get('name', '')}".lower()
        for f in frames
        if isinstance(f, dict)
    )
    if any(
        key in text
        for key in (
            "/sglang/srt/sampling/",
            "sampling_params",
            "sampler.py",
            "sgl_kernel_sampling",
        )
    ):
        return "sampling"
    if any(
        key in text
        for key in (
            "logits_processor",
            "lm_head",
            "logits_utils",
            "next_token_logits",
            "logits",
        )
    ):
        return "logits"
    if any(
        key in text
        for key in (
            "/sglang/srt/models/",
            "/sglang/srt/layers/",
            "/sglang/srt/model_executor/",
            "/sglang/srt/mem_cache/",
            "sgl_kernel",
            "flashinfer",
            "/triton/",
            "triton_kernels",
        )
    ):
        return "activation"
    return "torch_other"


def replay_history(start_segments: list[dict] | None, events: list[dict]) -> dict:
    start_summary = summarize_segments(start_segments)
    live = {}
    start_active = 0
    start_awaiting = 0
    for seg_idx, seg in enumerate(start_segments or []):
        pool_id = list(normalize_pool_id(seg.get("segment_pool_id")))
        for blk_idx, block in enumerate(seg.get("blocks") or []):
            state = block.get("state")
            if state not in ACTIVE_STATES:
                continue
            addr = int(block.get("address") or 0)
            size = int(block.get("size") or 0)
            entry = {
                "addr": addr,
                "size": size,
                "state": state,
                "alloc_gen": f"start:{seg_idx}:{blk_idx}",
                "alloc_seq": 0,
                "alloc_time_us": None,
                "frames": [],
                "pool_id": pool_id,
            }
            live[addr] = entry
            if state == "active_allocated":
                start_active += size
            else:
                start_awaiting += size
    total_active = start_active
    total_awaiting = start_awaiting
    peak_active = total_active
    peak_awaiting = total_awaiting
    alloc_seq = 0
    counts = defaultdict(int)
    segment_counts = defaultdict(int)
    anomalies = []
    annotated = []

    def note_anomaly(kind, ev, extra=None):
        if len(anomalies) < 100:
            item = {
                "kind": kind,
                "seq": ev.get("seq"),
                "action": ev.get("action"),
                "addr": ev.get("addr"),
                "size": ev.get("size"),
                "time_us": ev.get("time_us"),
            }
            if extra:
                item.update(extra)
            anomalies.append(item)

    for idx, raw in enumerate(events, start=1):
        ev = dict(raw)
        ev["seq"] = idx
        action = str(ev.get("action", ""))
        addr = int(ev.get("addr") or 0)
        size = int(ev.get("size") or 0)
        time_us = int(ev.get("time_us") or 0)
        ev["active_before_bytes"] = total_active
        ev["awaiting_before_bytes"] = total_awaiting
        ev["alloc_gen"] = None
        ev["category"] = None
        if action == "alloc":
            prev = live.get(addr)
            if prev is not None:
                note_anomaly("alloc_over_live_address", ev)
                if prev["state"] == "active_allocated":
                    total_active -= prev["size"]
                else:
                    total_awaiting -= prev["size"]
            alloc_seq += 1
            gen = f"h{alloc_seq}"
            entry = {
                "addr": addr,
                "size": size,
                "state": "active_allocated",
                "alloc_gen": gen,
                "alloc_seq": alloc_seq,
                "alloc_time_us": time_us,
                "frames": trim_frames(ev.get("frames")),
                "pool_id": list(normalize_pool_id(ev.get("pool_id"))),
            }
            live[addr] = entry
            total_active += size
            ev["alloc_gen"] = gen
            ev["category"] = classify_frames(entry["frames"])
            counts[action] += 1
        elif action == "free_requested":
            entry = live.get(addr)
            if entry is None:
                note_anomaly("free_requested_unknown_address", ev)
            else:
                ev["alloc_gen"] = entry["alloc_gen"]
                if entry["state"] == "active_allocated":
                    entry["state"] = "active_awaiting_free"
                    entry["free_requested_us"] = time_us
                    total_active -= entry["size"]
                    total_awaiting += entry["size"]
                elif entry["state"] in WAITING_STATES:
                    note_anomaly("duplicate_free_requested", ev)
            counts[action] += 1
        elif action == "free_completed":
            entry = live.get(addr)
            if entry is None:
                note_anomaly("free_completed_unknown_address", ev)
            else:
                ev["alloc_gen"] = entry["alloc_gen"]
                if entry["state"] in WAITING_STATES:
                    total_awaiting -= entry["size"]
                    del live[addr]
                elif entry["state"] == "active_allocated":
                    total_active -= entry["size"]
                    note_anomaly("free_completed_without_request", ev)
                    del live[addr]
                if entry.get("alloc_time_us") is not None:
                    ev["lifetime_us"] = time_us - int(entry["alloc_time_us"])
            counts[action] += 1
        elif action in ("segment_alloc", "segment_free"):
            segment_counts[action] += 1
            counts[action] += 1
        else:
            counts[action] += 1
        peak_active = max(peak_active, total_active)
        peak_awaiting = max(peak_awaiting, total_awaiting)
        ev["active_after_bytes"] = total_active
        ev["awaiting_after_bytes"] = total_awaiting
        annotated.append(ev)

    live_end = []
    for entry in live.values():
        item = dict(entry)
        item["live_at_end"] = True
        live_end.append(item)
    return {
        "events": annotated,
        "counts": dict(counts),
        "segment_counts": dict(segment_counts),
        "anomalies": anomalies,
        "start_summary": start_summary,
        "start_active_bytes": start_active,
        "start_awaiting_bytes": start_awaiting,
        "final_active_bytes": total_active,
        "final_awaiting_bytes": total_awaiting,
        "peak_active_bytes": peak_active,
        "peak_awaiting_bytes": peak_awaiting,
        "transient_peak_bytes": max(peak_active - start_active, 0),
        "live_end": live_end,
        "alloc_seq_counter": alloc_seq,
    }


def verify_history(replay: dict, end_segments: list[dict] | None) -> dict:
    end_summary = summarize_segments(end_segments)
    end_active = set()
    end_awaiting = set()
    for seg in end_segments or []:
        for block in seg.get("blocks") or []:
            state = block.get("state")
            addr = int(block.get("address") or 0)
            size = int(block.get("size") or 0)
            if state == "active_allocated":
                end_active.add((addr, size))
            elif state in WAITING_STATES:
                end_awaiting.add((addr, size))
    rep_active = {
        (e["addr"], e["size"])
        for e in replay["live_end"]
        if e["state"] == "active_allocated"
    }
    rep_awaiting = {
        (e["addr"], e["size"])
        for e in replay["live_end"]
        if e["state"] in WAITING_STATES
    }
    # Small allocations are rounded up to the allocator minimum block size
    # (e.g. 8B requested -> 512B block), so compare addresses and require the
    # snapshot block to be at least as large as the replayed allocation.
    end_active_by_addr = defaultdict(list)
    for addr, size in end_active:
        end_active_by_addr[addr].append(size)
    end_awaiting_by_addr = defaultdict(list)
    for addr, size in end_awaiting:
        end_awaiting_by_addr[addr].append(size)
    rep_active_by_addr = defaultdict(list)
    for addr, size in rep_active:
        rep_active_by_addr[addr].append(size)
    rep_awaiting_by_addr = defaultdict(list)
    for addr, size in rep_awaiting:
        rep_awaiting_by_addr[addr].append(size)
    only_rep_active = sorted(
        (addr, size)
        for addr, sizes in rep_active_by_addr.items()
        for size in sizes
        if addr not in end_active_by_addr
    )
    only_snap_active = sorted(
        (addr, size)
        for addr, sizes in end_active_by_addr.items()
        for size in sizes
        if addr not in rep_active_by_addr
    )
    only_rep_awaiting = sorted(
        (addr, size)
        for addr, sizes in rep_awaiting_by_addr.items()
        for size in sizes
        if addr not in end_awaiting_by_addr
    )
    only_snap_awaiting = sorted(
        (addr, size)
        for addr, sizes in end_awaiting_by_addr.items()
        for size in sizes
        if addr not in rep_awaiting_by_addr
    )
    size_mismatches = []
    for addr, rep_sizes in rep_active_by_addr.items():
        snap_sizes = end_active_by_addr.get(addr)
        if not snap_sizes:
            continue
        rep_sz = max(rep_sizes)
        snap_sz = max(snap_sizes)
        if snap_sz < rep_sz:
            size_mismatches.append(
                {"state": "active_allocated", "addr": addr, "replayed_size": rep_sz, "snapshot_size": snap_sz}
            )
    for addr, rep_sizes in rep_awaiting_by_addr.items():
        snap_sizes = end_awaiting_by_addr.get(addr)
        if not snap_sizes:
            continue
        rep_sz = max(rep_sizes)
        snap_sz = max(snap_sizes)
        if snap_sz < rep_sz:
            size_mismatches.append(
                {"state": "active_awaiting_free", "addr": addr, "replayed_size": rep_sz, "snapshot_size": snap_sz}
            )
    return {
        "matched": (
            not only_rep_active
            and not only_snap_active
            and not only_rep_awaiting
            and not only_snap_awaiting
            and not size_mismatches
        ),
        "size_mismatches": size_mismatches[:20],
        "size_rounding_note": "history alloc size is requested bytes; snapshot block size may be rounded up by the native allocator",
        "replayed_active_count": len(rep_active),
        "snapshot_active_count": len(end_active),
        "replayed_awaiting_count": len(rep_awaiting),
        "snapshot_awaiting_count": len(end_awaiting),
        "replayed_active_bytes": sum(s for _, s in rep_active),
        "snapshot_active_bytes": sum(s for _, s in end_active),
        "replayed_awaiting_bytes": sum(s for _, s in rep_awaiting),
        "snapshot_awaiting_bytes": sum(s for _, s in end_awaiting),
        "only_replayed_active": [list(x) for x in only_rep_active[:20]],
        "only_snapshot_active": [list(x) for x in only_snap_active[:20]],
        "only_replayed_awaiting": [list(x) for x in only_rep_awaiting[:20]],
        "only_snapshot_awaiting": [list(x) for x in only_snap_awaiting[:20]],
        "end_summary": end_summary,
    }


def compute_step_history_peaks(replay: dict, steps: list[dict]) -> dict:
    events = replay["events"]
    if not events:
        return {}
    timeline = []
    for ev in events:
        timeline.append(
            (int(ev.get("time_us") or 0), int(ev.get("seq") or 0), ev)
        )
    timeline.sort(key=lambda item: (item[0], item[1]))
    times = [item[0] for item in timeline]
    result = {}
    for step in steps:
        try:
            step_idx = int(step.get("step_idx"))
            start_us = int(step.get("wall_start_us") or 0)
            end_us = int(step.get("wall_end_us") or 0)
        except (TypeError, ValueError):
            continue
        if start_us <= 0 or end_us < start_us:
            continue
        lo = bisect.bisect_left(times, start_us)
        hi = bisect.bisect_right(times, end_us)
        window_events = [timeline[i][2] for i in range(lo, hi)]
        if lo > 0:
            active_at_start = int(
                timeline[lo - 1][2].get("active_after_bytes") or 0
            )
        elif start_us <= times[0]:
            active_at_start = replay["start_active_bytes"]
        else:
            active_at_start = replay["start_active_bytes"]
        peak = active_at_start
        alloc_bytes = 0
        free_req_bytes = 0
        free_comp_bytes = 0
        cat_counts = defaultdict(int)
        for ev in window_events:
            peak = max(peak, int(ev.get("active_after_bytes") or 0))
            action = ev.get("action")
            size = int(ev.get("size") or 0)
            if action == "alloc":
                alloc_bytes += size
                cat_counts[ev.get("category") or "unknown"] += 1
            elif action == "free_requested":
                free_req_bytes += size
            elif action == "free_completed":
                free_comp_bytes += size
        result[str(step_idx)] = {
            "event_count": len(window_events),
            "mapped": len(window_events) > 0,
            "alloc_bytes": alloc_bytes,
            "free_requested_bytes": free_req_bytes,
            "free_completed_bytes": free_comp_bytes,
            "active_at_step_start_bytes": active_at_start,
            "peak_active_bytes": peak,
            "transient_peak_bytes": max(peak - active_at_start, 0),
            "category_event_counts": dict(cat_counts),
            "window_start_us": start_us,
            "window_end_us": end_us,
        }
    return result


def _first_frame_site(frames: list[dict] | None) -> str:
    for frame in frames or []:
        filename = str(frame.get("filename", ""))
        name = str(frame.get("name", ""))
        line = frame.get("line", 0)
        return f"{filename}:{line} ({name})"
    return "unknown"


def analyze_samples(samples: list[dict] | None, replay: dict) -> list[dict]:
    events = replay["events"]
    alloc_by_addr = defaultdict(list)
    frees_by_gen = defaultdict(dict)
    for ev in events:
        action = ev.get("action")
        if action == "alloc":
            alloc_by_addr[int(ev.get("addr") or 0)].append(ev)
        elif action in ("free_requested", "free_completed"):
            gen = ev.get("alloc_gen")
            if gen:
                frees_by_gen[gen].setdefault(action, ev)
    enriched = []
    for sample in samples or []:
        item = dict(sample)
        ptrs = []
        for key in ("storage_data_ptr", "data_ptr"):
            val = sample.get(key)
            if isinstance(val, int):
                ptrs.append(val)
        wall_us = int(sample.get("wall_us") or 0)
        step_idx = sample.get("step_idx")
        candidates = []
        for ptr in ptrs:
            for ev in alloc_by_addr.get(ptr, []):
                if step_idx is not None and ev.get("step_window_idx") not in (
                    None,
                    step_idx,
                ):
                    pass
                candidates.append(ev)
        chosen = None
        if candidates:
            prior = [
                ev
                for ev in candidates
                if int(ev.get("time_us") or 0) <= wall_us + 200
            ]
            if prior:
                chosen = max(
                    prior, key=lambda ev: (int(ev.get("time_us") or 0), ev["seq"])
                )
            else:
                chosen = min(
                    candidates,
                    key=lambda ev: abs(int(ev.get("time_us") or 0) - wall_us),
                )
        if chosen is None:
            item.update(
                {
                    "history_matched": False,
                    "history_match_reason": "no alloc event at tensor storage/data pointer",
                }
            )
            enriched.append(item)
            continue
        gen = chosen.get("alloc_gen")
        free_req = frees_by_gen.get(gen, {}).get("free_requested")
        free_comp = frees_by_gen.get(gen, {}).get("free_completed")
        alloc_us = int(chosen.get("time_us") or 0)
        item.update(
            {
                "history_matched": True,
                "history_alloc_seq": chosen.get("seq"),
                "alloc_gen": gen,
                "history_alloc_time_us": alloc_us,
                "history_alloc_frames": chosen.get("frames"),
                "allocation_site": _first_frame_site(chosen.get("frames")),
                "history_category": chosen.get("category"),
                "history_pool_id": chosen.get("pool_id"),
                "free_requested_time_us": (
                    int(free_req.get("time_us") or 0) if free_req else None
                ),
                "free_completed_time_us": (
                    int(free_comp.get("time_us") or 0) if free_comp else None
                ),
                "freed_within_request": bool(free_req),
                "lifetime_us": (
                    int(free_req.get("time_us") or 0) - alloc_us
                    if free_req
                    else None
                ),
                "history_match_reason": "",
            }
        )
        enriched.append(item)
    return enriched


def build_history_artifacts(
    *,
    start_segments: list[dict] | None,
    end_segments: list[dict] | None,
    raw_traces,
    steps: list[dict],
    samples: list[dict] | None,
    max_entries: int | None,
    start_wall_us: int | None,
    end_wall_us: int | None,
) -> dict:
    events = flatten_traces(raw_traces)
    truncated = False
    if max_entries and max_entries > 0:
        for trace in raw_traces or []:
            if len(trace or []) >= int(max_entries):
                truncated = True
                break
        if len(events) >= int(max_entries):
            truncated = True
    replay = replay_history(start_segments, events)
    verification = verify_history(replay, end_segments)
    step_peaks = compute_step_history_peaks(replay, steps)
    enriched_samples = analyze_samples(samples, replay)
    first_prefill = None
    for step in steps:
        if step.get("phase") == "business" and step.get("is_prefill"):
            first_prefill = step
            break
    first_prefill_info = None
    if first_prefill is not None:
        key = str(first_prefill.get("step_idx"))
        first_prefill_info = {
            "step_idx": first_prefill.get("step_idx"),
            "peak": step_peaks.get(key),
        }
    counts = replay["counts"]
    summary = {
        "max_entries": max_entries,
        "event_count": len(events),
        "counts": counts,
        "truncated": truncated,
        "history_complete": not truncated,
        "start_wall_us": start_wall_us,
        "end_wall_us": end_wall_us,
        "verification": verification,
        "replay": {
            "start_active_bytes": replay["start_active_bytes"],
            "start_awaiting_bytes": replay["start_awaiting_bytes"],
            "final_active_bytes": replay["final_active_bytes"],
            "final_awaiting_bytes": replay["final_awaiting_bytes"],
            "peak_active_bytes": replay["peak_active_bytes"],
            "peak_awaiting_bytes": replay["peak_awaiting_bytes"],
            "transient_peak_bytes": replay["transient_peak_bytes"],
            "anomaly_count": len(replay["anomalies"]),
            "anomalies_sample": replay["anomalies"][:20],
            "segment_events": replay["segment_counts"],
        },
        "first_eager_prefill": first_prefill_info,
        "step_peaks": step_peaks,
        "activation_samples": enriched_samples,
        "request_release_events": {
            "free_requested": counts.get("free_requested", 0),
            "free_completed": counts.get("free_completed", 0),
            "awaiting_free_at_end_blocks": verification[
                "snapshot_awaiting_count"
            ],
        },
    }
    return {
        "events": replay["events"],
        "summary": summary,
        "step_peaks": step_peaks,
        "samples": enriched_samples,
    }


def dedupe_storage_records(records: list[dict]) -> list[dict]:
    merged = {}
    order = []
    for rec in records or []:
        try:
            key = (
                rec.get("purpose"),
                int(rec.get("storage_ptr")),
                int(rec.get("storage_nbytes")),
            )
        except (TypeError, ValueError):
            continue
        if key not in merged:
            item = dict(rec)
            item["names"] = list(rec.get("names") or [])
            item["views"] = list(rec.get("views") or [])
            item["sources"] = (
                [rec.get("source")] if rec.get("source") else []
            )
            merged[key] = item
            order.append(key)
        else:
            item = merged[key]
            for name in rec.get("names") or []:
                if name not in item["names"]:
                    item["names"].append(name)
            item["views"].extend(rec.get("views") or [])
            if rec.get("source") and rec["source"] not in item["sources"]:
                item["sources"].append(rec["source"])
            item["graph_referenced"] = bool(
                item.get("graph_referenced") or rec.get("graph_referenced")
            )
            if rec.get("graph_reference_basis") and not item.get(
                "graph_reference_basis"
            ):
                item["graph_reference_basis"] = rec.get("graph_reference_basis")
            if rec.get("detail") and rec["detail"] not in str(item.get("detail")):
                item["detail"] = f"{item.get('detail')}; {rec.get('detail')}"
    out = []
    for key in order:
        item = merged[key]
        item["source"] = ";".join(x for x in item.pop("sources", []) if x)
        out.append(item)
    return out


def _iter_storage_sections(snapshot: dict):
    storages = snapshot.get("storages") or {}
    for section, records in storages.items():
        if not isinstance(records, list):
            continue
        for rec in records:
            if not isinstance(rec, dict):
                continue
            item = dict(rec)
            item.setdefault("section", section)
            if not item.get("purpose"):
                purpose_map = {
                    "weights": "weights",
                    "kv": "kv_cache",
                    "kv_metadata": "kv_metadata",
                    "workspace": "workspace",
                    "logits": "logits",
                    "sampling": "sampling",
                    "communication": "communication",
                    "static_io": "static_io",
                }
                item["purpose"] = purpose_map.get(section, section)
            yield item


def pool_label(pool_id, graph_pool_id) -> str:
    p = normalize_pool_id(pool_id)
    if p == DEFAULT_POOL:
        return "default"
    if graph_pool_id is not None and p == normalize_pool_id(graph_pool_id):
        return "graph_private"
    return "other:" + pool_to_str(p)


def match_snapshot_storages(
    snapshot: dict,
    *,
    graph_pool_id=None,
    snapshot_kind: str,
    run_id: str,
    rank: int,
    pid: int | None,
    uuid: str,
    gpu_index: int | None,
    time_ns: int | None,
) -> dict:
    storages = list(_iter_storage_sections(snapshot))
    for rec in storages:
        rec["purpose"] = str(rec.get("purpose"))
    deduped = dedupe_storage_records(storages)
    # Also dedupe across same storage within the same purpose across sections.
    graph_pool = normalize_pool_id(graph_pool_id) if graph_pool_id is not None else None
    block_rows = []
    matched_storage_keys = set()
    segments = snapshot.get("segments") or []
    for seg_idx, seg in enumerate(segments):
        pool_id = normalize_pool_id(seg.get("segment_pool_id"))
        pool_name = pool_label(pool_id, graph_pool)
        for blk_idx, block in enumerate(seg.get("blocks") or []):
            addr = int(block.get("address") or 0)
            size = int(block.get("size") or 0)
            state = str(block.get("state", "unknown"))
            requested = int(block.get("requested_size") or 0)
            active = state in ACTIVE_STATES
            matches = []
            if active:
                for rec in deduped:
                    sptr = int(rec.get("storage_ptr"))
                    snbytes = int(rec.get("storage_nbytes"))
                    if sptr >= addr and sptr + snbytes <= addr + size:
                        matches.append(rec)
                    elif sptr == addr and snbytes > size and snbytes > 0:
                        matches.append(rec)
            purposes = sorted({str(r.get("purpose")) for r in matches})
            if not active:
                purpose = "inactive_free" if state == "inactive" else f"state_{state}"
                shared = False
                detail = f"state={state}"
                evidence = "torch memory_snapshot block"
                confidence = "high"
                graph_referenced = False
            elif not purposes:
                purpose = "unknown_torch"
                shared = False
                detail = ""
                evidence = "torch memory_snapshot block, no storage evidence matched"
                confidence = "medium"
                graph_referenced = False
            elif len(purposes) == 1:
                purpose = purposes[0]
                shared = False
                detail = "; ".join(
                    sorted(
                        {
                            str(r.get("detail") or "")
                            for r in matches
                            if r.get("detail")
                        }
                    )
                )
                evidence = "; ".join(
                    sorted({str(r.get("source") or "") for r in matches if r.get("source")})
                ) + "; torch memory_snapshot block"
                confidence = (
                    "high"
                    if all(r.get("confidence") == "high" for r in matches)
                    else "medium"
                )
                graph_referenced = any(bool(r.get("graph_referenced")) for r in matches)
            else:
                purpose = "shared(" + "+".join(purposes) + ")"
                shared = True
                detail = "; ".join(
                    sorted(
                        {
                            f"{r.get('purpose')}:{r.get('detail') or ','.join(r.get('names') or [])}"
                            for r in matches
                        }
                    )
                )
                evidence = "; ".join(
                    sorted({str(r.get("source") or "") for r in matches if r.get("source")})
                ) + "; torch memory_snapshot block"
                confidence = "high"
                graph_referenced = any(bool(r.get("graph_referenced")) for r in matches)
            for rec in matches:
                matched_storage_keys.add(
                    (rec.get("purpose"), int(rec.get("storage_ptr")), int(rec.get("storage_nbytes")))
                )
            block_rows.append(
                {
                    "run_id": run_id,
                    "snapshot": snapshot_kind,
                    "rank": rank,
                    "pid": pid,
                    "uuid": uuid,
                    "gpu_index": gpu_index,
                    "time_ns": time_ns,
                    "pool": pool_name,
                    "pool_id": pool_to_str(pool_id),
                    "purpose": purpose,
                    "detail": detail,
                    "address_start": addr,
                    "address_end": addr + size,
                    "bytes": size,
                    "requested_bytes": requested,
                    "state": state,
                    "alloc_gen": f"s{seg_idx}:b{blk_idx}",
                    "live": bool(active),
                    "shared": shared,
                    "graph_referenced": graph_referenced,
                    "evidence": evidence,
                    "confidence": confidence,
                    "row_role": "block",
                }
            )
    storage_only_rows = []
    for rec in deduped:
        key = (
            rec.get("purpose"),
            int(rec.get("storage_ptr")),
            int(rec.get("storage_nbytes")),
        )
        if key in matched_storage_keys:
            continue
        names = rec.get("names") or []
        storage_only_rows.append(
            {
                "run_id": run_id,
                "snapshot": snapshot_kind,
                "rank": rank,
                "pid": pid,
                "uuid": uuid,
                "gpu_index": gpu_index,
                "time_ns": time_ns,
                "pool": "unmatched",
                "pool_id": "",
                "purpose": rec.get("purpose"),
                "detail": rec.get("detail") or ",".join(names),
                "address_start": int(rec.get("storage_ptr")),
                "address_end": int(rec.get("storage_ptr"))
                + int(rec.get("storage_nbytes")),
                "bytes": int(rec.get("storage_nbytes")),
                "requested_bytes": "",
                "state": "storage_only",
                "alloc_gen": "storage_only",
                "live": False,
                "shared": False,
                "graph_referenced": bool(rec.get("graph_referenced")),
                "evidence": rec.get("source") or "storage enumeration",
                "confidence": rec.get("confidence") or "medium",
                "row_role": "storage_only",
            }
        )
    block_summary = summarize_segments(segments)
    crosstab = defaultdict(int)
    for row in block_rows:
        crosstab[(row["purpose"], row["pool"])] += int(row["bytes"])
    unknown_active = sum(
        int(r["bytes"]) for r in block_rows if r["purpose"] == "unknown_torch"
    )
    return {
        "rows": block_rows + storage_only_rows,
        "block_rows": block_rows,
        "storage_only_rows": storage_only_rows,
        "crosstab": {
            f"{purpose}||{pool}": value
            for (purpose, pool), value in sorted(crosstab.items())
        },
        "unknown_active_bytes": unknown_active,
        "block_summary": block_summary,
        "deduped_storage_count": len(deduped),
    }


def interval_stats(values: list[float]) -> dict:
    if not values:
        return {"count": 0, "median": None, "min": None, "max": None}
    return {
        "count": len(values),
        "median": statistics.median(values),
        "min": min(values),
        "max": max(values),
    }


def stable_window_stats(
    nvml_rows: list[dict], uuid: str, start_ns: int, end_ns: int
) -> dict:
    rows = []
    for row in nvml_rows:
        if row.get("uuid") != uuid:
            continue
        try:
            mono = int(row["mono_ns"])
        except (KeyError, TypeError, ValueError):
            continue
        if start_ns <= mono <= end_ns:
            rows.append(row)
    free_vals = [int(r["free_bytes"]) for r in rows if r.get("free_bytes") not in (None, "")]
    total_vals = [int(r["total_bytes"]) for r in rows if r.get("total_bytes") not in (None, "")]
    used_vals = [int(r["used_bytes"]) for r in rows if r.get("used_bytes") not in (None, "")]
    intervals = [
        int(r["interval_ns"])
        for r in rows
        if r.get("interval_ns") not in (None, "")
    ]
    return {
        "uuid": uuid,
        "start_ns": start_ns,
        "end_ns": end_ns,
        "sample_count": len(rows),
        "free_bytes": interval_stats(free_vals),
        "total_bytes": interval_stats(total_vals),
        "used_bytes": interval_stats(used_vals),
        "interval_ns": interval_stats(intervals),
        "first_mono_ns": int(rows[0]["mono_ns"]) if rows else None,
        "last_mono_ns": int(rows[-1]["mono_ns"]) if rows else None,
    }


def compute_reconciliation(
    *,
    total_bytes: int,
    free_bytes: int,
    baseline_non_idle_bytes: int,
    torch_reserved_bytes: int,
    external_evidence_bytes: int = 0,
) -> dict:
    e = (
        int(total_bytes)
        - int(free_bytes)
        - int(baseline_non_idle_bytes)
        - int(torch_reserved_bytes)
        - int(external_evidence_bytes)
    )
    used = int(total_bytes) - int(free_bytes)
    threshold = max(256 * 1024 * 1024, int(0.02 * used))
    return {
        "T_bytes": int(total_bytes),
        "F_bytes": int(free_bytes),
        "D_bytes": int(baseline_non_idle_bytes),
        "R_bytes": int(torch_reserved_bytes),
        "X_evidence_bytes": int(external_evidence_bytes),
        "X_actual_bytes": None,
        "X_note": "no external probe; X confirmed 0, actual external allocation marked NA",
        "E_bytes": e,
        "non_idle_bytes": used,
        "E_over_non_idle": (e / used) if used > 0 else None,
        "threshold_bytes": threshold,
        "within_threshold": abs(e) <= threshold,
        "negative_residual": e < 0,
    }
