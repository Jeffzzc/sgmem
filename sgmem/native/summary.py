"""Offline per-run diagnostics and comparisons for arbitrary model and TP sizes."""

from collections import Counter, defaultdict
import json
from pathlib import Path

from sgmem import visuals


MIB = 1 << 20


def resource_counts(raw, context, rows):
    events = defaultdict(list)
    for event in raw["resource_events"]:
        events[event["pid"]].append(event)
    counts = []
    for row in rows:
        if not row["snapshot_wall_ns"]:
            continue
        info = context["rank_info"][row["rank"]]
        recorded = [
            e for e in events[info["pid"]] if e["wall_ns"] <= row["snapshot_wall_ns"]
        ]
        totals = Counter(e["event"] for e in recorded)
        counts.append(
            {
                "rank": row["rank"],
                "checkpoint": row["checkpoint"],
                "resource_events": len(recorded),
                "cubin_input_bytes": sum(
                    e.get("cubin_size", 0)
                    for e in recorded
                    if e["event"] == "module_loaded"
                ),
                **{
                    name: totals[name]
                    for name in (
                        "module_loaded",
                        "module_unload_starting",
                        "graph_exec_created",
                        "graph_exec_destroy_starting",
                        "stream_created",
                        "stream_destroy_starting",
                    )
                },
            }
        )
    return counts


def overview(out, analysis, context, raw):
    from sgmem.native.report import _write_csv

    rows = analysis["reconciliation"]
    counts = resource_counts(raw, context, rows)
    _write_csv(out / "resource_counts.csv", counts)
    lines = [
        "## Native attribution checks",
        "",
        "Event counts are cumulative. Cubin input size and graph counts do not measure resident memory.",
        "The signed residual includes unresolved allocations. Collector overhead is deducted once in X_diff.",
        "",
        "| Rank | Checkpoint | Modules loaded | Cubin input MiB | Graph exec created | Graph exec destroy started |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for c in counts:
        lines.append(
            f"| {c['rank']} | {c['checkpoint']} | {c['module_loaded']} | "
            f"{c['cubin_input_bytes'] / MIB:.2f} | {c['graph_exec_created']} | {c['graph_exec_destroy_starting']} |"
        )
    groups = defaultdict(list)
    for row in rows:
        if row["snapshot_wall_ns"]:
            groups[row["checkpoint"]].append(row)
    selected = groups.get("request_end_idle") or groups.get("ready") or []
    if selected:
        lines += ["", f"### Rank differences at {selected[0]['checkpoint']}", ""]
        for k in sorted(set().union(*(r.keys() for r in selected))):
            if not (k.startswith(("ext_", "diff_")) or k in ("E_new_bytes", "R_bytes")):
                continue
            values = [(r.get(k, 0), r["rank"]) for r in selected]
            lo, hi = min(values), max(values)
            if lo[0] != hi[0]:
                lines.append(
                    f"- {k} varies by {(hi[0] - lo[0]) / MIB:.2f} MiB between ranks {lo[1]} and {hi[1]}."
                )
        if not lines[-1]:
            lines.append(
                "All ranks have equal Torch totals, external component totals and residuals."
            )
        if not any(r["X_diff_bytes"] for r in selected):
            lines.append(
                "No calibrated context was deducted. Use --calibrate on a future authorized run."
            )
        expected = context["manifest"].get("params", {}).get("tp")
        if len(selected) == expected:
            lines.append(visuals.build(context["run_dir"], out, context["breakdown_rows"], rows))
    return "\n".join(lines)


def compare(inputs, out):
    from sgmem.native.report import _write_csv

    out = Path(out).resolve()
    collected = []
    lines = [
        "# Native memory comparison",
        "",
        "| Model | TP | Run | Checkpoint | Ranks | Capacity GiB | Direct MiB | Differential MiB | Residual MiB |",
        "|---|---:|---|---|---:|---:|---:|---:|---:|",
    ]
    for folder in inputs:
        path = Path(folder).resolve()
        data = json.loads((path / "native/native_summary.json").read_text())
        groups = defaultdict(list)
        for r in data["reconciliation"]:
            if r["checkpoint"] != "post_exit":
                groups[r["checkpoint"]].append(r)
                collected.append(
                    dict(r, run_dir=str(path), tp=data["tp"], model=data.get("model"))
                )
        for phase, records in groups.items():
            totals = [
                sum(r[k] for r in records) / MIB
                for k in ("T_bytes", "X_direct_bytes", "X_diff_bytes", "E_new_bytes")
            ]
            lines.append(
                f"| {data.get('model') or 'unknown'} | {data['tp']} | {data['run_id']} | {phase} | "
                f"{len(records)}/{data['tp']} | {totals[0] / 1024:.2f} | {totals[1]:.2f} | {totals[2]:.2f} | {totals[3]:.2f} |"
            )
    if not collected:
        raise ValueError("no native checkpoints")
    out.mkdir(parents=True, exist_ok=True)
    _write_csv(out / "comparison.csv", collected)
    (out / "comparison.md").write_text("\n".join(lines) + "\n")
    return str(out / "comparison.md")
