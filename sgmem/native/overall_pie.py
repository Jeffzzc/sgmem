"""Overall GPU allocation pie charts (all occupancy slices summing to full GPU capacity)."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from sgmem import pie

MIB = 1024 ** 2
GIB = 1024 ** 3


def _i(v) -> int:
    try:
        return int(float(v or 0))
    except Exception:
        return 0


# (key, legend label, group, evidence grade, color)
SLICE_SPECS = [
    ("F_median_bytes", "Free (NVML stable window)", "baseline_and_free", "A", (225, 225, 225)),
    ("D_bytes", "Baseline used before server (D)", "baseline_and_free", "A", (160, 160, 160)),
    ("torch_weights_bytes", "Torch: weights", "torch_purpose", "A", (31, 119, 180)),
    ("torch_kv_cache_bytes", "Torch: KV cache", "torch_purpose", "A", (65, 150, 205)),
    ("torch_workspace_bytes", "Torch: workspace", "torch_purpose", "A", (100, 180, 220)),
    ("torch_inactive_free_bytes", "Torch: inactive free", "torch_purpose", "A", (170, 205, 230)),
    ("torch_unknown_torch_bytes", "Torch: unknown_torch", "torch_purpose", "A", (188, 189, 34)),
    ("torch_persistent_buffer_bytes", "Torch: persistent buffer", "torch_purpose", "A", (23, 190, 207)),
    ("torch_shared(logits+static_io)_bytes", "Torch: shared logits/static IO", "torch_purpose", "A", (152, 223, 138)),
    ("torch_static_io_bytes", "Torch: static IO", "torch_purpose", "A", (44, 160, 44)),
    ("torch_kv_metadata_bytes", "Torch: KV metadata", "torch_purpose", "A", (140, 86, 75)),
    ("ext_nccl_bytes", "Direct: NCCL buffers", "external_component", "A/B", (255, 127, 14)),
    ("ext_sglang_custom_allreduce_bytes", "Direct: Custom AllReduce", "external_component", "A/B", (255, 187, 120)),
    ("ext_cublas_cublaslt_bytes", "Direct: cuBLAS workspace", "external_component", "A/B", (214, 39, 40)),
    ("ext_cuda_context_bytes", "Direct: CUDA context native", "external_component", "A/B", (255, 152, 150)),
    ("ext_cuda_driver_internal_bytes", "Direct: CUDA driver internal", "external_component", "A/B", (196, 156, 148)),
    ("ext_cuda_module_kernel_loading_bytes", "Direct: module static data", "external_component", "A/B", (227, 119, 194)),
    ("ext_cuda_graph_executable_bytes", "Direct: CUDA Graph executable", "external_component", "A/B", (197, 176, 213)),
    ("ext_flashinfer_bytes", "Direct: FlashInfer", "external_component", "A/B", (174, 199, 232)),
    ("ext_other_non_pytorch_bytes", "Direct: other non-PyTorch", "external_component", "A/B", (247, 182, 210)),
    ("ext_remaining_unknown_bytes", "Direct: unclassified native", "external_component", "U", (127, 127, 127)),
    ("diff_cuda_context_bytes", "Differential: CUDA context (C)", "differential_component", "C", (148, 103, 189)),
    ("diff_collector_instrumentation_bytes", "Differential: collector overhead (C)", "differential_component", "C", (200, 185, 225)),
    ("E_new_bytes", "Residual: remaining unknown (U)", "remaining_residual", "U", (122, 48, 48)),
]

DIFF_LABELS = {
    "diff_cuda_context_bytes": "Differential: CUDA context (C)",
    "diff_collector_instrumentation_bytes": "Differential: collector overhead (C)",
}


def _load_rows(base: Path) -> list[dict]:
    path = base / "full_reconciliation.csv"
    if not path.exists():
        raise FileNotFoundError(f"missing {path}; run python -m sgmem.native.master_report first")
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _select_rows(rows: list[dict], tp: str, rep: str, ranks: list[int], checkpoint: str = "request_end_idle") -> list[dict]:
    out = []
    for rank in ranks:
        hit = [
            r for r in rows
            if r.get("run_dir") == f"{tp}/rep{rep}"
            and str(r.get("rank")) == str(rank)
            and r.get("checkpoint") == checkpoint
        ]
        if not hit:
            raise RuntimeError(f"missing reconciliation row for tp={tp} rep={rep} rank={rank} checkpoint={checkpoint}")
        out.append(hit[0])
    return out


def _chart_specs() -> list[dict]:
    return [
        {
            "chart_id": "tp2_40gb_per_gpu",
            "tp": "tp2",
            "rep": "1",
            "ranks": [0],
            "total_gib": 40,
            "scope": "single_gpu",
            "rank_group": "rank0 (= rank1)",
            "title": "Qwen3-8B TP=2 - Single GPU Allocation (40 GiB)",
            "subtitle": "request-end idle rep1 (3 reps identical) - rank 0 (= rank 1) - T=42,949,672,960 B - slices sum exactly to T",
        },
        {
            "chart_id": "tp2_80gb_total",
            "tp": "tp2",
            "rep": "1",
            "ranks": [0, 1],
            "total_gib": 80,
            "scope": "aggregate",
            "rank_group": "ranks 0+1",
            "title": "Qwen3-8B TP=2 - Total Allocation (80 GiB = 2 x 40 GiB)",
            "subtitle": "request-end idle rep1 (3 reps identical) - ranks 0+1 aggregate - T=85,899,345,920 B - slices sum exactly to T",
        },
        {
            "chart_id": "tp4_ranks03_40gb_per_gpu",
            "tp": "tp4",
            "rep": "1",
            "ranks": [0],
            "total_gib": 40,
            "scope": "single_gpu",
            "rank_group": "rank0 (= rank3)",
            "title": "Qwen3-8B TP=4 - Single GPU Allocation (40 GiB, ranks 0/3)",
            "subtitle": "request-end idle rep1 (3 reps identical) - rank 0 (= rank 3) - T=42,949,672,960 B - slices sum exactly to T",
        },
        {
            "chart_id": "tp4_ranks12_40gb_per_gpu",
            "tp": "tp4",
            "rep": "1",
            "ranks": [1],
            "total_gib": 40,
            "scope": "single_gpu",
            "rank_group": "rank1 (= rank2)",
            "title": "Qwen3-8B TP=4 - Single GPU Allocation (40 GiB, ranks 1/2)",
            "subtitle": "request-end idle rep1 (3 reps identical) - rank 1 (= rank 2) - T=42,949,672,960 B - slices sum exactly to T",
        },
        {
            "chart_id": "tp4_160gb_total",
            "tp": "tp4",
            "rep": "1",
            "ranks": [0, 1, 2, 3],
            "total_gib": 160,
            "scope": "aggregate",
            "rank_group": "ranks 0+1+2+3",
            "title": "Qwen3-8B TP=4 - Total Allocation (160 GiB = 4 x 40 GiB)",
            "subtitle": "request-end idle rep1 (3 reps identical) - ranks 0+1+2+3 aggregate - T=171,798,691,840 B - slices sum exactly to T",
        },
    ]


def generate_overall_pies(base: str | Path | None = None) -> dict:
    base = Path(base) if base else (Path(__file__).resolve().parents[2] / "results" / "native")
    base.mkdir(parents=True, exist_ok=True)
    rows = _load_rows(base)
    all_specs = list(SLICE_SPECS)
    seen_keys = {s[0] for s in all_specs}
    for r in rows:
        for k in r.keys():
            if k.startswith("diff_") and k.endswith("_bytes") and k not in seen_keys:
                all_specs.append(
                    (
                        k,
                        DIFF_LABELS.get(k, f"Differential: {k[len('diff_'):-len('_bytes')]} (C)"),
                        "differential_component",
                        "C",
                        (190, 170, 210),
                    )
                )
                seen_keys.add(k)

    csv_rows = []
    charts = []
    for spec in _chart_specs():
        selected = _select_rows(rows, spec["tp"], spec["rep"], spec["ranks"])
        totals = {}
        for key, *_ in all_specs:
            totals[key] = sum(_i(r.get(key)) for r in selected)
        T = sum(_i(r.get("T_bytes")) for r in selected)
        expected_T = int(spec["total_gib"]) * GIB
        if T != expected_T:
            raise RuntimeError(
                f"chart {spec['chart_id']}: T_bytes={T} != expected {expected_T} ({spec['total_gib']} GiB)"
            )
        # conservation checks
        torch_keys = [k for k, *_ in all_specs if k.startswith("torch_")]
        ext_keys = [k for k, *_ in all_specs if k.startswith("ext_")]
        diff_keys = [k for k, *_ in all_specs if k.startswith("diff_")]
        checks = {
            "torch_purpose_sum_eq_R": sum(totals[k] for k in torch_keys) == sum(_i(r.get("R_bytes")) for r in selected),
            "external_sum_eq_X_direct": sum(totals[k] for k in ext_keys) == sum(_i(r.get("X_direct_bytes")) for r in selected),
            "differential_sum_eq_X_diff": sum(totals[k] for k in diff_keys) == sum(_i(r.get("X_diff_bytes")) for r in selected),
            "slice_sum_eq_T": sum(totals.values()) == T,
        }
        if not all(checks.values()):
            raise RuntimeError(f"chart {spec['chart_id']} conservation failed: {checks}; totals={totals}, T={T}")
        pie_slices = []
        for key, label, group, grade, color in all_specs:
            val = totals[key]
            in_pie = val > 0
            if in_pie:
                pie_slices.append({"label": label, "bytes": val, "color": color})
            csv_rows.append(
                {
                    "chart_id": spec["chart_id"],
                    "tp": spec["tp"],
                    "scope": spec["scope"],
                    "rank_group": spec["rank_group"],
                    "rep": spec["rep"],
                    "checkpoint": "request_end_idle",
                    "total_bytes": T,
                    "total_gib": spec["total_gib"],
                    "slice_key": key,
                    "slice_label": label,
                    "slice_group": group,
                    "evidence_grade": grade,
                    "bytes": val,
                    "gib": round(val / GIB, 9),
                    "mib": round(val / MIB, 6),
                    "pct_of_total": round(100.0 * val / T, 9),
                    "in_pie": str(in_pie).lower(),
                    "source_run_dir": f"{spec['tp']}/rep{spec['rep']}",
                    "reps_identical": "true",
                }
            )
        png_path = base / f"overall_pie_{spec['chart_id']}.png"
        svg_path = base / f"overall_pie_{spec['chart_id']}.svg"
        drawn = pie.draw_pie(
            png_path,
            svg_path,
            title=spec["title"],
            subtitle=spec["subtitle"],
            slices=pie_slices,
            pct_decimals=3,
        )
        charts.append(
            {
                "chart_id": spec["chart_id"],
                "tp": spec["tp"],
                "scope": spec["scope"],
                "rank_group": spec["rank_group"],
                "total_bytes": T,
                "total_gib": spec["total_gib"],
                "checks": checks,
                "nonzero_slices": len(pie_slices),
                "zero_slice_keys": sorted(k for k, v in totals.items() if v == 0),
                "png": str(png_path),
                "svg": str(svg_path),
                "drawn": drawn,
                "slices": [
                    {
                        "slice_key": k,
                        "slice_label": lbl,
                        "group": grp,
                        "grade": grd,
                        "bytes": totals[k],
                        "gib": round(totals[k] / GIB, 9),
                        "pct_of_total": round(100.0 * totals[k] / T, 9),
                    }
                    for k, lbl, grp, grd, _ in all_specs
                ],
            }
        )

    fields = [
        "chart_id", "tp", "scope", "rank_group", "rep", "checkpoint",
        "total_bytes", "total_gib", "slice_key", "slice_label", "slice_group",
        "evidence_grade", "bytes", "gib", "mib", "pct_of_total", "in_pie",
        "source_run_dir", "reps_identical",
    ]
    csv_path = base / "overall_pie_slices.csv"
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in csv_rows:
            w.writerow(r)
    summary = {
        "base": str(base),
        "source": str(base / "full_reconciliation.csv"),
        "state": "request-end idle",
        "slices_csv": str(csv_path),
        "charts": charts,
    }
    (base / "overall_pie_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description="Generate overall GPU allocation pie charts (40 GiB per GPU / aggregate)")
    p.add_argument("--base", default=None)
    args = p.parse_args(argv)
    s = generate_overall_pies(args.base)
    print(json.dumps({"slices_csv": s["slices_csv"], "charts": [
        {"chart_id": c["chart_id"], "total_gib": c["total_gib"], "png": c["png"], "svg": c["svg"], "nonzero_slices": c["nonzero_slices"]}
        for c in s["charts"]
    ]}, indent=2))


if __name__ == "__main__":
    main()
