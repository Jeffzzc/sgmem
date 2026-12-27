"""CLI entrypoint: python -m sgmem {doctor,smoke,wrap,report}."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from sgmem import common


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m sgmem")
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("doctor", help="preflight checks without starting a server")
    d.add_argument("--model")
    d.add_argument("--out", default=None)

    s = sub.add_parser("smoke", help="one-start/one-request smoke run via wrap path")
    s.add_argument("--model", required=True)
    s.add_argument("--tp", type=int, required=True)
    s.add_argument("--gpus", required=True, help="comma separated physical GPU indices")
    s.add_argument("--out", required=True)
    s.add_argument("--port", type=int, default=None)
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--input-len", type=int, default=2048)
    s.add_argument("--max-new-tokens", type=int, default=128)
    s.add_argument("--ready-timeout", type=float, default=900.0)
    s.add_argument("--request-timeout", type=float, default=1800.0)
    s.add_argument("--baseline-seconds", type=float, default=2.0)
    s.add_argument("--idle-seconds", type=float, default=2.0)
    s.add_argument("--post-exit-seconds", type=float, default=2.0)
    s.add_argument("--allow-busy", action="store_true")

    r = sub.add_parser("report", help="offline rebuild of breakdown/coverage/report")
    r.add_argument("--input", required=True)
    r.add_argument("--out", default=None)
    for cmd in (s, d, r):
        cmd.add_argument("--native", action="store_true")
    s.add_argument(
        "--calibrate",
        action="store_true",
        help="paired GPU measurements before native collection",
    )
    r.add_argument("--differential", help="explicit calibrated JSON for this run")
    compare = sub.add_parser("compare", help="compare saved native summaries")
    compare.add_argument("--input", nargs="+", required=True)
    compare.add_argument("--out", required=True)
    bench = sub.add_parser("resources", help="isolated CUDA resource phase diagnostics")
    bench.add_argument("--gpu", type=int, required=True)
    bench.add_argument("--out", required=True)
    sub.add_parser("wrap", help="instrument a server, use wrap --help for options")
    return p


def _run_wrap_cli(argv: list[str]) -> int:
    if "--" not in argv and "--help" not in argv:
        print(
            "usage: python -m sgmem wrap --out DIR -- <original server command>",
            file=sys.stderr,
        )
        return 2
    idx = argv.index("--") if "--" in argv else len(argv)
    head = argv[:idx]
    server_cmd = argv[idx + 1 :]
    if not server_cmd and "--help" not in head:
        print("wrap: missing server command after --", file=sys.stderr)
        return 2
    p = argparse.ArgumentParser(prog="python -m sgmem wrap")
    p.add_argument("--out", required=True)
    p.add_argument("--tp", type=int, default=None)
    p.add_argument("--gpus", default=None)
    p.add_argument("--base-gpu-id", type=int, default=None)
    p.add_argument("--gpu-id-step", type=int, default=None)
    p.add_argument("--ready-timeout", type=float, default=900.0)
    p.add_argument("--ready-ack-timeout", type=float, default=180.0)
    p.add_argument("--baseline-seconds", type=float, default=2.0)
    p.add_argument("--post-exit-seconds", type=float, default=2.0)
    p.add_argument("--native", action="store_true")
    p.add_argument("--calibrate", action="store_true")
    ns = p.parse_args(head)
    gpus = None
    if ns.gpus:
        gpus = [int(x) for x in ns.gpus.split(",") if x.strip()]
    from sgmem import orchestrator

    result = orchestrator.run_wrap(
        out_dir=ns.out,
        server_cmd=server_cmd,
        mode="wrap",
        native=ns.native,
        calibrate=ns.calibrate,
        tp=ns.tp,
        gpus=gpus,
        base_gpu_id=ns.base_gpu_id,
        gpu_id_step=ns.gpu_id_step,
        ready_timeout=ns.ready_timeout,
        ready_ack_timeout=ns.ready_ack_timeout,
        baseline_seconds=ns.baseline_seconds,
        post_exit_seconds=ns.post_exit_seconds,
    )
    manifest = result.get("manifest") or {}
    print(
        json.dumps(
            {
                "out_dir": str(Path(ns.out).resolve()),
                "status": result.get("status"),
                "report": str(Path(ns.out).resolve() / "report.md"),
                "errors": manifest.get("errors"),
                "native": manifest.get("native_report"),
            },
            indent=2,
        )
    )
    return 0 if result.get("status") in ("completed", "interrupted") else 1


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "wrap":
        return _run_wrap_cli(argv[1:])
    args = _parser().parse_args(argv)
    if args.cmd == "compare":
        from sgmem.native.summary import compare

        print(compare(args.input, args.out))
        return 0
    if args.cmd == "resources":
        from sgmem.native.workflow import resources

        print(json.dumps(resources(args.out, args.gpu), indent=2))
        return 0
    if args.cmd == "doctor":
        from sgmem import doctor

        return doctor.main(args)
    if args.cmd == "smoke":
        from sgmem import orchestrator

        result = orchestrator.run_smoke(args)
        manifest = result.get("manifest") or {}
        out_dir = Path(args.out).resolve()
        report_path = out_dir / "report.md"
        coverage_path = out_dir / "coverage.csv"
        overall = None
        if coverage_path.exists():
            try:
                rows = common.read_csv_dicts(coverage_path)
                statuses = [r.get("status") for r in rows]
                overall = (
                    "FAIL"
                    if "FAIL" in statuses
                    else ("PARTIAL" if "PARTIAL" in statuses else "PASS")
                )
            except Exception:
                overall = None
        print(
            json.dumps(
                {
                    "out_dir": str(out_dir),
                    "run_status": result.get("status"),
                    "report_overall": overall,
                    "report": str(report_path),
                    "manifest": str(out_dir / "manifest.json"),
                    "errors": manifest.get("errors"),
                    "native": manifest.get("native_report"),
                    "request": (manifest.get("request") or {}).get("result"),
                },
                indent=2,
            )
        )
        return 0 if result.get("status") == "completed" else 1
    if args.cmd == "report":
        from sgmem import report

        run = Path(args.input)
        native = (
            args.native
            or args.differential
            or (run / "native/raw").exists()
            or (run / "native_raw").exists()
        )
        if native and not any(
            (run / sub).is_dir() for sub in ("native/raw", "native_raw")
        ):
            raise FileNotFoundError(f"missing native raw data under {run}")
        summary = report.generate_report(args.input, args.out)
        native_summary = None
        if native:
            from sgmem.native.workflow import rebuild

            native_summary = rebuild(run, args.out or run, args.differential)
        rows = summary.get("coverage") or []
        counts = {}
        for row in rows:
            counts[row.get("status")] = counts.get(row.get("status"), 0) + 1
        print(
            json.dumps(
                {
                    "input": str(Path(args.input).resolve()),
                    "overall": summary.get("overall"),
                    "coverage_counts": counts,
                    "native": native_summary,
                    "report": summary.get("report"),
                    "coverage_csv": str(
                        Path(args.out or args.input).resolve() / "coverage.csv"
                    ),
                    "breakdown_csv": str(
                        Path(args.out or args.input).resolve() / "breakdown.csv"
                    ),
                    "reconciliation_csv": str(
                        Path(args.out or args.input).resolve() / "reconciliation.csv"
                    ),
                },
                indent=2,
            )
        )
        return int(bool(native_summary and native_summary["coverage"] == "FAIL"))
    return 2


if __name__ == "__main__":
    sys.exit(main())
