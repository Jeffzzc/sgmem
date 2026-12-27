"""Portable native collection. Imports for CUDA and NVML stay on live paths."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from sgmem import common

HERE = Path(__file__).resolve().parent


def toolkit():
    nvcc = shutil.which("nvcc")
    return Path(
        os.environ.get("CUDA_HOME")
        or (Path(nvcc).resolve().parents[1] if nvcc else "/usr/local/cuda")
    ).resolve()


def prepare():
    home = toolkit()
    sources = HERE / "csrc"
    key = hashlib.sha256(str(home).encode())
    for path in (
        sources / "build.sh",
        sources / "sgmem_cupti.cpp",
        home / "version.json",
    ):
        if path.exists():
            key.update(path.read_bytes())
    build = (
        Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
        / "sgmem"
        / key.hexdigest()[:16]
    )
    lib = build.resolve() / "libsgmem_cupti.so"
    if not lib.is_file():
        run = subprocess.run(
            ["bash", str(sources / "build.sh")],
            capture_output=True,
            text=True,
            env=dict(os.environ, CUDA_HOME=str(home), SGMEM_BUILD_DIR=str(build)),
        )
        if run.returncode:
            raise RuntimeError(f"CUPTI build failed for {home}: {run.stderr[:1500]}")
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import ctypes,sys; ctypes.CDLL(sys.argv[1]).sgmem_cupti_scope",
            str(lib),
        ],
        check=True,
        env=dict(os.environ, SGMEM_CUPTI_ENABLE="0"),
    )
    return {
        "library": str(lib),
        "cuda_home": str(home),
        "build_id": key.hexdigest(),
        "status": "loadable",
        "nvcc_prepend_flags": os.getenv("NVCC_PREPEND_FLAGS"),
    }


def inject(env, config, out, uuids):
    lib = config["library"]
    if ":" in lib or any(c.isspace() for c in lib):
        raise ValueError(
            "LD_PRELOAD requires a cache path without whitespace or colons"
        )
    env.update(
        LD_PRELOAD=":".join(filter(None, [lib, env.get("LD_PRELOAD")])),
        SGMEM_CUPTI_ENABLE="1",
        SGMEM_CUPTI_LIB=lib,
        SGMEM_CUPTI_OUT_DIR=str(out / "native"),
        SGMEM_CUPTI_GPU_UUIDS=",".join(uuids),
        SGMEM_CUPTI_STACKS="1",
        SGMEM_CUPTI_ALLOCATION_SOURCE="1",
        SGMEM_CUPTI_API_TRACE="1",
    )


def calibration_entry(off, on):
    if not 0 < off <= on:
        raise ValueError("invalid or noisy context calibration")
    return {
        "bytes": on,
        "components": {"cuda_context": off, "collector_instrumentation": on - off},
        "detail": "grade C, per-device paired context benchmark, CUPTI off/on",
    }


def calibrate(out, devices, config):
    from sgmem.native.bench_utils import run_single_process_bench

    root = out / "calibration"
    root.mkdir()
    exe = root / "context"
    subprocess.run(
        [
            os.getenv("CXX", "g++"),
            "-std=c++17",
            f"-I{toolkit()}/include",
            str(HERE / "bench/context_bench.cpp"),
            f"-L{toolkit()}/lib64/stubs",
            "-lcuda",
            "-o",
            str(exe),
        ],
        check=True,
    )
    spec = {
        "by_rank": {},
        "uuids": {},
        "build_id": config["build_id"],
        "run_id": common.read_json(out / "manifest.json")["run_id"],
    }
    for rank, device in enumerate(devices):
        values = []
        for enabled in (False, True):
            folder = root / f"rank{rank}-{'on' if enabled else 'off'}"
            result = run_single_process_bench(
                out_dir=folder,
                cmd=[str(exe), str(folder / "markers.jsonl"), "8"],
                gpus=[device["index"]],
                collector=enabled,
                library=config["library"],
                env_extra={"SGMEM_CUPTI_GPU_UUIDS": device["uuid"]},
            )
            gpu = result["nvml"]["gpus"][device["index"]]
            phase = gpu["phases"]["context_ready"]
            if (
                result["returncode"]
                or gpu["uuid"] != device["uuid"]
                or phase["samples"] < 3
                or gpu["post_exit_delta_vs_baseline_bytes"] != 0
            ):
                raise RuntimeError(f"unstable or incomplete calibration in {folder}")
            if enabled:
                native = result["native"]
                if (
                    not native
                    or not native.get("processes")
                    or any(
                        not p.get("enable_ok")
                        or not p["finalized"]
                        or p.get("dropped_records")
                        or p.get("enable_errors")
                        for p in native["processes"]
                    )
                    or native["phases"]["context_ready"]["active_total_bytes"]
                ):
                    raise RuntimeError(f"ambiguous context calibration in {folder}")
            values.append(int(phase["delta_vs_baseline_bytes"]))
        entry = calibration_entry(*values)
        spec["uuids"][str(rank)] = device["uuid"]
        spec["by_rank"][str(rank)] = dict.fromkeys(("ready", "request_end"), entry)
    common.atomic_write_json(root / "differential.json", spec)


def rebuild(run, out, differential=None):
    from sgmem.native.report import emit_native_outputs

    run, out = Path(run).resolve(), Path(out).resolve()
    manifest = common.read_json(run / "manifest.json") or {}
    params = manifest["params"]
    path = Path(differential) if differential else run / "calibration/differential.json"
    spec = json.loads(path.read_text()) if differential or path.exists() else {}
    if differential or path.exists():
        if spec.get("run_id") and spec["run_id"] != manifest.get("run_id"):
            raise ValueError("calibration belongs to a different run")
        expected = {str(i) for i in range(int(params["tp"]))}
        if not expected.issubset(spec.get("by_rank", {})):
            raise ValueError(f"incomplete rank calibration in {path}")
        if spec.get("build_id") and set(spec.get("uuids", {})) != expected:
            raise ValueError("incomplete calibration UUIDs")
        for rank in expected:
            for checkpoint in ("ready", "request_end"):
                entry = spec["by_rank"][rank].get(checkpoint, {})
                components = entry.get("components") or {}
                if (
                    not components
                    or any(type(v) is not int or v < 0 for v in components.values())
                    or entry.get("bytes") != sum(components.values())
                ):
                    raise ValueError(
                        f"invalid differential for rank {rank}, {checkpoint}"
                    )
        if spec.get("build_id") and spec["build_id"] != manifest.get("native", {}).get(
            "build_id"
        ):
            raise ValueError("collector build mismatch")
        for rank, uuid in spec.get("uuids", {}).items():
            if common.read_json(run / f"rank{int(rank)}.proc.json")["uuid"] != uuid:
                raise ValueError(f"calibration device mismatch for rank {rank}")
    result = emit_native_outputs(
        run_dir=run,
        out_dir=out / "native",
        tables_dir=out,
        run_id=manifest.get("run_id", run.name),
        model=manifest.get("model", {}).get("used_path"),
        tp=int(params["tp"]),
        gpus=params["gpus"],
        differential=spec,
    )
    summary = result["summary"]
    checks = {row["status"] for row in summary["coverage"]}
    status = (
        "FAIL"
        if "FAIL" in checks or not summary["reconciliation"]
        else ("PARTIAL" if "PARTIAL" in checks else "PASS")
    )
    return {
        "report": str(out / "native/report.md"),
        "html": str(out / "native/report.html") if (out / "native/report.html").exists() else None,
        "coverage": status,
        "allocations": summary["allocation_count"],
        "differential": str(path) if spec else None,
    }


def phase_deltas(result, gpu):
    """Sequential NVML changes minus active native allocations. Diagnostic only."""
    nv = result["nvml"]["gpus"][gpu]
    native = result["native"]
    if (
        result["returncode"]
        or not native
        or not native.get("processes")
        or any(
            not p.get("enable_ok")
            or not p["finalized"]
            or p.get("dropped_records")
            or p.get("enable_errors")
            for p in native["processes"]
        )
        or nv["post_exit_delta_vs_baseline_bytes"] != 0
    ):
        raise RuntimeError(
            "resource benchmark incomplete, inspect benchmark.json and target.log"
        )
    rows = []
    previous = 0
    for marker in result["markers"]:
        name = marker["phase"]
        if name in ("process_start", "process_exit"):
            continue
        phase = nv["phases"][name]
        if phase["samples"] < 3 or phase["delta_vs_baseline_bytes"] is None:
            raise RuntimeError(f"insufficient NVML samples at {name}")
        active = native["phases"][name]["active_total_bytes"]
        opaque = int(phase["delta_vs_baseline_bytes"]) - active
        row = {
            "phase": name,
            "nvml_delta_bytes": int(phase["delta_vs_baseline_bytes"]),
            "direct_active_bytes": active,
            "opaque_step_bytes": opaque - previous,
            "evidence_grade": "C",
            "samples": phase["samples"],
        }
        if name.startswith("pool_"):
            stats = dict(field.split("=") for field in marker["detail"].split())
            row.update(
                pool_reserved_bytes=int(stats["reserved"]),
                pool_used_bytes=int(stats["used"]),
            )
        rows.append(row)
        previous = opaque
    return rows


def resources(out, gpu):
    from sgmem.orchestrator import check_gpu_requirements
    from sgmem.native.bench_utils import run_single_process_bench
    from sgmem.native.report import _write_csv

    out = Path(out).resolve()
    if os.getenv("SGMEM_CUPTI_ENABLE") == "1":
        raise RuntimeError("collector already enabled")
    config = prepare()
    out.mkdir(parents=True)
    exe = out / "resources"
    subprocess.run(
        [
            os.getenv("CXX", "g++"),
            "-std=c++17",
            f"-I{toolkit()}/include",
            str(HERE / "bench/resources.cpp"),
            f"-L{toolkit()}/lib64/stubs",
            "-lcuda",
            "-o",
            str(exe),
        ],
        check=True,
    )
    device = check_gpu_requirements([gpu])["gpus"][0]
    result = run_single_process_bench(
        out_dir=out,
        cmd=[str(exe), str(out / "markers.jsonl")],
        gpus=[gpu],
        library=config["library"],
        env_extra={"SGMEM_CUPTI_GPU_UUIDS": device["uuid"]},
    )
    rows = phase_deltas(result, gpu)
    _write_csv(
        out / "resource_phases.csv",
        rows,
        fields=list(dict.fromkeys(k for r in rows for k in r)),
    )
    return {
        "gpu": device["uuid"],
        "collector": config,
        "phases": len(rows),
        "csv": str(out / "resource_phases.csv"),
        "included_in_reconciliation": False,
    }
