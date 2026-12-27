"""Run SGLang smoke experiments with native CUPTI attribution or Nsight Systems."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from sgmem import common, orchestrator
from sgmem.native import report as native_report
from sgmem.native import parse as native_parse

NATIVE_LIB = Path(__file__).resolve().parent / "build" / "libsgmem_cupti.so"


def _nvml_uuid_for_token(token):
    import pynvml

    pynvml.nvmlInit()
    try:
        if isinstance(token, int):
            h = pynvml.nvmlDeviceGetHandleByIndex(int(token))
        else:
            s = str(token)
            h = pynvml.nvmlDeviceGetHandleByUUID(s.encode())
        return str(pynvml.nvmlDeviceGetUUID(h))
    finally:
        pynvml.nvmlShutdown()


def _gpu_uuids(gpus: list[int]) -> list[str]:
    out = []
    for g in gpus:
        try:
            out.append(_nvml_uuid_for_token(int(g)))
        except Exception:
            out.append("")
    return out


def build_server_cmd(
    *,
    model_path: str,
    tp: int,
    port: int,
    extra_flags: list[str] | None = None,
    cuda_graph_enabled: bool = True,
    disable_custom_all_reduce: bool = False,
    attention_backend: str | None = None,
) -> list[str]:
    flags = [
        "--dtype",
        "bfloat16",
        "--dp-size",
        "1",
        "--pp-size",
        "1",
        "--context-length",
        "4096",
        "--max-total-tokens",
        "8192",
        "--max-running-requests",
        "1",
        "--chunked-prefill-size",
        "1024",
    ]
    if cuda_graph_enabled:
        flags += [
            "--cuda-graph-backend-prefill",
            "disabled",
            "--cuda-graph-backend-decode",
            "full",
            "--cuda-graph-bs-decode",
            "1",
            "--cuda-graph-max-bs-decode",
            "1",
        ]
    else:
        flags += ["--disable-cuda-graph"]
    if disable_custom_all_reduce:
        flags += ["--disable-custom-all-reduce"]
    if attention_backend:
        flags += ["--attention-backend", attention_backend]
    if extra_flags:
        flags += [str(x) for x in extra_flags]
    return [
        sys.executable,
        "-m",
        "sglang.launch_server",
        "--model-path",
        model_path,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--tp-size",
        str(tp),
        *flags,
    ]


def run_sglang_experiment(
    *,
    out_dir: str | os.PathLike,
    model_path: str,
    tp: int = 2,
    gpus: list[int] | None = None,
    native: bool = False,
    nsys: bool = False,
    extra_server_flags: list[str] | None = None,
    extra_env: dict | None = None,
    cuda_graph_enabled: bool = True,
    disable_custom_all_reduce: bool = False,
    attention_backend: str | None = None,
    cache_root: str | os.PathLike | None = None,
    baseline_seconds: float = 2.0,
    idle_seconds: float = 2.0,
    post_exit_seconds: float = 2.0,
    ready_timeout: float = 900.0,
    request_timeout: float = 1800.0,
    input_len: int = 2048,
    max_new_tokens: int = 128,
    seed: int = 42,
    allow_busy: bool = False,
    run_label: str | None = None,
    nsys_extra_args: list[str] | None = None,
    build_report: bool = True,
    model_note: str | None = None,
) -> dict:
    if native and nsys:
        raise RuntimeError("do not enable Nsight Systems and the native CUPTI collector in the same process")
    gpus = list(gpus if gpus is not None else list(range(tp)))
    if len(gpus) != tp:
        raise RuntimeError(f"gpus count {len(gpus)} != tp {tp}")
    if not Path(model_path).exists():
        raise RuntimeError(f"model path does not exist: {model_path}; refusing to substitute silently")
    gpu_preflight = orchestrator.check_gpu_requirements(gpus, allow_busy=allow_busy)
    port = orchestrator._pick_free_port("127.0.0.1")
    server_cmd = build_server_cmd(
        model_path=model_path,
        tp=tp,
        port=port,
        extra_flags=extra_server_flags,
        cuda_graph_enabled=cuda_graph_enabled,
        disable_custom_all_reduce=disable_custom_all_reduce,
        attention_backend=attention_backend,
    )
    out_dir = Path(out_dir).resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        raise RuntimeError(f"output directory {out_dir} is not empty")
    inputs = common.generate_request_input_ids(model_path, count=input_len, seed=seed)
    uuids = _gpu_uuids(gpus)
    env_overrides = {
        "CUDA_VISIBLE_DEVICES": ",".join(str(g) for g in gpus),
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
    }
    if extra_env:
        env_overrides.update({str(k): str(v) for k, v in extra_env.items()})
    native_info = None
    nsys_info = None
    if native:
        if not NATIVE_LIB.exists():
            raise RuntimeError(f"native collector library missing: {NATIVE_LIB}; run sgmem/native/csrc/build.sh")
        native_out = out_dir / "native"
        preload = str(NATIVE_LIB)
        if env_overrides.get("LD_PRELOAD"):
            preload = preload + ":" + str(env_overrides["LD_PRELOAD"])
        elif os.environ.get("LD_PRELOAD"):
            preload = preload + ":" + os.environ["LD_PRELOAD"]
        env_overrides.update(
            {
                "LD_PRELOAD": preload,
                "SGMEM_CUPTI_ENABLE": "1",
                "SGMEM_CUPTI_OUT_DIR": str(native_out),
                "SGMEM_CUPTI_LIB": str(NATIVE_LIB),
                "SGMEM_CUPTI_STACKS": "1",
                "SGMEM_CUPTI_ALLOCATION_SOURCE": "1",
                "SGMEM_CUPTI_API_TRACE": "1",
                "SGMEM_CUPTI_GPU_UUIDS": ",".join(uuids),
            }
        )
        native_info = {
            "enabled": True,
            "library": str(NATIVE_LIB),
            "out_dir": str(native_out),
            "raw_dir": str(native_out / "raw"),
            "gpu_uuids_visible_order": uuids,
            "stacks": True,
            "allocation_source": True,
            "cupti_kinds": [
                "MEMORY2",
                "MEMORY_POOL",
                "DRIVER",
                "RUNTIME",
                "CONTEXT",
                "EXTERNAL_CORRELATION",
            ],
        }
    server_cmd_to_run = list(server_cmd)
    if nsys:
        nsys_out_base = out_dir / "nsys_report"
        nsys_cmd = [
            "nsys",
            "profile",
            "--output",
            str(nsys_out_base),
            "--force-overwrite=true",
            "--trace=cuda,nvtx",
            "--cuda-memory-usage=true",
            "--cuda-graph-trace=graph",
            "--cuda-trace-scope=process-tree",
            "--cuda-flush-interval=1000",
            "--sample=none",
            "--cpuctxsw=none",
        ]
        if nsys_extra_args:
            nsys_cmd += [str(x) for x in nsys_extra_args]
        nsys_cmd += server_cmd
        server_cmd_to_run = nsys_cmd
        env_overrides["SGMEM_NSYS_FLUSH"] = "1"
        nsys_info = {
            "enabled": True,
            "report_base": str(nsys_out_base),
            "report": str(nsys_out_base) + ".nsys-rep",
            "sqlite": str(out_dir / "nsys_report.sqlite"),
            "args": nsys_cmd[: len(nsys_cmd) - len(server_cmd)],
        }
    requested_model = model_path
    note = model_note
    params_override = {
        "dtype": "bfloat16",
        "context_length": 4096,
        "max_total_tokens": 8192,
        "max_running_requests": 1,
        "chunked_prefill_size": 1024,
        "cuda_graph_enabled": cuda_graph_enabled,
        "cuda_graph_backend_prefill": "disabled" if cuda_graph_enabled else None,
        "cuda_graph_backend_decode": "full" if cuda_graph_enabled else None,
        "cuda_graph_bs_decode": [1] if cuda_graph_enabled else [],
        "cuda_graph_max_bs_decode": 1 if cuda_graph_enabled else None,
        "disable_custom_all_reduce": disable_custom_all_reduce,
        "attention_backend": attention_backend,
        "max_new_tokens": max_new_tokens,
        "temperature": 0,
        "ignore_eos": True,
        "sampling_seed": seed,
        "input_ids_seed": seed,
        "input_ids_count": input_len,
        "extra_server_flags": list(extra_server_flags or []),
        "extra_env": {str(k): str(v) for k, v in (extra_env or {}).items()},
    }
    result = orchestrator.run_wrap(
        out_dir=out_dir,
        server_cmd=server_cmd_to_run,
        mode="native" if native else ("nsys" if nsys else "smoke"),
        tp=tp,
        gpus=gpus,
        base_gpu_id=0,
        gpu_id_step=1,
        host="127.0.0.1",
        port=port,
        model_path=model_path,
        model_path_requested=requested_model,
        model_path_note=note,
        ready_timeout=ready_timeout,
        baseline_seconds=baseline_seconds,
        idle_seconds=idle_seconds,
        post_exit_seconds=post_exit_seconds,
        request_callback=orchestrator.smoke_request_callback,
        callback_context={
            "smoke_inputs": inputs,
            "max_new_tokens": max_new_tokens,
            "request_timeout": request_timeout,
        },
        request_inputs_file=inputs,
        env_overrides=env_overrides,
        params_override=params_override,
        server_extra_info={
            "native": native_info,
            "nsys": nsys_info,
            "gpu_preflight": gpu_preflight,
            "run_label": run_label,
            "cache_root": str(Path(cache_root).resolve()) if cache_root else None,
        },
        cache_root=cache_root,
        shutdown_timeout=900.0 if nsys else 60.0,
    )
    # Export nsys sqlite after report is finalized
    if nsys:
        rep = Path(nsys_info["report"])
        sqlite = Path(nsys_info["sqlite"])
        if rep.exists():
            export_log = out_dir / "nsys_export.log"
            with open(export_log, "w", encoding="utf-8") as lf:
                proc = subprocess.run(
                    [
                        "nsys",
                        "export",
                        "--type",
                        "sqlite",
                        "--force-overwrite=true",
                        "--output",
                        str(sqlite),
                        str(rep),
                    ],
                    stdout=lf,
                    stderr=subprocess.STDOUT,
                    timeout=1800,
                )
            nsys_info["export_returncode"] = proc.returncode
            nsys_info["sqlite_size"] = sqlite.stat().st_size if sqlite.exists() else 0
        else:
            nsys_info["export_returncode"] = None
            nsys_info["error"] = "nsys report missing"
    native_result = None
    if native:
        if build_report and (out_dir / "native" / "raw").exists():
            commit = common.git_info()
            native_result = native_report.emit_native_outputs(
                run_dir=out_dir,
                out_dir=out_dir / "native",
                run_id=(common.read_json(out_dir / "manifest.json", {}) or {}).get("run_id") or out_dir.name,
                model=model_path,
                tp=tp,
                gpus=gpus,
                raw_dir=out_dir / "native" / "raw",
                run_meta={
                    "native": native_info,
                    "git": commit,
                    "model_requested": requested_model,
                    "model_used": model_path,
                },
            )
    meta = {
        "out_dir": str(out_dir),
        "native": native_info,
        "nsys": nsys_info,
        "run_result": {k: v for k, v in result.items() if k != "manifest"},
        "gpu_uuids": uuids,
        "created_wall_ns": time.time_ns(),
    }
    if native_result:
        meta["native_summary"] = native_result["summary"]
    try:
        (out_dir / "experiment_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    except Exception:
        pass
    return meta


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Run SGLang smoke with native CUPTI attribution / nsys")
    p.add_argument("--out", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--tp", type=int, default=2)
    p.add_argument("--gpus", required=True)
    p.add_argument("--native", action="store_true")
    p.add_argument("--nsys", action="store_true")
    p.add_argument("--cache-root", default=None)
    p.add_argument("--extra-env", action="append", default=[])
    p.add_argument("--extra-flag", action="append", default=[])
    p.add_argument("--disable-cuda-graph", action="store_true")
    p.add_argument("--disable-custom-all-reduce", action="store_true")
    p.add_argument("--attention-backend", default=None)
    p.add_argument("--run-label", default=None)
    p.add_argument("--model-note", default=None)
    p.add_argument("--ready-timeout", type=float, default=900.0)
    p.add_argument("--request-timeout", type=float, default=1800.0)
    p.add_argument("--no-report", action="store_true")
    args = p.parse_args(argv)
    gpus = [int(x) for x in args.gpus.split(",") if x.strip()] if args.gpus else list(range(args.tp))
    extra_env = {}
    for item in args.extra_env:
        if "=" in item:
            k, v = item.split("=", 1)
            extra_env[k] = v
    meta = run_sglang_experiment(
        out_dir=args.out,
        model_path=args.model,
        tp=args.tp,
        gpus=gpus,
        native=args.native,
        nsys=args.nsys,
        extra_server_flags=args.extra_flag,
        extra_env=extra_env,
        cuda_graph_enabled=not args.disable_cuda_graph,
        disable_custom_all_reduce=args.disable_custom_all_reduce,
        attention_backend=args.attention_backend,
        cache_root=args.cache_root,
        ready_timeout=args.ready_timeout,
        request_timeout=args.request_timeout,
        run_label=args.run_label,
        model_note=args.model_note,
        build_report=not args.no_report,
    )
    print(json.dumps({"out_dir": meta["out_dir"], "run_status": meta["run_result"].get("status"), "native": meta.get("native_summary", {}).get("totals")}, indent=2))
    return 0 if meta["run_result"].get("status") == "completed" else 1


if __name__ == "__main__":
    sys.exit(main())
