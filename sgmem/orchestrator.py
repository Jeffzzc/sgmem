"""Wrap/smoke orchestration: NVML baseline, server launch with injected
worker probes, readiness handshake, single request driver, graceful shutdown."""

from __future__ import annotations

import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

from sgmem import common

_SMOKE_FIXED_FLAGS = [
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
    "--cuda-graph-backend-prefill",
    "disabled",
    "--cuda-graph-backend-decode",
    "full",
    "--cuda-graph-bs-decode",
    "1",
    "--cuda-graph-max-bs-decode",
    "1",
]


def parse_server_cmd_flags(cmd: list[str]) -> dict:
    out = {
        "tp_size": 1,
        "dp_size": 1,
        "pp_size": 1,
        "base_gpu_id": 0,
        "gpu_id_step": 1,
        "host": "127.0.0.1",
        "port": 30000,
        "model_path": None,
        "flags": {},
    }
    aliases = {
        "--tp-size": "tp_size",
        "--tp": "tp_size",
        "--tensor-parallel-size": "tp_size",
        "--dp-size": "dp_size",
        "--pp-size": "pp_size",
        "--base-gpu-id": "base_gpu_id",
        "--gpu-id-step": "gpu_id_step",
        "--host": "host",
        "--port": "port",
        "--model-path": "model_path",
        "--model": "model_path",
    }
    i = 0
    while i < len(cmd):
        token = str(cmd[i])
        name = token
        value = None
        if token.startswith("--") and "=" in token:
            name, value = token.split("=", 1)
        if name in aliases:
            key = aliases[name]
            if value is None and i + 1 < len(cmd) and not str(cmd[i + 1]).startswith("--"):
                value = str(cmd[i + 1])
                i += 1
            if value is not None:
                out["flags"][name] = value
                if key in ("tp_size", "dp_size", "pp_size", "base_gpu_id", "gpu_id_step", "port"):
                    try:
                        out[key] = int(value)
                    except ValueError:
                        pass
                else:
                    out[key] = value
        i += 1
    return out


def _physical_gpu_tokens(tp, base_gpu_id, gpu_id_step, explicit_gpus=None):
    if explicit_gpus is not None:
        return list(explicit_gpus)
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    parts = [p.strip() for p in cvd.split(",") if p.strip()] if cvd else []
    tokens = []
    for rank in range(tp):
        logical = base_gpu_id + rank * gpu_id_step
        token = parts[logical] if parts and logical < len(parts) else str(logical)
        if token.startswith("GPU-"):
            tokens.append(token)
        else:
            try:
                tokens.append(int(token))
            except ValueError:
                tokens.append(token)
    return tokens


def check_gpu_requirements(gpus: list[int], *, allow_busy: bool = False) -> dict:
    info = common.nvml_driver_and_gpus(indices=gpus)
    if info.get("error"):
        raise RuntimeError(f"NVML preflight failed: {info['error']}")
    found = {g["index"]: g for g in info["gpus"]}
    missing = [g for g in gpus if g not in found]
    if missing:
        raise RuntimeError(f"requested GPUs not visible via NVML: {missing}")
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if "CUDA_VISIBLE_DEVICES" in os.environ and not cvd:
        raise RuntimeError("CUDA_VISIBLE_DEVICES hides all devices")
    if cvd:
        tokens = [p.strip() for p in cvd.split(",") if p.strip()]
        numeric_visible = set()
        uuid_visible = set()
        for tok in tokens:
            if tok.startswith("GPU-"):
                uuid_visible.add(tok)
            else:
                try:
                    numeric_visible.add(int(tok))
                except ValueError:
                    pass
        if not (numeric_visible or uuid_visible):
            raise RuntimeError(f"unsupported CUDA_VISIBLE_DEVICES={cvd!r}")
        if numeric_visible or uuid_visible:
            for g in gpus:
                if g not in numeric_visible and found[g]["uuid"] not in uuid_visible:
                    raise RuntimeError(
                        f"GPU {g} is not in CUDA_VISIBLE_DEVICES={cvd!r}; refusing to bypass isolation"
                    )
    busy = []
    try:
        import pynvml

        pynvml.nvmlInit()
        try:
            for g in gpus:
                handle = pynvml.nvmlDeviceGetHandleByIndex(g)
                procs = pynvml.nvmlDeviceGetComputeRunningProcesses(handle)
                for p in procs:
                    used = int(getattr(p, "usedGpuMemory", 0) or 0)
                    if used > 0:
                        busy.append({"gpu": g, "pid": int(p.pid), "used_bytes": used})
        finally:
            pynvml.nvmlShutdown()
    except Exception as exc:
        if not allow_busy:
            raise RuntimeError("cannot confirm GPU availability") from exc
    info["busy_processes"] = busy
    if busy and not allow_busy:
        raise RuntimeError(
            f"requested GPUs have active compute processes: {busy}; pass --allow-busy to override"
        )
    return info


def _start_nvml_sampler(out_dir: Path, tokens: list, interval_ms=10.0, proc_interval_ms=100.0):
    env = os.environ.copy()
    pp = [str(common.REPO_ROOT)]
    if env.get("PYTHONPATH"):
        pp.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(pp)
    cmd = [
        sys.executable,
        "-m",
        "sgmem.nvml_sampler",
        "--out",
        str(out_dir),
        "--interval-ms",
        str(interval_ms),
        "--proc-interval-ms",
        str(proc_interval_ms),
    ]
    if all(isinstance(t, int) for t in tokens):
        cmd += ["--gpus", ",".join(str(t) for t in tokens)]
    else:
        cmd += ["--uuids", ",".join(str(t) for t in tokens)]
    log_path = out_dir / "nvml_sampler.log"
    logf = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(
        cmd, env=env, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True
    )
    meta = None
    deadline = time.monotonic() + 15.0
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            break
        meta = common.read_json(out_dir / "nvml_meta.json")
        if meta:
            break
        time.sleep(0.02)
    if meta is None:
        _stop_nvml_sampler(proc, out_dir)
        raise RuntimeError(
            f"NVML sampler failed to start: {(out_dir / 'nvml_sampler.log').read_text(errors='ignore')[-1000:]}"
        )
    return proc, meta, log_path


def _stop_nvml_sampler(proc, out_dir: Path) -> dict:
    if proc is None:
        return {}
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except Exception:
                proc.kill()
            try:
                proc.wait(timeout=5)
            except Exception:
                pass
    return common.read_json(out_dir / "nvml_stop.json", default={}) or {}


def _log_contains(path: Path, marker: str) -> bool:
    try:
        return marker in path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return False


def _log_tail(path: Path, lines: int = 60) -> str:
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
        return "\n".join(text.splitlines()[-lines:])
    except Exception:
        return ""


def _wait_for_ready(proc, log_path: Path, url: str, timeout: float):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return {
                "ready": False,
                "reason": "process_exit_before_ready",
                "exit_code": proc.returncode,
                "log_tail": _log_tail(log_path),
            }
        if _log_contains(log_path, common.READY_LOG_MARKER):
            http_status = None
            http_error = None
            try:
                import requests

                r = requests.get(url + "/ready", timeout=2)
                http_status = r.status_code
            except Exception as exc:
                http_error = f"{type(exc).__name__}: {exc}"
            return {
                "ready": True,
                "reason": "log_marker",
                "ready_mono_ns": time.monotonic_ns(),
                "http_ready_status": http_status,
                "http_ready_error": http_error,
            }
        time.sleep(0.05)
    return {
        "ready": False,
        "reason": "timeout",
        "timeout_s": timeout,
        "log_tail": _log_tail(log_path),
    }


def _wait_for_acks(out_dir: Path, kind: str, ranks: list[int], timeout: float) -> dict:
    deadline = time.monotonic() + timeout
    found = {}
    while True:
        for r in ranks:
            if r in found:
                continue
            suffix = ".ready.ack" if kind == "ready" else ".request_end.ack"
            path = out_dir / f"rank{r}{suffix}"
            data = common.read_json(path)
            if data:
                found[r] = data
        if len(found) == len(ranks):
            return {"all_found": True, "acks": found, "missing": []}
        if time.monotonic() >= deadline:
            missing = [r for r in ranks if r not in found]
            return {"all_found": False, "acks": found, "missing": missing}
        time.sleep(0.05)


def _pick_free_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


def _terminate_server(proc, log_path: Path, timeout=60.0):
    info = {"forced": False, "signals": []}
    if proc.poll() is not None:
        info["exit_code"] = proc.returncode
        return info
    try:
        proc.send_signal(signal.SIGTERM)
        info["signals"].append("SIGTERM:main")
    except Exception:
        pass
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            info["exit_code"] = proc.returncode
            return info
        time.sleep(0.05)
    info["forced"] = True
    info["signals"].append("timeout")
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(proc.pid, sig)
            info["signals"].append(f"{sig.name}:pgid")
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        try:
            proc.wait(timeout=10 if sig == signal.SIGTERM else 5)
            info["exit_code"] = proc.returncode
            return info
        except subprocess.TimeoutExpired:
            continue
    info["exit_code"] = proc.poll()
    return info


def _collect_rank_files(out_dir: Path) -> list[dict]:
    ranks = {}
    for path in sorted(out_dir.glob("rank*.proc.json")):
        data = common.read_json(path)
        if not data:
            continue
        rank = int(data.get("rank", data.get("tp_rank", -1)))
        entry = ranks.setdefault(rank, {"rank": rank})
        entry.update(
            {
                "pid": data.get("pid"),
                "pp_rank": data.get("pp_rank"),
                "local_gpu_id": data.get("local_gpu_id"),
                "gpu_index": data.get("physical_gpu_index"),
                "uuid": data.get("uuid"),
                "device_name": data.get("device_name"),
                "total_bytes": data.get("total_bytes"),
            }
        )
    for r, entry in ranks.items():
        ready = common.read_json(out_dir / f"rank{r}.ready.ack")
        if ready:
            entry["ready_ack"] = ready
            if not entry.get("uuid") and ready.get("uuid"):
                entry["uuid"] = ready.get("uuid")
            if entry.get("gpu_index") is None:
                entry["gpu_index"] = ready.get("gpu_index")
        end = common.read_json(out_dir / f"rank{r}.request_end.ack")
        if end:
            entry["request_end_ack"] = end
    return [ranks[k] for k in sorted(ranks)]


def _compact_meta_info(meta_info) -> dict | None:
    if not isinstance(meta_info, dict):
        return None
    keys = (
        "prompt_tokens",
        "completion_tokens",
        "cached_tokens",
        "e2e_latency",
        "queue_time",
        "prefill_latency",
        "decode_latency",
        "first_token_latency",
        "total_tokens",
        "finish_reason",
        "id",
        "model_path",
    )
    return {k: meta_info.get(k) for k in keys if k in meta_info}


def _write_manifest(out_dir: Path, manifest: dict):
    manifest["updated_wall_ns"] = time.time_ns()
    common.atomic_write_json(out_dir / "manifest.json", manifest)


def _list_artifacts(out_dir: Path) -> list[str]:
    items = []
    for p in sorted(out_dir.iterdir()):
        if p.is_file():
            items.append(p.name)
        elif p.is_dir():
            items.append(p.name + "/")
    return items


def run_wrap(
    *,
    out_dir: str | os.PathLike,
    server_cmd: list[str],
    mode: str = "wrap",
    native=False,
    calibrate=False,
    tp: int | None = None,
    gpus: list[int] | None = None,
    base_gpu_id: int | None = None,
    gpu_id_step: int | None = None,
    host: str | None = None,
    port: int | None = None,
    model_path: str | None = None,
    model_path_requested: str | None = None,
    model_path_note: str | None = None,
    ready_timeout: float = 900.0,
    baseline_seconds: float = 2.0,
    idle_seconds: float = 2.0,
    post_exit_seconds: float = 2.0,
    ready_ack_timeout: float = 180.0,
    request_end_ack_timeout: float = 60.0,
    request_callback=None,
    callback_context: dict | None = None,
    request_inputs_file: dict | None = None,
    env_overrides: dict | None = None,
    params_override: dict | None = None,
    server_extra_info: dict | None = None,
    cache_root: str | os.PathLike | None = None,
    shutdown_timeout: float = 60.0,
) -> dict:
    out_dir = Path(out_dir).resolve()
    if out_dir.exists():
        existing = [p.name for p in out_dir.iterdir() if p.name not in ("lost+found",)]
        if existing:
            raise RuntimeError(
                f"output directory {out_dir} is not empty ({existing[:5]}); choose a fresh --out"
            )
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "control").mkdir(parents=True, exist_ok=True)
    flags = parse_server_cmd_flags(server_cmd)
    tp = int(tp if tp is not None else flags["tp_size"])
    base_gpu = int(base_gpu_id if base_gpu_id is not None else flags["base_gpu_id"])
    gpu_step = int(gpu_id_step if gpu_id_step is not None else flags["gpu_id_step"])
    host = host or flags["host"] or "127.0.0.1"
    port = int(port if port is not None else flags["port"])
    model_path = model_path or flags["model_path"]
    tokens = _physical_gpu_tokens(tp, base_gpu, gpu_step, explicit_gpus=gpus)
    ranks = list(range(tp))
    run_id = f"sgmem-{mode}-{time.strftime('%Y%m%d-%H%M%S', time.gmtime())}-{os.getpid()}"
    runtime = common.collect_runtime_info(model_path=model_path, check_help=False)
    manifest = {
        "schema": "sgmem.manifest.v1",
        "run_id": run_id,
        "mode": mode,
        "created_wall_ns": time.time_ns(),
        "created_utc": common.iso_utc(),
        "command": [sys.executable] + sys.argv,
        "server_cmd": [str(x) for x in server_cmd],
        "server_flags": flags,
        "params": {
            "tp": tp,
            "dp": flags.get("dp_size", 1),
            "pp": flags.get("pp_size", 1),
            "gpus": tokens,
            "host": host,
            "port": port,
            "base_gpu_id": base_gpu,
            "gpu_id_step": gpu_step,
        },
        "model": {
            "requested_path": model_path_requested,
            "used_path": model_path,
            "note": model_path_note,
        },
        "runtime": runtime,
        "status": "starting",
        "timeline": {},
        "ranks": [],
        "request": {},
        "errors": [],
        "artifacts": [],
    }
    if params_override:
        manifest["params"].update(params_override)
    if server_extra_info:
        manifest["server_info"] = server_extra_info
    if request_inputs_file is not None:
        common.atomic_write_json(out_dir / "request_input_ids.json", request_inputs_file)
        manifest["request"]["input"] = {
            k: v for k, v in request_inputs_file.items() if k != "input_ids"
        }
        manifest["request"]["input"]["file"] = "request_input_ids.json"
    _write_manifest(out_dir, manifest)

    sampler_proc = None
    server_proc = None
    log_path = out_dir / "server.log"
    logf = None
    result = {"out_dir": str(out_dir), "status": "failed"}
    try:
        if calibrate and not native:
            raise ValueError("--calibrate requires --native")
        if native:
            from sgmem.native import workflow
            if any(Path(str(arg)).name == "nsys" for arg in server_cmd) or os.getenv("SGMEM_CUPTI_ENABLE") == "1":
                raise ValueError("conflicting profiler or preloaded collector")
            if len(set(tokens)) != tp or len(tokens) != tp:
                raise ValueError("provide one distinct GPU per TP rank")
            if mode == "wrap":
                visible = _physical_gpu_tokens(tp, base_gpu, gpu_step)
                if tokens != visible:
                    raise ValueError("wrap must match the server device order. Set CUDA_VISIBLE_DEVICES before wrap.")
                if "CUDA_VISIBLE_DEVICES" in os.environ:
                    count = len([v for v in os.environ["CUDA_VISIBLE_DEVICES"].split(",") if v.strip()])
                    if base_gpu + (tp - 1) * gpu_step >= count:
                        raise ValueError("TP device indices exceed CUDA_VISIBLE_DEVICES")
            manifest["native"] = workflow.prepare()
            if calibrate:
                if not all(isinstance(t, int) for t in tokens):
                    raise ValueError("calibration requires physical GPU indices")
                devices = check_gpu_requirements(tokens)["gpus"]
                by_index = {d["index"]: d for d in devices}
                workflow.calibrate(out_dir, [by_index[t] for t in tokens], manifest["native"])
                check_gpu_requirements(tokens)
        sampler_proc, nvml_meta, sampler_log = _start_nvml_sampler(out_dir, tokens)
        manifest["nvml"] = {
            "gpus": nvml_meta.get("gpus"),
            "driver_version": nvml_meta.get("driver_version"),
            "cuda_driver_version": nvml_meta.get("cuda_driver_version"),
            "driver_reserved_supported": nvml_meta.get("driver_reserved_supported"),
            "interval_ms": 10.0,
            "proc_interval_ms": 100.0,
        }
        baseline_start = time.monotonic_ns()
        manifest["timeline"]["baseline_start_ns"] = baseline_start
        while time.monotonic_ns() - baseline_start < int(baseline_seconds * 1e9):
            time.sleep(0.02)
        baseline_end = time.monotonic_ns()
        manifest["timeline"]["baseline_end_ns"] = baseline_end
        _write_manifest(out_dir, manifest)

        child_env = os.environ.copy()
        if env_overrides:
            child_env.update({str(k): str(v) for k, v in env_overrides.items()})
        if native:
            devices = nvml_meta["gpus"]
            uuids = [next(d["uuid"] for d in devices if t in (d["index"], d["uuid"])) for t in tokens]
            workflow.inject(child_env, manifest["native"], out_dir, uuids)
        pp_parts = [str(common.REPO_ROOT), str(common.INJECT_DIR)]
        if child_env.get("PYTHONPATH"):
            pp_parts.append(child_env["PYTHONPATH"])
        child_env["PYTHONPATH"] = os.pathsep.join(pp_parts)
        child_env["SGMEM_ENABLE"] = "1"
        child_env["SGMEM_OUT"] = str(out_dir)
        child_env["SGMEM_RUN_ID"] = run_id
        child_env["SGMEM_TP"] = str(tp)
        child_env["SGMEM_HISTORY_MAX_ENTRIES"] = child_env.get(
            "SGMEM_HISTORY_MAX_ENTRIES", "200000"
        )
        child_env["SGMEM_QUIESCENCE_MS"] = child_env.get("SGMEM_QUIESCENCE_MS", "20")
        child_env["PYTHONUNBUFFERED"] = "1"
        cache_root = Path(cache_root).resolve() if cache_root else out_dir / "cache"
        cache_dirs = {
            "sglang": cache_root / "sglang",
            "xdg": cache_root / "xdg",
            "cuda": cache_root / "cuda",
            "triton": cache_root / "sglang" / "triton",
            "inductor": cache_root / "sglang" / "inductor",
        }
        for d in cache_dirs.values():
            d.mkdir(parents=True, exist_ok=True)
        child_env["SGLANG_CACHE_DIR"] = str(cache_dirs["sglang"])
        child_env["SGLANG_JIT_CACHE_DIR"] = str(cache_dirs["sglang"] / "jit")
        child_env["XDG_CACHE_HOME"] = str(cache_dirs["xdg"])
        child_env["CUDA_CACHE_PATH"] = str(cache_dirs["cuda"])
        child_env["TRITON_CACHE_DIR"] = str(cache_dirs["triton"])
        child_env["TORCHINDUCTOR_CACHE_DIR"] = str(cache_dirs["inductor"])
        manifest["cache_dirs"] = {k: str(v) for k, v in cache_dirs.items()}
        _write_manifest(out_dir, manifest)
        logf = log_path.open("w", encoding="utf-8")
        server_proc = subprocess.Popen(
            [str(x) for x in server_cmd],
            env=child_env,
            stdout=logf,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        server_start_ns = time.monotonic_ns()
        manifest["timeline"]["server_start_ns"] = server_start_ns
        manifest["server_pid"] = server_proc.pid
        _write_manifest(out_dir, manifest)

        url = f"http://{host}:{port}"
        ready_info = _wait_for_ready(server_proc, log_path, url, ready_timeout)
        manifest["ready_detection"] = ready_info
        if not ready_info.get("ready"):
            manifest["status"] = "failed"
            manifest["errors"].append(f"server not ready: {ready_info}")
            manifest["timeline"]["server_exit_ns"] = time.monotonic_ns()
            manifest["timeline"]["exit_code"] = server_proc.poll()
            result["status"] = "failed"
            return result
        ready_detected_ns = ready_info["ready_mono_ns"]
        manifest["timeline"]["ready_detected_ns"] = ready_detected_ns
        common.atomic_write_json(
            out_dir / "control" / "ready",
            {
                "run_id": run_id,
                "ready_detected_ns": ready_detected_ns,
                "wall_ns": time.time_ns(),
                "http_ready_status": ready_info.get("http_ready_status"),
            },
        )
        _write_manifest(out_dir, manifest)
        ack_result = _wait_for_acks(out_dir, "ready", ranks, ready_ack_timeout)
        manifest["ready_acks"] = {
            "all_found": ack_result["all_found"],
            "missing": ack_result["missing"],
            "mono_ns": {
                str(r): ack_result["acks"][r].get("mono_ns")
                for r in ack_result["acks"]
            },
        }
        if not ack_result["all_found"]:
            manifest["errors"].append(
                f"ready acks missing for ranks {ack_result['missing']}"
            )
        ready_ack_ref = max(
            [ready_detected_ns]
            + [
                int(a.get("mono_ns") or 0)
                for a in ack_result["acks"].values()
                if a.get("mono_ns")
            ]
        )
        manifest["timeline"]["ready_ack_ns"] = ready_ack_ref
        _write_manifest(out_dir, manifest)

        if request_callback is not None:
            manifest["timeline"]["ready_idle_start_ns"] = ready_ack_ref
            idle_target = ready_ack_ref + int(idle_seconds * 1e9)
            while time.monotonic_ns() < idle_target:
                time.sleep(0.02)
            ready_idle_end_ns = time.monotonic_ns()
            manifest["timeline"]["ready_idle_end_ns"] = ready_idle_end_ns
            _write_manifest(out_dir, manifest)
            ctx = {
                "out_dir": out_dir,
                "url": url,
                "model_path": model_path,
                "tp": tp,
                "gpus": tokens,
                "run_id": run_id,
                "manifest": manifest,
            }
            if callback_context:
                ctx.update(callback_context)
            request_result = request_callback(ctx)
            manifest["request"]["result"] = request_result
            response_ns = int(request_result.get("response_mono_ns") or time.monotonic_ns())
            manifest["timeline"]["request_submit_ns"] = request_result.get(
                "submit_mono_ns"
            )
            manifest["timeline"]["request_response_ns"] = response_ns
            _write_manifest(out_dir, manifest)
            end_acks = _wait_for_acks(
                out_dir, "request_end", ranks, request_end_ack_timeout
            )
            manifest["request_end_acks"] = {
                "all_found": end_acks["all_found"],
                "missing": end_acks["missing"],
                "mono_ns": {
                    str(r): end_acks["acks"][r].get("mono_ns")
                    for r in end_acks["acks"]
                },
            }
            if not end_acks["all_found"]:
                manifest["errors"].append(
                    f"request_end acks missing for ranks {end_acks['missing']}"
                )
            end_ack_ref = max(
                [response_ns]
                + [
                    int(a.get("mono_ns") or 0)
                    for a in end_acks["acks"].values()
                    if a.get("mono_ns")
                ]
            )
            idle_target = end_ack_ref + int(idle_seconds * 1e9)
            while time.monotonic_ns() < idle_target:
                time.sleep(0.02)
            idle_end_ns = time.monotonic_ns()
            manifest["timeline"]["idle_end_ns"] = idle_end_ns
            _write_manifest(out_dir, manifest)
            shutdown_info = _terminate_server(server_proc, log_path, timeout=shutdown_timeout)
            server_exit_ns = time.monotonic_ns()
            manifest["timeline"]["server_exit_ns"] = server_exit_ns
            manifest["timeline"]["exit_code"] = shutdown_info.get("exit_code")
            manifest["shutdown"] = shutdown_info
            status = "completed"
            req_status = request_result.get("http_status")
            if req_status != 200:
                status = "failed"
                manifest["errors"].append(
                    f"request failed: http_status={req_status} error={request_result.get('error')}"
                )
            if not shutdown_info.get("exit_code") in (0, -15, 143, None):
                manifest["errors"].append(
                    f"unexpected server exit code {shutdown_info.get('exit_code')}"
                )
            if shutdown_info.get("forced"):
                manifest["errors"].append("server shutdown was forced")
                if status == "completed":
                    status = "completed_with_forced_shutdown"
            manifest["status"] = status
            result["status"] = status
            post_target = server_exit_ns + int(post_exit_seconds * 1e9)
            while time.monotonic_ns() < post_target:
                time.sleep(0.02)
            manifest["timeline"]["post_exit_end_ns"] = time.monotonic_ns()
        else:
            interrupted = {"value": False}

            def _handle_signal(signum, frame):
                interrupted["value"] = True
                if server_proc.poll() is None:
                    try:
                        os.killpg(server_proc.pid, signal.SIGTERM)
                    except Exception:
                        try:
                            server_proc.terminate()
                        except Exception:
                            pass

            old_term = signal.signal(signal.SIGTERM, _handle_signal)
            old_int = signal.signal(signal.SIGINT, _handle_signal)
            try:
                while server_proc.poll() is None:
                    time.sleep(0.05)
            finally:
                signal.signal(signal.SIGTERM, old_term)
                signal.signal(signal.SIGINT, old_int)
            server_exit_ns = time.monotonic_ns()
            manifest["timeline"]["server_exit_ns"] = server_exit_ns
            manifest["timeline"]["exit_code"] = server_proc.returncode
            manifest["shutdown"] = {
                "exit_code": server_proc.returncode,
                "interrupted": interrupted["value"],
            }
            manifest["status"] = (
                "interrupted" if interrupted["value"] else "completed"
            )
            result["status"] = manifest["status"]
            post_target = server_exit_ns + int(post_exit_seconds * 1e9)
            while time.monotonic_ns() < post_target:
                time.sleep(0.02)
            manifest["timeline"]["post_exit_end_ns"] = time.monotonic_ns()
        _write_manifest(out_dir, manifest)
        return result
    except Exception as exc:
        manifest["status"] = "failed"
        manifest["errors"].append(f"{type(exc).__name__}: {exc}")
        result["status"] = "failed"
        result["error"] = str(exc)
        return result
    finally:
        if logf is not None:
            try:
                logf.flush()
                logf.close()
            except Exception:
                pass
        if server_proc is not None and server_proc.poll() is None:
            try:
                os.killpg(server_proc.pid, signal.SIGTERM)
            except Exception:
                try:
                    server_proc.terminate()
                except Exception:
                    pass
            try:
                server_proc.wait(timeout=10)
            except Exception:
                try:
                    os.killpg(server_proc.pid, signal.SIGKILL)
                except Exception:
                    pass
            if not manifest.get("timeline", {}).get("server_exit_ns"):
                manifest.setdefault("timeline", {})["server_exit_ns"] = time.monotonic_ns()
                manifest.setdefault("timeline", {})["exit_code"] = server_proc.poll()
        sampler_stop = _stop_nvml_sampler(sampler_proc, out_dir)
        if sampler_stop:
            manifest["nvml_stop"] = sampler_stop
        try:
            manifest["ranks"] = _collect_rank_files(out_dir)
            if manifest.get("server_pid"):
                manifest["server_pid"] = manifest["server_pid"]
            manifest["artifacts"] = _list_artifacts(out_dir)
            if manifest.get("status") == "starting":
                manifest["status"] = "failed"
                manifest["errors"].append("run aborted before completion")
            _write_manifest(out_dir, manifest)
        except Exception:
            pass
        try:
            from sgmem import report as report_mod

            report_mod.generate_report(out_dir)
            if native and (out_dir / "native/raw").exists():
                manifest["native_report"] = workflow.rebuild(out_dir, out_dir)
                if manifest["native_report"]["coverage"] == "FAIL":
                    raise RuntimeError("native coverage failed")
            elif native and result["status"] != "failed":
                raise RuntimeError("missing native collector output")
            manifest["artifacts"] = _list_artifacts(out_dir)
            _write_manifest(out_dir, manifest)
        except Exception as exc:
            if native:
                result["status"] = "failed"
                manifest["errors"].append(str(exc))
            manifest.setdefault("report_errors", []).append(
                f"{type(exc).__name__}: {exc}"
            )
            try:
                _write_manifest(out_dir, manifest)
            except Exception:
                pass
        result["manifest"] = manifest


def smoke_request_callback(ctx: dict) -> dict:
    import requests

    out_dir: Path = ctx["out_dir"]
    sm = ctx["smoke_inputs"]
    input_ids = sm["input_ids"]
    sampling = {
        "temperature": 0.0,
        "max_new_tokens": int(ctx.get("max_new_tokens", 128)),
        "ignore_eos": True,
        "sampling_seed": int(sm.get("seed", 42)),
    }
    payload = {"input_ids": input_ids, "sampling_params": sampling}
    url = ctx["url"] + "/generate"
    submit_mono = time.monotonic_ns()
    submit_wall = time.time_ns()
    status = None
    error = None
    data = None
    response_bytes = 0
    try:
        resp = requests.post(url, json=payload, timeout=float(ctx.get("request_timeout", 1800)))
        status = resp.status_code
        response_bytes = len(resp.content)
        if status == 200:
            data = resp.json()
        else:
            error = resp.text[:2000]
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    response_mono = time.monotonic_ns()
    meta_info = None
    text_preview = None
    if isinstance(data, dict):
        meta_info = _compact_meta_info(data.get("meta_info"))
        text = data.get("text")
        text_preview = str(text)[:200] if text is not None else None
    result = {
        "submit_mono_ns": submit_mono,
        "submit_wall_ns": submit_wall,
        "response_mono_ns": response_mono,
        "response_wall_ns": time.time_ns(),
        "http_status": status,
        "error": error,
        "response_bytes": response_bytes,
        "sampling_params": sampling,
        "input_ids_count": len(input_ids),
        "meta_info": meta_info,
        "finish_reason": (meta_info or {}).get("finish_reason"),
        "prompt_tokens": (meta_info or {}).get("prompt_tokens"),
        "completion_tokens": (meta_info or {}).get("completion_tokens"),
        "text_preview": text_preview,
    }
    common.atomic_write_json(out_dir / "request_response.json", result)
    return result


def run_smoke(args) -> dict:
    model_path = str(Path(args.model).resolve()) if Path(args.model).exists() else args.model
    model_info = common.inspect_model_path(model_path)
    if not model_info.get("exists"):
        raise RuntimeError(
            f"model path does not exist: {model_path}. sgmem never silently substitutes models."
        )
    cfg = model_info.get("config") or {}
    gpus = [int(x) for x in args.gpus.split(",") if x.strip()]
    if len(gpus) != args.tp:
        raise RuntimeError(f"--gpus count {len(gpus)} != --tp {args.tp}")
    gpu_preflight = check_gpu_requirements(gpus, allow_busy=getattr(args, "allow_busy", False))
    port = args.port or _pick_free_port("127.0.0.1")
    host = "127.0.0.1"
    server_cmd = [
        sys.executable,
        "-m",
        "sglang.launch_server",
        "--model-path",
        model_path,
        "--host",
        host,
        "--port",
        str(port),
        "--tp-size",
        str(args.tp),
        *_SMOKE_FIXED_FLAGS,
    ]
    inputs = common.generate_request_input_ids(
        model_path, count=args.input_len, seed=args.seed
    )
    out_dir = Path(args.out).resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        raise RuntimeError(f"output directory {out_dir} is not empty")
    params_override = {
        "dtype": "bfloat16",
        "context_length": 4096,
        "max_total_tokens": 8192,
        "max_running_requests": 1,
        "chunked_prefill_size": 1024,
        "cuda_graph_backend_prefill": "disabled",
        "cuda_graph_backend_decode": "full",
        "cuda_graph_bs_decode": [1],
        "cuda_graph_max_bs_decode": 1,
        "max_new_tokens": args.max_new_tokens,
        "temperature": 0,
        "ignore_eos": True,
        "sampling_seed": args.seed,
        "input_ids_seed": args.seed,
        "input_ids_count": args.input_len,
    }
    requested_model_path = args.model
    note = None
    result = run_wrap(
        out_dir=out_dir,
        server_cmd=server_cmd,
        mode="smoke",
        native=getattr(args, "native", False),
        calibrate=getattr(args, "calibrate", False),
        tp=args.tp,
        gpus=gpus,
        base_gpu_id=0,
        gpu_id_step=1,
        host=host,
        port=port,
        model_path=model_path,
        model_path_requested=requested_model_path,
        model_path_note=note,
        ready_timeout=args.ready_timeout,
        baseline_seconds=args.baseline_seconds,
        idle_seconds=args.idle_seconds,
        post_exit_seconds=args.post_exit_seconds,
        request_callback=smoke_request_callback,
        callback_context={
            "smoke_inputs": inputs,
            "max_new_tokens": args.max_new_tokens,
            "request_timeout": args.request_timeout,
        },
        request_inputs_file=inputs,
        env_overrides={
            "CUDA_VISIBLE_DEVICES": ",".join(str(g) for g in gpus),
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        },
        params_override=params_override,
        server_extra_info={
            "model_config_summary": {
                "architectures": cfg.get("architectures"),
                "num_attention_heads": cfg.get("num_attention_heads"),
                "num_key_value_heads": cfg.get("num_key_value_heads"),
                "num_hidden_layers": cfg.get("num_hidden_layers"),
                "hidden_size": cfg.get("hidden_size"),
                "intermediate_size": cfg.get("intermediate_size"),
                "torch_dtype": cfg.get("torch_dtype"),
                "tie_word_embeddings": cfg.get("tie_word_embeddings"),
                "weight_bytes": model_info.get("weight_bytes"),
                "tensor_parallel": model_info.get("tensor_parallel"),
            },
            "gpu_preflight": gpu_preflight,
        },
    )
    return result
