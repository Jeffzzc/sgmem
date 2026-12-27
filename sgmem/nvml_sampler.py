"""Standalone NVML sampler process for sgmem.

Device memory is sampled on a dedicated 10 ms loop; process enumeration runs on
a separate daemon thread so slow NVML process queries cannot stall the 10 ms
memory sampling cadence. Actual intervals are always recorded in nvml.csv.
"""

from __future__ import annotations

import argparse
import csv
import json
import signal
import sys
import threading
import time
from pathlib import Path

from sgmem import common

_STOP_EVENT = threading.Event()


def _handle_stop(signum, frame):
    _STOP_EVENT.set()


def _read_pid_map(out_dir: Path) -> dict:
    mapping = {}
    try:
        for path in out_dir.glob("rank*.proc.json"):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                pid = data.get("pid")
                rank = data.get("rank", data.get("tp_rank"))
                if pid is not None:
                    mapping[int(pid)] = {
                        "rank": rank,
                        "logical_device": data.get("local_gpu_id"),
                    }
            except Exception:
                continue
    except Exception:
        pass
    return mapping


def _proc_name(pid: int) -> str:
    try:
        return Path(f"/proc/{pid}/comm").read_text(encoding="utf-8").strip()
    except Exception:
        return ""


def _pynvml_fn(name):
    try:
        import pynvml

        return getattr(pynvml, name, None)
    except Exception:
        return None


def _process_loop(out_dir: Path, handles, gpus_meta, proc_file, counters, proc_period_s):
    writer = csv.writer(proc_file)
    try:
        writer.writerow(
            [
                "mono_ns",
                "wall_ns",
                "gpu_index",
                "uuid",
                "pid",
                "used_bytes",
                "process_name",
                "rank",
                "logical_device",
            ]
        )
        proc_file.flush()
        while not _STOP_EVENT.wait(proc_period_s):
            now_p = time.monotonic_ns()
            wall_p = time.time_ns()
            pid_map = _read_pid_map(out_dir)
            rows = 0
            for h, gmeta in zip(handles, gpus_meta):
                idx = gmeta["index"]
                uuid = gmeta["uuid"]
                seen_pids = {}
                for fn in (
                    _pynvml_fn("nvmlDeviceGetComputeRunningProcesses"),
                    _pynvml_fn("nvmlDeviceGetGraphicsRunningProcesses"),
                ):
                    if fn is None:
                        continue
                    try:
                        procs = fn(h)
                    except Exception:
                        procs = []
                    for p in procs:
                        pid = int(p.pid)
                        used = int(getattr(p, "usedGpuMemory", 0) or 0)
                        if pid not in seen_pids or used > seen_pids[pid]:
                            seen_pids[pid] = used
                for pid, used in sorted(seen_pids.items()):
                    pm = pid_map.get(pid) or {}
                    writer.writerow(
                        [
                            now_p,
                            wall_p,
                            idx,
                            uuid,
                            pid,
                            used,
                            _proc_name(pid),
                            pm.get("rank", ""),
                            pm.get("logical_device", ""),
                        ]
                    )
                    rows += 1
            if rows:
                proc_file.flush()
            counters["proc_rows"] += rows
    except Exception:
        try:
            import traceback

            with (out_dir / "nvml_sampler_errors.log").open("a", encoding="utf-8") as f:
                f.write(traceback.format_exc())
        except Exception:
            pass


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="sgmem NVML sampler")
    parser.add_argument("--out", required=True)
    parser.add_argument("--gpus", default="")
    parser.add_argument("--uuids", default="")
    parser.add_argument("--interval-ms", type=float, default=10.0)
    parser.add_argument("--proc-interval-ms", type=float, default=100.0)
    args = parser.parse_args(argv)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    import pynvml

    signal.signal(signal.SIGTERM, _handle_stop)
    signal.signal(signal.SIGINT, _handle_stop)

    pynvml.nvmlInit()
    meta = {
        "nvml_version": None,
        "driver_version": None,
        "cuda_driver_version": None,
        "driver_reserved_supported": False,
        "driver_reserved_note": "pynvml binding exposes total/free/used only; no reserved field",
        "interval_ms": args.interval_ms,
        "proc_interval_ms": args.proc_interval_ms,
        "proc_thread_isolated": True,
        "gpus": [],
        "started_mono_ns": time.monotonic_ns(),
        "started_wall_ns": time.time_ns(),
    }
    handles = []
    try:
        meta["nvml_version"] = pynvml.nvmlSystemGetNVMLVersion()
        meta["driver_version"] = pynvml.nvmlSystemGetDriverVersion()
        try:
            meta["cuda_driver_version"] = pynvml.nvmlSystemGetCudaDriverVersion_v2()
        except Exception:
            meta["cuda_driver_version"] = pynvml.nvmlSystemGetCudaDriverVersion()
        if args.uuids:
            for u in [x.strip() for x in args.uuids.split(",") if x.strip()]:
                handles.append(pynvml.nvmlDeviceGetHandleByUUID(u.encode()))
        else:
            indices = [int(x) for x in args.gpus.split(",") if x.strip()]
            for idx in indices:
                handles.append(pynvml.nvmlDeviceGetHandleByIndex(idx))
        for handle in handles:
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            idx = int(pynvml.nvmlDeviceGetIndex(handle))
            reserved = getattr(mem, "reserved", None)
            if reserved is not None:
                meta["driver_reserved_supported"] = True
            try:
                major, minor = pynvml.nvmlDeviceGetCudaComputeCapability(handle)
            except Exception:
                major, minor = None, None
            meta["gpus"].append(
                {
                    "index": idx,
                    "uuid": str(pynvml.nvmlDeviceGetUUID(handle)),
                    "name": str(pynvml.nvmlDeviceGetName(handle)),
                    "total_bytes": int(mem.total),
                    "free_bytes": int(mem.free),
                    "used_bytes": int(mem.used),
                    "driver_reserved_bytes": int(reserved) if reserved is not None else None,
                    "compute_capability": [major, minor],
                }
            )
        common.atomic_write_json(out_dir / "nvml_meta.json", meta)
        nvml_file = (out_dir / "nvml.csv").open("w", encoding="utf-8", newline="")
        proc_file = (out_dir / "nvml_processes.csv").open("w", encoding="utf-8", newline="")
        nvml_writer = csv.writer(nvml_file)
        nvml_writer.writerow(
            [
                "mono_ns",
                "wall_ns",
                "gpu_index",
                "uuid",
                "total_bytes",
                "free_bytes",
                "used_bytes",
                "driver_reserved_bytes",
                "interval_ns",
            ]
        )
        nvml_file.flush()
        counters = {"nvml_rows": 0, "proc_rows": 0, "sample_seq": 0}
        proc_thread = threading.Thread(
            target=_process_loop,
            args=(
                out_dir,
                handles,
                meta["gpus"],
                proc_file,
                counters,
                args.proc_interval_ms / 1000.0,
            ),
            daemon=True,
            name="sgmem-nvml-proc",
        )
        proc_thread.start()
        sample_period_ns = int(args.interval_ms * 1_000_000)
        start_mono = time.monotonic_ns()
        next_sample = start_mono
        prev_sample = {}
        last_flush = start_mono
        while not _STOP_EVENT.is_set():
            now = time.monotonic_ns()
            if now >= next_sample:
                wall = time.time_ns()
                for h, gmeta in zip(handles, meta["gpus"]):
                    try:
                        mem = pynvml.nvmlDeviceGetMemoryInfo(h)
                        idx = gmeta["index"]
                        uuid = gmeta["uuid"]
                        prev = prev_sample.get(idx)
                        interval = (now - prev) if prev is not None else ""
                        prev_sample[idx] = now
                        reserved = getattr(mem, "reserved", None)
                        nvml_writer.writerow(
                            [
                                now,
                                wall,
                                idx,
                                uuid,
                                int(mem.total),
                                int(mem.free),
                                int(mem.used),
                                int(reserved) if reserved is not None else "",
                                interval,
                            ]
                        )
                        counters["nvml_rows"] += 1
                    except Exception:
                        continue
                counters["sample_seq"] += 1
                next_sample += sample_period_ns
                if next_sample <= now:
                    # Skip missed slots instead of bursting; actual interval_ns records the gap.
                    next_sample = now + sample_period_ns
            now_f = time.monotonic_ns()
            if now_f - last_flush >= 100_000_000:
                nvml_file.flush()
                last_flush = now_f
            sleep_ns = next_sample - time.monotonic_ns()
            if sleep_ns > 0:
                time.sleep(min(sleep_ns / 1e9, 0.005))
        _STOP_EVENT.set()
        proc_thread.join(timeout=2.0)
        nvml_file.flush()
        nvml_file.close()
        try:
            proc_file.flush()
            proc_file.close()
        except Exception:
            pass
        common.atomic_write_json(
            out_dir / "nvml_stop.json",
            {
                "stopped_mono_ns": time.monotonic_ns(),
                "stopped_wall_ns": time.time_ns(),
                "nvml_rows": counters["nvml_rows"],
                "proc_rows": counters["proc_rows"],
                "sample_seq": counters["sample_seq"],
                "interval_ms_requested": args.interval_ms,
                "proc_interval_ms_requested": args.proc_interval_ms,
                "proc_thread_isolated": True,
            },
        )
    finally:
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
