"""In-worker probe for SGLang memory observation.

Injected via sitecustomize + runtime monkeypatching. It never modifies SGLang
source and never keeps tensor references: only metadata (addresses, sizes,
shapes, dtypes, frames) is stored.
"""

from __future__ import annotations

import ctypes
import itertools
import json
import os
import sys
import time
import traceback
import weakref
from collections import defaultdict
from pathlib import Path

from sgmem import analysis, common

_STATE = None
_PID = None
_STEP_HEADER = None


def _step_columns() -> list[str]:
    return [
        "run_id",
        "rank",
        "pid",
        "step_idx",
        "window_idx",
        "phase",
        "forward_mode",
        "is_prefill",
        "is_decode",
        "num_tokens",
        "extend_tokens",
        "decode_tokens",
        "batch_size",
        "padding",
        "graph_hit",
        "eager",
        "host_ms",
        "stream_ms",
        "wall_start_us",
        "wall_end_us",
        "mono_start_ns",
        "mono_end_ns",
        "rid",
        "kv_used_tokens",
        "kv_used_pages",
        "kv_cached_tokens",
        "kv_free_tokens",
        "allocated",
        "reserved",
        "active",
        "peak_allocated",
        "peak_reserved",
        "peak_active",
        "num_alloc_retries",
        "num_ooms",
        "history_events",
        "history_transient_peak_bytes",
    ]


def _env_enabled() -> bool:
    return os.environ.get("SGMEM_ENABLE", "0") == "1"


def _out_dir() -> Path:
    return Path(os.environ.get("SGMEM_OUT", ""))


_NATIVE_LIB = None
_NATIVE_SCOPE_FN = None
_NATIVE_FLUSH_FN = None
_NATIVE_SCOPE_FAILED = False
_NSYS_FLUSH_DONE = False


def _nsys_flush(reason: str) -> None:
    """Flush Nsight Systems CUDA trace buffers before SGLang kills workers (best effort).

    Only active when the nsys runner explicitly sets SGMEM_NSYS_FLUSH=1; calling
    cudaProfilerStop makes the nsys injection library save buffered CUDA activity
    to the report instead of losing it when workers are SIGKILLed at shutdown.
    """
    global _NSYS_FLUSH_DONE
    if _NSYS_FLUSH_DONE or os.environ.get("SGMEM_NSYS_FLUSH", "0") != "1":
        return
    try:
        import torch

        if torch.cuda.is_initialized():
            torch.cuda.cudart().cudaProfilerStop()
        _NSYS_FLUSH_DONE = True
    except Exception:
        pass


def _native_scope(scope: str) -> None:
    """Emit a semantic scope marker to the native CUPTI collector (best effort)."""
    global _NATIVE_LIB, _NATIVE_SCOPE_FN, _NATIVE_SCOPE_FAILED
    if _NATIVE_SCOPE_FAILED or os.environ.get("SGMEM_CUPTI_ENABLE", "") != "1":
        return
    try:
        if _NATIVE_SCOPE_FN is None:
            lib_path = os.environ.get("SGMEM_CUPTI_LIB", "")
            _NATIVE_LIB = ctypes.CDLL(lib_path) if lib_path else ctypes.CDLL(None)
            fn = _NATIVE_LIB.sgmem_cupti_scope
            fn.argtypes = [ctypes.c_char_p]
            fn.restype = None
            _NATIVE_SCOPE_FN = fn
        _NATIVE_SCOPE_FN(scope.encode("utf-8"))
    except Exception:
        _NATIVE_SCOPE_FAILED = True


def _native_flush(reason: str) -> None:
    """Flush CUPTI activity buffers/raw log at a safe checkpoint (best effort)."""
    global _NATIVE_FLUSH_FN
    if os.environ.get("SGMEM_CUPTI_ENABLE", "") != "1":
        return
    try:
        if _NATIVE_FLUSH_FN is None:
            lib_path = os.environ.get("SGMEM_CUPTI_LIB", "")
            lib = ctypes.CDLL(lib_path) if lib_path else ctypes.CDLL(None)
            fn = lib.sgmem_cupti_flush
            fn.argtypes = [ctypes.c_char_p]
            fn.restype = None
            _NATIVE_FLUSH_FN = fn
        _NATIVE_FLUSH_FN(reason.encode("utf-8"))
    except Exception:
        pass


def log_error(where: str) -> None:
    try:
        out = _out_dir()
        if not str(out):
            return
        common.append_jsonl(
            out / "probe_errors.jsonl",
            {
                "mono_ns": time.monotonic_ns(),
                "wall_ns": time.time_ns(),
                "pid": os.getpid(),
                "where": where,
                "traceback": traceback.format_exc()[-4000:],
            },
        )
    except Exception:
        pass


def _torch():
    import torch

    return torch


def _mem_stats() -> dict | None:
    try:
        torch = _torch()
        if not torch.cuda.is_initialized():
            return None
        s = torch.cuda.memory_stats()
        return {
            "allocated_bytes": int(s.get("allocated_bytes.all.current", 0)),
            "reserved_bytes": int(s.get("reserved_bytes.all.current", 0)),
            "active_bytes": int(s.get("active_bytes.all.current", 0)),
            "requested_bytes": int(s.get("requested_bytes.all.current", 0)),
            "peak_allocated_bytes": int(s.get("allocated_bytes.all.peak", 0)),
            "peak_reserved_bytes": int(s.get("reserved_bytes.all.peak", 0)),
            "peak_active_bytes": int(s.get("active_bytes.all.peak", 0)),
            "peak_requested_bytes": int(s.get("requested_bytes.all.peak", 0)),
            "inactive_split_bytes": int(s.get("inactive_split_bytes.all.current", 0)),
            "num_alloc_retries": int(s.get("num_alloc_retries", 0)),
            "num_ooms": int(s.get("num_ooms", 0)),
            "num_oom_rejections": int(s.get("num_oom_rejections", 0)),
            "num_sync_all_streams": int(s.get("num_sync_all_streams", 0)),
            "num_device_alloc": int(s.get("num_device_alloc", 0)),
            "num_device_free": int(s.get("num_device_free", 0)),
            "segment_alloc_count": int(s.get("segment.all.allocated", 0)),
            "segment_free_count": int(s.get("segment.all.freed", 0)),
        }
    except Exception:
        log_error("_mem_stats")
        return None


def _tensor_meta(tensor) -> dict | None:
    try:
        torch = _torch()
        if not isinstance(tensor, torch.Tensor):
            return None
        if tensor.device.type != "cuda":
            return None
        storage = tensor.untyped_storage()
        sptr = int(storage.data_ptr())
        dptr = int(tensor.data_ptr())
        return {
            "storage_ptr": sptr,
            "storage_nbytes": int(storage.nbytes()),
            "data_ptr": dptr,
            "offset_bytes": int(dptr - sptr),
            "nbytes": int(tensor.nbytes),
            "shape": [int(x) for x in tensor.shape],
            "dtype": str(tensor.dtype),
            "device": str(tensor.device),
        }
    except Exception:
        log_error("_tensor_meta")
        return None


def _storage_record(tensor, *, purpose, section, detail, source, confidence="high",
                    graph_referenced=False, graph_reference_basis=None, names=None,
                    extra=None) -> dict | None:
    meta = _tensor_meta(tensor)
    if meta is None:
        return None
    rec = {
        "purpose": purpose,
        "section": section,
        "detail": detail,
        "names": list(names) if names else [detail],
        "storage_ptr": meta["storage_ptr"],
        "storage_nbytes": meta["storage_nbytes"],
        "data_ptr": meta["data_ptr"],
        "offset_bytes": meta["offset_bytes"],
        "nbytes": meta["nbytes"],
        "shape": meta["shape"],
        "dtype": meta["dtype"],
        "source": source,
        "confidence": confidence,
        "graph_referenced": bool(graph_referenced),
        "graph_reference_basis": graph_reference_basis,
    }
    if extra:
        rec["extra"] = extra
    return rec


class ProbeState:
    def __init__(self, rank: int, pp_rank: int, local_gpu_id: int, server_args):
        self.pid = os.getpid()
        self.run_id = os.environ.get("SGMEM_RUN_ID") or f"run-{int(time.time())}"
        self.rank = int(rank)
        self.pp_rank = int(pp_rank)
        self.local_gpu_id = int(local_gpu_id)
        self.server_args = server_args
        self.cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        self.out_dir = _out_dir()
        self.out_dir.mkdir(parents=True, exist_ok=True)
        token = common.resolve_physical_gpu_token(self.local_gpu_id)
        self.physical_gpu_token = token
        self.physical_gpu_index = token if isinstance(token, int) else None
        self.uuid = None
        self.device_name = None
        self.total_bytes = None
        self._resolve_nvml_identity(token)
        self.events_path = self.out_dir / f"rank{self.rank}_events.jsonl"
        self.steps_path = self.out_dir / f"rank{self.rank}_steps.csv"
        self.seq = 0
        self.step_counter = 0
        self.steps: list[dict] = []
        self.step_events: dict[int, tuple] = {}
        self.context_init_done = False
        self.scheduler_ref = None
        self._scheduler_strong = None
        self.model_runner_ref = None
        self._model_runner_strong = None
        self.scheduler_init_done = False
        self.init_control_seen = False
        self.in_capture = False
        self.ready_done = False
        self.ready_snapshot_mono_ns = None
        self.ready_snapshot_wall_ns = None
        self.startup_peak = {}
        self.post_reset_stats = {}
        self.current_window_start = None
        self.window_idx = 0
        self.window_finalized = True
        self.first_prefill_step_idx = None
        self.arm_prefill = None
        self.arm_prefill_window = None
        self.business_seen = False
        self.last_business_step_mono_ns = None
        self.window_stats = defaultdict(
            lambda: {"max_kv_used_tokens": 0, "max_kv_used_pages": 0.0}
        )
        self.history_enabled = False
        self.history_max_entries = int(
            os.environ.get("SGMEM_HISTORY_MAX_ENTRIES", "200000")
        )
        self.history_start_wall_us = None
        self.hook_handles = []
        self.samples_by_window = defaultdict(list)
        self.graph_replays = {"startup_warmup": 0, "business": 0}
        self.capture_pre_stats = None
        self.capture_delta = None
        self.comm_init_records = []
        self.quiescence_ns = int(os.environ.get("SGMEM_QUIESCENCE_MS", "20")) * 1_000_000
        self.kv_error_logged = False

    def _resolve_nvml_identity(self, token):
        try:
            import pynvml

            pynvml.nvmlInit()
            try:
                if isinstance(token, int):
                    handle = pynvml.nvmlDeviceGetHandleByIndex(token)
                else:
                    handle = pynvml.nvmlDeviceGetHandleByUUID(str(token).encode())
                self.uuid = str(pynvml.nvmlDeviceGetUUID(handle))
                self.device_name = str(pynvml.nvmlDeviceGetName(handle))
                self.total_bytes = int(pynvml.nvmlDeviceGetMemoryInfo(handle).total)
                if self.physical_gpu_index is None:
                    self.physical_gpu_index = int(pynvml.nvmlDeviceGetIndex(handle))
            finally:
                pynvml.nvmlShutdown()
        except Exception:
            log_error("resolve_nvml_identity")

    def write_proc_file(self):
        try:
            common.atomic_write_json(
                self.out_dir / f"rank{self.rank}.proc.json",
                {
                    "run_id": self.run_id,
                    "rank": self.rank,
                    "tp_rank": self.rank,
                    "pp_rank": self.pp_rank,
                    "pid": self.pid,
                    "local_gpu_id": self.local_gpu_id,
                    "physical_gpu_index": self.physical_gpu_index,
                    "uuid": self.uuid,
                    "device_name": self.device_name,
                    "total_bytes": self.total_bytes,
                    "cuda_visible_devices": self.cvd,
                    "hostname": os.uname().nodename,
                    "started_mono_ns": getattr(self, "started_mono_ns", None),
                    "started_wall_ns": getattr(self, "started_wall_ns", None),
                },
            )
            try:
                with open(self.out_dir / "pid_rank.tsv", "a", encoding="utf-8") as pf:
                    pf.write(f"{self.pid} {self.rank}\n")
            except Exception:
                pass
        except Exception:
            log_error("write_proc_file")

    def scheduler(self):
        if self.scheduler_ref is not None:
            try:
                return self.scheduler_ref()
            except Exception:
                return None
        return self._scheduler_strong

    def model_runner(self):
        if self.model_runner_ref is not None:
            try:
                mr = self.model_runner_ref()
                if mr is not None:
                    return mr
            except Exception:
                pass
        scheduler = self.scheduler()
        if scheduler is None:
            return self._model_runner_strong
        try:
            return scheduler.tp_worker.model_runner
        except Exception:
            return self._model_runner_strong


def ensure_state(*, tp_rank=None, gpu_id=None, pp_rank=0, dp_rank=None, server_args=None):
    global _STATE, _PID
    if not _env_enabled() or not str(_out_dir()):
        return None
    pid = os.getpid()
    if _STATE is not None and _PID == pid and _STATE.rank == int(tp_rank if tp_rank is not None else _STATE.rank):
        if server_args is not None and _STATE.server_args is None:
            _STATE.server_args = server_args
        return _STATE
    if _STATE is not None and _PID != pid:
        _STATE = None
    rank = int(tp_rank if tp_rank is not None else 0)
    local_gpu = int(gpu_id if gpu_id is not None else 0)
    state = ProbeState(rank, int(pp_rank or 0), local_gpu, server_args)
    state.started_mono_ns = time.monotonic_ns()
    state.started_wall_ns = time.time_ns()
    _STATE = state
    _PID = pid
    state.write_proc_file()
    _init_steps_file(state)
    cuda_inited = None
    try:
        import torch

        cuda_inited = bool(torch.cuda.is_initialized())
    except Exception:
        pass
    record_event(
        "process_start",
        {
            "cuda_visible_devices": state.cvd,
            "torch_cuda_initialized_at_process_start": cuda_inited,
            "note": "probe itself does not initialize CUDA; SGLang imports may initialize a context before scheduler entry",
        },
    )
    _native_scope("scheduler_process_start")
    return state


def _state():
    return _STATE if _STATE is not None and _PID == os.getpid() else None


def _init_steps_file(state: ProbeState):
    try:
        path = state.steps_path
        if not path.exists():
            common.write_csv_rows(path, _step_columns(), [])
    except Exception:
        log_error("init_steps_file")


def _append_step_row(state: ProbeState, step: dict):
    try:
        import csv

        path = state.steps_path
        needs_header = not path.exists() or path.stat().st_size == 0
        with path.open("a", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(
                f, fieldnames=_step_columns(), extrasaction="ignore"
            )
            if needs_header:
                writer.writeheader()
            writer.writerow({k: _csv_value(step.get(k)) for k in _step_columns()})
            f.flush()
    except Exception:
        log_error("append_step_row")


def _rewrite_steps(state: ProbeState):
    try:
        rows = [
            {k: _csv_value(step.get(k)) for k in _step_columns()}
            for step in state.steps
        ]
        common.write_csv_rows(state.steps_path, _step_columns(), rows)
    except Exception:
        log_error("rewrite_steps")


def _csv_value(value):
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:.6f}"
    return value


def record_event(name: str, detail: dict | None = None, with_stats: bool = True):
    state = _state()
    if state is None:
        return
    try:
        state.seq += 1
        event = {
            "seq": state.seq,
            "run_id": state.run_id,
            "rank": state.rank,
            "pid": state.pid,
            "name": name,
            "mono_ns": time.monotonic_ns(),
            "wall_ns": time.time_ns(),
            "detail": detail or {},
        }
        if with_stats:
            event["mem_stats"] = _mem_stats()
        common.append_jsonl(state.events_path, event)
    except Exception:
        log_error(f"record_event:{name}")


def _kv_usage(state: ProbeState) -> dict:
    scheduler = state.scheduler()
    if scheduler is None:
        return {}
    try:
        mr = state.model_runner()
        pool = getattr(mr, "token_to_kv_pool", None) if mr is not None else None
        alloc = getattr(scheduler, "token_to_kv_pool_allocator", None)
        if alloc is None and mr is not None:
            alloc = getattr(mr, "token_to_kv_pool_allocator", None)
        if pool is None or alloc is None:
            return {}
        capacity = int(getattr(pool, "size", 0) or 0)
        page_size = int(getattr(alloc, "page_size", 1) or 1)
        available = int(alloc.available_size())
        used = max(capacity - available, 0)
        cached = None
        tree = getattr(scheduler, "tree_cache", None)
        if tree is not None:
            try:
                ev = tree.evictable_size()
                pr = tree.protected_size()
                if isinstance(ev, (list, tuple)):
                    ev = sum(x for x in ev if isinstance(x, (int, float)))
                if isinstance(pr, (list, tuple)):
                    pr = sum(x for x in pr if isinstance(x, (int, float)))
                if isinstance(ev, (int, float)) and isinstance(pr, (int, float)):
                    cached = int(ev + pr)
            except Exception:
                cached = None
        return {
            "capacity_tokens": capacity,
            "page_size": page_size,
            "free_tokens": available,
            "used_tokens": used,
            "used_pages": (used / page_size) if page_size else used,
            "cached_tokens": cached,
        }
    except Exception:
        if not state.kv_error_logged:
            state.kv_error_logged = True
            log_error("_kv_usage")
        return {}


def _kv_summary(scheduler, mr) -> dict:
    summary = {
        "pool_class": None,
        "allocator_class": None,
        "capacity_tokens": None,
        "page_size": None,
        "total_pages": None,
        "available_tokens": None,
        "used_tokens": None,
        "used_pages": None,
        "cached_tokens": None,
        "evictable_tokens": None,
        "protected_tokens": None,
        "max_total_num_tokens_runner": None,
        "max_total_tokens_config": None,
        "layer_num": None,
        "head_num": None,
        "head_dim": None,
        "v_head_dim": None,
        "dtype": None,
        "k_buffer_layers": 0,
        "v_buffer_layers": 0,
        "kv_storage_bytes": None,
        "k_storage_bytes": None,
        "v_storage_bytes": None,
        "radix_cache_enabled": None,
    }
    try:
        if mr is None and scheduler is not None:
            mr = scheduler.tp_worker.model_runner
        pool = getattr(mr, "token_to_kv_pool", None) if mr is not None else None
        alloc = getattr(scheduler, "token_to_kv_pool_allocator", None) if scheduler else None
        if alloc is None and mr is not None:
            alloc = getattr(mr, "token_to_kv_pool_allocator", None)
        if mr is not None:
            summary["max_total_num_tokens_runner"] = getattr(
                mr, "max_total_num_tokens", None
            )
            summary["max_total_tokens_config"] = getattr(
                getattr(mr, "server_args", None), "max_total_tokens", None
            )
        if pool is not None:
            summary["pool_class"] = type(pool).__name__
            summary["capacity_tokens"] = int(getattr(pool, "size", 0) or 0)
            summary["page_size"] = int(getattr(pool, "page_size", 1) or 1)
            if summary["page_size"]:
                summary["total_pages"] = (
                    summary["capacity_tokens"] + summary["page_size"] - 1
                ) // summary["page_size"]
            summary["layer_num"] = getattr(pool, "layer_num", None)
            summary["head_num"] = getattr(pool, "head_num", None)
            summary["head_dim"] = getattr(pool, "head_dim", None)
            summary["v_head_dim"] = getattr(pool, "v_head_dim", None)
            summary["dtype"] = str(getattr(pool, "dtype", None))
            k_seen = set()
            v_seen = set()
            k_bytes = 0
            v_bytes = 0
            k_count = 0
            v_count = 0
            for role, seen in (("k_buffer", k_seen), ("v_buffer", v_seen)):
                bufs = getattr(pool, role, None)
                if bufs is None:
                    continue
                items = bufs if isinstance(bufs, (list, tuple)) else [bufs]
                for t in items:
                    meta = _tensor_meta(t)
                    if meta is None:
                        continue
                    key = (meta["storage_ptr"], meta["storage_nbytes"])
                    if role == "k_buffer":
                        k_count += 1
                    else:
                        v_count += 1
                    if key in seen:
                        continue
                    seen.add(key)
                    if role == "k_buffer":
                        k_bytes += meta["storage_nbytes"]
                    else:
                        v_bytes += meta["storage_nbytes"]
            summary["k_buffer_layers"] = k_count
            summary["v_buffer_layers"] = v_count
            summary["k_storage_bytes"] = k_bytes
            summary["v_storage_bytes"] = v_bytes
            summary["kv_storage_bytes"] = k_bytes + v_bytes
        if alloc is not None:
            summary["allocator_class"] = type(alloc).__name__
            try:
                avail = int(alloc.available_size())
                summary["available_tokens"] = avail
                if summary["capacity_tokens"] is not None:
                    used = max(summary["capacity_tokens"] - avail, 0)
                    summary["used_tokens"] = used
                    if summary["page_size"]:
                        summary["used_pages"] = used / summary["page_size"]
            except Exception:
                log_error("kv_summary_available")
        if scheduler is not None:
            tree = getattr(scheduler, "tree_cache", None)
            summary["radix_cache_enabled"] = not bool(
                getattr(scheduler, "disable_radix_cache", False)
            )
            if tree is not None:
                try:
                    ev = tree.evictable_size()
                    pr = tree.protected_size()
                    summary["evictable_tokens"] = ev
                    summary["protected_tokens"] = pr
                    if isinstance(ev, (int, float)) and isinstance(pr, (int, float)):
                        summary["cached_tokens"] = int(ev + pr)
                except Exception:
                    pass
    except Exception:
        log_error("_kv_summary")
    return summary


def _enumerate_weights(model) -> list[dict]:
    if model is None:
        return []
    by_storage = {}
    order = []

    def add(name, tensor, kind):
        meta = _tensor_meta(tensor)
        if meta is None:
            return
        key = (meta["storage_ptr"], meta["storage_nbytes"])
        if key not in by_storage:
            by_storage[key] = {
                "purpose": "weights" if kind == "parameter" else "persistent_buffer",
                "section": "weights",
                "detail": f"{kind}:{name}",
                "names": [],
                "views": [],
                "storage_ptr": meta["storage_ptr"],
                "storage_nbytes": meta["storage_nbytes"],
                "data_ptr": meta["data_ptr"],
                "offset_bytes": meta["offset_bytes"],
                "nbytes": meta["nbytes"],
                "shape": meta["shape"],
                "dtype": meta["dtype"],
                "source": f"model.named_{kind}s():real_storage",
                "confidence": "high",
                "graph_referenced": False,
                "graph_reference_basis": None,
                "is_tied_or_view": False,
            }
            order.append(key)
        entry = by_storage[key]
        entry["names"].append(name)
        entry["views"].append(
            {
                "name": name,
                "kind": kind,
                "offset_bytes": meta["offset_bytes"],
                "nbytes": meta["nbytes"],
                "shape": meta["shape"],
                "dtype": meta["dtype"],
            }
        )

    try:
        try:
            params = model.named_parameters(remove_duplicate=False)
        except TypeError:
            params = model.named_parameters()
        for name, param in params:
            add(name, param, "parameter")
        try:
            buffers = model.named_buffers(remove_duplicate=False)
        except TypeError:
            buffers = model.named_buffers()
        for name, buf in buffers:
            add(name, buf, "buffer")
    except Exception:
        log_error("_enumerate_weights")
    out = []
    for key in order:
        entry = by_storage[key]
        if len(entry["names"]) > 1:
            entry["is_tied_or_view"] = True
            entry["detail"] = (
                "tied/multi-name storage: " + ", ".join(entry["names"][:6])
            )
        elif entry["views"] and (
            entry["views"][0]["offset_bytes"] > 0
            or entry["views"][0]["nbytes"] < entry["storage_nbytes"]
        ):
            entry["is_tied_or_view"] = True
            entry["detail"] = (
                f"view storage: {entry['names'][0]} offset={entry['views'][0]['offset_bytes']}"
            )
        out.append(entry)
    return out


def _enumerate_kv(scheduler, mr) -> tuple[list[dict], list[dict]]:
    kv_records = []
    metadata_records = []
    if mr is None and scheduler is not None:
        mr = scheduler.tp_worker.model_runner
    pool = getattr(mr, "token_to_kv_pool", None) if mr is not None else None
    if pool is not None:
        for role in ("k_buffer", "v_buffer"):
            bufs = getattr(pool, role, None)
            if bufs is None:
                continue
            items = bufs if isinstance(bufs, (list, tuple)) else [bufs]
            for idx, tensor in enumerate(items):
                rec = _storage_record(
                    tensor,
                    purpose="kv_cache",
                    section="kv",
                    detail=f"{role}[{idx}]",
                    source=f"{type(pool).__name__}.{role}",
                    confidence="high",
                    names=[f"kv.{role}[{idx}]"],
                    extra={"role": role, "layer": idx},
                )
                if rec:
                    kv_records.append(rec)
        for role in ("k_scale_buffer", "v_scale_buffer", "dq_k_buffer", "dq_v_buffer"):
            bufs = getattr(pool, role, None)
            if bufs is None:
                continue
            items = bufs if isinstance(bufs, (list, tuple)) else [bufs]
            for idx, tensor in enumerate(items):
                rec = _storage_record(
                    tensor,
                    purpose="kv_cache",
                    section="kv",
                    detail=f"{role}[{idx}]",
                    source=f"{type(pool).__name__}.{role}",
                    confidence="high",
                    names=[f"kv.{role}[{idx}]"],
                    extra={"role": role, "layer": idx},
                )
                if rec:
                    kv_records.append(rec)
    if scheduler is not None:
        req_pool = getattr(scheduler, "req_to_token_pool", None)
        if req_pool is not None:
            for attr in ("req_to_token", "req_generation"):
                tensor = getattr(req_pool, attr, None)
                rec = _storage_record(
                    tensor,
                    purpose="kv_metadata",
                    section="kv_metadata",
                    detail=f"{type(req_pool).__name__}.{attr}",
                    source=f"scheduler.req_to_token_pool.{attr}",
                    confidence="high",
                    names=[f"req_to_token_pool.{attr}"],
                )
                if rec:
                    metadata_records.append(rec)
        alloc = getattr(scheduler, "token_to_kv_pool_allocator", None)
        if alloc is not None:
            for attr in ("free_pages", "release_pages"):
                tensor = getattr(alloc, attr, None)
                rec = _storage_record(
                    tensor,
                    purpose="kv_metadata",
                    section="kv_metadata",
                    detail=f"{type(alloc).__name__}.{attr}",
                    source=f"scheduler.token_to_kv_pool_allocator.{attr}",
                    confidence="high",
                    names=[f"allocator.{attr}"],
                )
                if rec and rec["storage_nbytes"] > 0:
                    metadata_records.append(rec)
    return kv_records, metadata_records


def _iter_backends(backend, root_name="backend"):
    if backend is None:
        return
    seen = set()

    def walk(obj, path, depth):
        if obj is None or depth > 3 or id(obj) in seen:
            return
        seen.add(id(obj))
        yield path, obj
        for attr in ("prefill_backend", "decode_backend"):
            child = getattr(obj, attr, None)
            if child is None or child is obj:
                continue
            if isinstance(child, (str, int, float, bool, bytes)):
                continue
            yield from walk(child, f"{path}.{attr}", depth + 1)

    yield from walk(backend, f"{root_name}:{type(backend).__name__}", 0)


def _workspace_summary(mr) -> dict:
    out = {
        "backends": [],
        "records": [],
        "gemm_workspace": {
            "status": "NA",
            "evidence": "BF16 dense linear uses PyTorch/cuBLAS; no persistent torch-visible GEMM workspace attribute was found; library-internal workspace is not measurable through torch snapshots",
        },
    }
    if mr is None:
        return out
    try:
        attn = getattr(mr, "attn_backend", None)
        decode_attn = getattr(mr, "decode_attn_backend", None)
        roots = [("attn_backend", attn)]
        if decode_attn is not None and decode_attn is not attn:
            roots.append(("decode_attn_backend", decode_attn))
        seen_backend_ids = set()
        for root_name, backend in roots:
            if backend is None or id(backend) in seen_backend_ids:
                continue
            for path, obj in _iter_backends(backend, root_name):
                seen_backend_ids.add(id(obj))
                cls_name = type(obj).__name__
                found_here = []
                for attr in ("workspace_buffer", "full_cg_prefill_workspace_buffer"):
                    tensor = getattr(obj, attr, None)
                    if tensor is None:
                        continue
                    if cls_name == "FlashInferAttnBackend" and attr == "workspace_buffer":
                        source = (
                            "python/sglang/srt/layers/attention/flashinfer_backend.py:429 "
                            "(get_buffer('flashinfer_workspace'); Qwen3 sets "
                            "SGLANG_FLASHINFER_WORKSPACE_SIZE=512MiB at :393)"
                        )
                        basis = "FlashInfer wrappers pass this buffer to attention kernels; captured decode graph references the same buffer address (out-of-pool)"
                        graph_ref = True
                    elif attr == "full_cg_prefill_workspace_buffer":
                        source = "python/sglang/srt/layers/attention/flashinfer_backend.py:1213"
                        basis = "full-CG prefill workspace (prefill graph disabled in this run)"
                        graph_ref = False
                    else:
                        source = f"introspected {cls_name}.{attr}"
                        basis = None
                        graph_ref = False
                    rec = _storage_record(
                        tensor,
                        purpose="workspace",
                        section="workspace",
                        detail=f"{path}.{attr}",
                        source=source,
                        confidence="high",
                        graph_referenced=graph_ref,
                        graph_reference_basis=basis,
                        names=[f"{path}.{attr}"],
                    )
                    if rec:
                        out["records"].append(rec)
                        found_here.append(rec["detail"])
                entry = {
                    "path": path,
                    "class": cls_name,
                    "workspace_attrs_found": found_here,
                    "prefill_backend_str": getattr(obj, "prefill_backend", None)
                    if isinstance(getattr(obj, "prefill_backend", None), str)
                    else None,
                    "decode_backend_str": getattr(obj, "decode_backend", None)
                    if isinstance(getattr(obj, "decode_backend", None), str)
                    else None,
                }
                if not found_here:
                    entry["note"] = (
                        "no persistent workspace_buffer/full_cg_prefill_workspace_buffer attribute found"
                    )
                out["backends"].append(entry)
        out["attention_backend_str_prefill"] = getattr(
            mr, "prefill_attention_backend_str", None
        )
        out["attention_backend_str_decode"] = getattr(
            mr, "decode_attention_backend_str", None
        )
    except Exception:
        log_error("_workspace_summary")
    return out


def _comm_summary(mr, state: ProbeState) -> dict:
    out = {
        "groups": [],
        "records": [],
        "nccl_note": "NCCL communicators/buffers and CUDA context allocations are external to the torch allocator; no independent measurement, retained in residual E",
    }
    records = []
    if mr is not None:
        seen_groups = set()
        try:
            for group_attr in ("tp_group", "attention_tp_group", "world_group", "pp_group"):
                group = getattr(mr, group_attr, None)
                if group is None or id(group) in seen_groups:
                    continue
                seen_groups.add(id(group))
                ca = getattr(group, "ca_comm", None)
                entry = {
                    "group": group_attr,
                    "group_class": type(group).__name__,
                    "world_size": getattr(group, "world_size", None),
                    "ca_comm_present": ca is not None,
                    "ca_comm_class": type(ca).__name__ if ca is not None else None,
                    "ca_disabled": getattr(ca, "disabled", None) if ca is not None else None,
                    "ca_max_size": getattr(ca, "max_size", None) if ca is not None else None,
                }
                if ca is not None:
                    for tensor_attr in ("rank_data", "buffer", "_symm_tensor", "graph_params", "_push_counter"):
                        tensor = getattr(ca, tensor_attr, None)
                        rec = _storage_record(
                            tensor,
                            purpose="communication",
                            section="communication",
                            detail=f"{group_attr}.ca_comm.{tensor_attr}",
                            source=f"model_runner.{group_attr}.ca_comm.{tensor_attr}",
                            confidence="high",
                            names=[f"comm.{group_attr}.{tensor_attr}"],
                        )
                        if rec:
                            records.append(rec)
                            entry.setdefault("visible_tensors", []).append(
                                {
                                    "attr": tensor_attr,
                                    "storage_ptr": rec["storage_ptr"],
                                    "storage_nbytes": rec["storage_nbytes"],
                                }
                            )
                    entry["external_note"] = (
                        "Check segment overlap and native mapping identity for each local buffer."
                    )
                other = []
                for comm_attr in (
                    "pynccl_comm",
                    "pymscclpp_comm",
                    "torch_symm_mem_comm",
                    "qr_comm",
                ):
                    if getattr(group, comm_attr, None) is not None:
                        other.append(comm_attr)
                if other:
                    entry["other_comms"] = other
                out["groups"].append(entry)
        except Exception:
            log_error("_comm_summary")
    if state is not None:
        records.extend(state.comm_init_records)
    out["records"] = analysis.dedupe_storage_records(records)
    return out


def _logits_sampling_summary(mr) -> dict:
    out = {"logits": [], "sampling": [], "notes": []}
    if mr is None:
        return out
    try:
        gso = getattr(mr, "graph_shared_output", None)
        bufs = getattr(gso, "_logits_buffers", None) if gso is not None else None
        if isinstance(bufs, dict):
            for key, tensor in bufs.items():
                rec = _storage_record(
                    tensor,
                    purpose="logits",
                    section="logits",
                    detail=f"graph_shared_output._logits_buffers[{key}]",
                    source="model_runner.graph_shared_output._logits_buffers",
                    confidence="high",
                    graph_referenced=True,
                    graph_reference_basis="decode graph next_token_logits_buffer is a slice of this storage",
                    names=[f"logits.buffer[{key}]"],
                )
                if rec:
                    out["logits"].append(rec)
        if not out["logits"]:
            out["notes"].append("no persistent logits buffer found on graph_shared_output")
        sampler = getattr(mr, "sampler", None)
        found_sampling = []
        if sampler is not None:
            try:
                for name, value in vars(sampler).items():
                    rec = _storage_record(
                        value,
                        purpose="sampling",
                        section="sampling",
                        detail=f"sampler.{name}",
                        source=f"model_runner.sampler.{name}",
                        confidence="medium",
                        names=[f"sampling.{name}"],
                    )
                    if rec:
                        out["sampling"].append(rec)
                        found_sampling.append(name)
            except Exception:
                log_error("sampling_summary")
        if not found_sampling:
            out["notes"].append(
                "no persistent tensor attributes on sampler; per-request sampling allocations are observed through memory history"
            )
    except Exception:
        log_error("_logits_sampling_summary")
    return out


def _collect_tensor_fields(obj, prefix, out, depth=0, max_depth=3, seen=None):
    if obj is None or depth > max_depth:
        return
    torch = _torch()
    if isinstance(obj, torch.Tensor):
        meta = _tensor_meta(obj)
        if meta is not None:
            out.append({"name": prefix, **meta})
        return
    if isinstance(obj, dict):
        for key, value in obj.items():
            _collect_tensor_fields(
                value, f"{prefix}.{key}", out, depth + 1, max_depth, seen
            )
        return
    if isinstance(obj, (list, tuple)):
        for idx, value in enumerate(obj):
            _collect_tensor_fields(
                value, f"{prefix}[{idx}]", out, depth + 1, max_depth, seen
            )
        return
    if seen is None:
        seen = set()
    if id(obj) in seen:
        return
    seen.add(id(obj))
    cls_name = type(obj).__name__
    if cls_name.startswith("LogitsProcessorOutput") or depth == 0:
        try:
            for key, value in vars(obj).items():
                _collect_tensor_fields(
                    value, f"{prefix}.{key}", out, depth + 1, max_depth, seen
                )
        except TypeError:
            pass


def _static_io_and_graph(mr, state: ProbeState) -> dict:
    out = {
        "records": [],
        "graph": {
            "decode": None,
            "prefill": None,
            "graph_memory_usage": None,
            "graph_time_usage": None,
            "replay_counts": dict(state.graph_replays) if state else None,
            "capture_delta_informational": state.capture_delta if state else None,
            "capture_delta_note": "capture before/after delta is informational only; it is NOT the graph private pool size",
        },
    }
    if mr is None:
        return out
    records = []

    def add_records(prefix, tensors, *, graph_ref, basis):
        for item in tensors:
            storage_key = (item["storage_ptr"], item["storage_nbytes"], item["data_ptr"])
            rec = {
                "purpose": "static_io",
                "section": "static_io",
                "detail": item["name"],
                "names": [item["name"]],
                "storage_ptr": item["storage_ptr"],
                "storage_nbytes": item["storage_nbytes"],
                "data_ptr": item["data_ptr"],
                "offset_bytes": item["offset_bytes"],
                "nbytes": item["nbytes"],
                "shape": item["shape"],
                "dtype": item["dtype"],
                "source": f"{prefix}:{item['name']}",
                "confidence": "high",
                "graph_referenced": bool(graph_ref),
                "graph_reference_basis": basis,
            }
            records.append(rec)

    try:
        eager = getattr(mr, "eager_runner", None)
        if eager is not None:
            reg = getattr(eager, "_eager_registry", None)
            slots = getattr(reg, "_slots", None) if reg is not None else None
            if isinstance(slots, dict):
                tensors = []
                for name, slot in slots.items():
                    buf = getattr(slot, "buffer", None)
                    if buf is not None:
                        meta = _tensor_meta(buf)
                        if meta:
                            tensors.append({"name": f"eager.{name}", **meta})
                add_records(
                    "eager_runner._eager_registry._slots",
                    tensors,
                    graph_ref=False,
                    basis="eager runner static input buffer (not captured by a graph)",
                )
        dec = getattr(mr, "decode_cuda_graph_runner", None)
        if dec is not None and type(dec).__name__ != "EagerRunner":
            info = {
                "runner_class": type(dec).__name__,
                "capture_bs": list(getattr(dec, "capture_bs", []) or []),
                "max_bs": getattr(dec, "max_bs", None),
                "captured_req_width": getattr(dec, "captured_req_width", None),
                "bs": getattr(dec, "bs", None),
                "raw_bs": getattr(dec, "raw_bs", None),
                "backend_class": None,
                "capture_count": None,
                "capture_list": [],
                "pool_handle": None,
            }
            backend = getattr(dec, "backend", None)
            if backend is not None:
                info["backend_class"] = type(backend).__name__
                graphs = getattr(backend, "_graphs", None)
                if isinstance(graphs, dict):
                    info["capture_count"] = len(graphs)
                    info["capture_list"] = [str(k) for k in graphs.keys()]
                pool = getattr(backend, "_pool", None)
                if pool is not None:
                    info["pool_handle"] = (
                        list(pool)
                        if isinstance(pool, (list, tuple))
                        else str(pool)
                    )
                outputs = getattr(backend, "_outputs", None)
                if outputs is not None:
                    tensors = []
                    _collect_tensor_fields(
                        outputs, "decode.outputs", tensors, depth=0, max_depth=3
                    )
                    add_records(
                        "decode_cuda_graph_runner.backend._outputs",
                        tensors,
                        graph_ref=True,
                        basis="static output buffer captured by decode CUDA graph",
                    )
            bufs = getattr(dec, "buffers", None)
            if bufs is not None:
                tensors = []
                _collect_tensor_fields(
                    bufs, "decode.buffers", tensors, depth=0, max_depth=3
                )
                add_records(
                    "decode_cuda_graph_runner.buffers",
                    tensors,
                    graph_ref=True,
                    basis="static input buffer captured by decode CUDA graph",
                )
            registry = getattr(dec, "buffer_registry", None)
            slots = getattr(registry, "_slots", None) if registry is not None else None
            if isinstance(slots, dict):
                tensors = []
                for name, slot in slots.items():
                    buf = getattr(slot, "buffer", None)
                    if buf is not None:
                        meta = _tensor_meta(buf)
                        if meta:
                            tensors.append({"name": f"decode.{name}", **meta})
                add_records(
                    "decode_cuda_graph_runner.buffer_registry._slots",
                    tensors,
                    graph_ref=True,
                    basis="static input buffer captured by decode CUDA graph (registry slot)",
                )
            out["graph"]["decode"] = info
        elif dec is not None:
            out["graph"]["decode"] = {
                "runner_class": type(dec).__name__,
                "disabled": True,
            }
        pre = getattr(mr, "prefill_cuda_graph_runner", None)
        if pre is not None:
            pinfo = {"runner_class": type(pre).__name__, "disabled": type(pre).__name__ == "EagerRunner"}
            if type(pre).__name__ != "EagerRunner":
                pbackend = getattr(pre, "backend", None)
                if pbackend is not None:
                    pgraphs = getattr(pbackend, "_graphs", None)
                    if isinstance(pgraphs, dict):
                        pinfo["capture_count"] = len(pgraphs)
                        pinfo["capture_list"] = [str(k) for k in pgraphs.keys()][:50]
                    ppool = getattr(pbackend, "_pool", None)
                    if ppool is not None:
                        pinfo["pool_handle"] = (
                            list(ppool) if isinstance(ppool, (list, tuple)) else str(ppool)
                        )
            out["graph"]["prefill"] = pinfo
        out["graph"]["graph_memory_usage"] = getattr(mr, "graph_memory_usage", None)
        out["graph"]["graph_time_usage"] = getattr(mr, "graph_time_usage", None)
    except Exception:
        log_error("_static_io_and_graph")
    out["records"] = analysis.dedupe_storage_records(records)
    return out


def build_snapshot(state: ProbeState, scheduler, kind: str, *, full_snapshot=None) -> dict:
    torch = _torch()
    mr = state.model_runner()
    if full_snapshot is not None:
        segments = full_snapshot.get("segments") or []
        allocator_settings = full_snapshot.get("allocator_settings")
    else:
        segments = torch.cuda.memory_snapshot()
        allocator_settings = None
    stats = _mem_stats()
    weights = _enumerate_weights(getattr(mr, "model", None) if mr is not None else None)
    kv_records, kv_metadata = _enumerate_kv(scheduler, mr)
    ws = _workspace_summary(mr)
    comm = _comm_summary(mr, state)
    logits_sampling = _logits_sampling_summary(mr)
    static_graph = _static_io_and_graph(mr, state)
    snapshot = {
        "schema": "sgmem.snapshot.v1",
        "kind": kind,
        "run_id": state.run_id,
        "rank": state.rank,
        "pid": state.pid,
        "tp_rank": state.rank,
        "pp_rank": state.pp_rank,
        "local_gpu_id": state.local_gpu_id,
        "physical_gpu_index": state.physical_gpu_index,
        "gpu_index": state.physical_gpu_index,
        "uuid": state.uuid,
        "device_name": state.device_name,
        "mono_ns": time.monotonic_ns(),
        "wall_ns": time.time_ns(),
        "time_iso": common.iso_utc(),
        "stats": stats,
        "segments": segments,
        "allocator_settings": allocator_settings,
        "storages": {
            "weights": weights,
            "kv": kv_records,
            "kv_metadata": kv_metadata,
            "workspace": ws["records"],
            "logits": logits_sampling["logits"],
            "sampling": logits_sampling["sampling"],
            "communication": comm["records"],
            "static_io": static_graph["records"],
        },
        "kv": _kv_summary(scheduler, mr),
        "workspace": ws,
        "communication": comm,
        "logits_sampling": {
            "notes": logits_sampling["notes"],
            "logits_count": len(logits_sampling["logits"]),
            "sampling_count": len(logits_sampling["sampling"]),
        },
        "attention_backends": ws["backends"],
        "graph": static_graph["graph"],
        "snapshot_meta": {
            "stacks_recorded": False,
            "note": "snapshot itself does not synchronize or allocate device memory",
        },
    }
    return snapshot


def on_scheduler_process_start(**params):
    try:
        if not _env_enabled():
            return
        ensure_state(
            tp_rank=params.get("tp_rank"),
            gpu_id=params.get("gpu_id"),
            pp_rank=params.get("pp_rank"),
            dp_rank=params.get("dp_rank"),
            server_args=params.get("server_args"),
        )
    except Exception:
        log_error("on_scheduler_process_start")


def on_scheduler_init_begin(*, server_args=None, gpu_id=0, tp_rank=0, pp_rank=0, dp_rank=None):
    try:
        state = ensure_state(
            tp_rank=tp_rank,
            gpu_id=gpu_id,
            pp_rank=pp_rank,
            dp_rank=dp_rank,
            server_args=server_args,
        )
        if state is None:
            return
        record_event(
            "scheduler_init_begin",
            {
                "tp_size": getattr(server_args, "tp_size", None),
                "dp_size": getattr(server_args, "dp_size", None),
                "pp_size": getattr(server_args, "pp_size", None),
                "model_path": getattr(server_args, "model_path", None),
                "cuda_visible_devices": state.cvd,
            },
            with_stats=False,
        )
        _native_scope("scheduler_init")
    except Exception:
        log_error("on_scheduler_init_begin")


def on_scheduler_init_end(scheduler):
    try:
        state = _state()
        if state is None:
            return
        try:
            state.scheduler_ref = weakref.ref(scheduler)
        except TypeError:
            state._scheduler_strong = scheduler
        state.scheduler_init_done = True
        kv = _kv_summary(scheduler, state.model_runner())
        record_event(
            "scheduler_init_end",
            {
                "kv_capacity_tokens": kv.get("capacity_tokens"),
                "kv_page_size": kv.get("page_size"),
                "max_total_num_tokens_runner": kv.get("max_total_num_tokens_runner"),
                "kv_storage_bytes": kv.get("kv_storage_bytes"),
            },
        )
    except Exception:
        log_error("on_scheduler_init_end")


def on_event_loop_enter(scheduler):
    try:
        state = _state()
        if state is None or state.scheduler_ref is None:
            return
        record_event("event_loop_start", {})
    except Exception:
        log_error("on_event_loop_enter")


def on_event_loop_exit(scheduler):
    try:
        state = _state()
        if state is None:
            return
        record_event("event_loop_end", {"window_finalized": state.window_finalized})
    except Exception:
        log_error("on_event_loop_exit")


def on_model_runner_init_begin(model_runner):
    try:
        state = _state()
        if state is None:
            return
        try:
            state.model_runner_ref = weakref.ref(model_runner)
        except TypeError:
            state._model_runner_strong = model_runner
        record_event("model_runner_init_begin", {}, with_stats=False)
        _native_scope("model_runner_init")
    except Exception:
        log_error("on_model_runner_init_begin")


def on_model_runner_init_end(model_runner):
    try:
        state = _state()
        if state is None:
            return
        try:
            state.model_runner_ref = weakref.ref(model_runner)
        except TypeError:
            state._model_runner_strong = model_runner
        record_event(
            "model_runner_init_end",
            {
                "model_class": type(getattr(model_runner, "model", None)).__name__,
                "device": getattr(model_runner, "device", None),
            },
        )
    except Exception:
        log_error("on_model_runner_init_end")


def on_set_device_begin(device):
    try:
        state = _state()
        if state is None or state.context_init_done:
            return
        try:
            import torch as _t

            inited_before = bool(_t.cuda.is_initialized())
        except Exception:
            inited_before = None
        record_event(
            "cuda_context_init_begin",
            {
                "device": str(device),
                "torch_cuda_initialized_before_set_device": inited_before,
            },
            with_stats=False,
        )
        _native_scope("cuda_context_init")
    except Exception:
        log_error("on_set_device_begin")


def on_set_device_end(device, device_obj=None):
    try:
        state = _state()
        if state is None or state.context_init_done:
            return
        detail = {"device": str(device)}
        try:
            torch = _torch()
            if device_obj is None:
                device_obj = torch.device(device)
            props = torch.cuda.get_device_properties(device_obj)
            detail["name"] = props.name
            detail["total_memory"] = int(props.total_memory)
            uuid = getattr(props, "uuid", None)
            if uuid is not None:
                detail["torch_uuid"] = str(uuid)
                normalized = common.normalize_uuid(str(uuid))
                if state.uuid and normalized != state.uuid:
                    detail["uuid_mismatch"] = {"resolved_nvml": state.uuid, "torch": normalized}
                else:
                    state.uuid = normalized
            state.device_name = detail.get("name") or state.device_name
            state.total_bytes = detail.get("total_memory") or state.total_bytes
        except Exception:
            log_error("set_device_props")
        state.context_init_done = True
        state.write_proc_file()
        record_event("cuda_context_init_end", detail)
        _native_scope("init_after_context")
    except Exception:
        log_error("on_set_device_end")


def on_comm_init_begin(model_runner):
    try:
        state = _state()
        if state is None:
            return
        ps = getattr(model_runner, "ps", None)
        record_event(
            "comm_init_begin",
            {"tp_size": ps.tp_size if ps is not None else None},
            with_stats=False,
        )
        _native_scope("comm_init")
    except Exception:
        log_error("on_comm_init_begin")


def on_comm_init_end(model_runner):
    try:
        state = _state()
        if state is None:
            return
        detail = {}
        try:
            ps = getattr(model_runner, "ps", None)
            if ps is not None:
                detail = {
                    "tp_rank": getattr(ps, "tp_rank", None),
                    "tp_size": getattr(ps, "tp_size", None),
                    "pp_size": getattr(ps, "pp_size", None),
                }
            tp_group = getattr(model_runner, "tp_group", None)
            if tp_group is not None:
                detail["tp_group_world_size"] = getattr(tp_group, "world_size", None)
        except Exception:
            log_error("comm_init_detail")
        record_event("comm_init_end", detail)
        _native_scope("init_after_comm")
    except Exception:
        log_error("on_comm_init_end")


def on_weight_load_begin(model_runner):
    try:
        state = _state()
        if state is None:
            return
        record_event("weight_load_begin", {})
        _native_scope("weight_load")
    except Exception:
        log_error("on_weight_load_begin")


def on_weight_load_end(model_runner):
    try:
        state = _state()
        if state is None:
            return
        model = getattr(model_runner, "model", None)
        detail = {"model_class": type(model).__name__}
        try:
            detail["named_parameter_count"] = sum(1 for _ in model.named_parameters())
        except Exception:
            pass
        record_event("weight_load_end", detail)
        _native_scope("init_after_weight_load")
    except Exception:
        log_error("on_weight_load_end")


def on_kv_pool_alloc_begin(model_runner):
    try:
        state = _state()
        if state is None:
            return
        record_event("kv_pool_alloc_begin", {})
        _native_scope("kv_pool_alloc")
    except Exception:
        log_error("on_kv_pool_alloc_begin")


def on_kv_pool_alloc_end(model_runner):
    try:
        state = _state()
        if state is None:
            return
        kv = _kv_summary(state.scheduler(), model_runner)
        detail = {
            "capacity_tokens": kv.get("capacity_tokens"),
            "page_size": kv.get("page_size"),
            "total_pages": kv.get("total_pages"),
            "k_buffer_layers": kv.get("k_buffer_layers"),
            "v_buffer_layers": kv.get("v_buffer_layers"),
            "kv_storage_bytes": kv.get("kv_storage_bytes"),
            "max_total_num_tokens_runner": kv.get("max_total_num_tokens_runner"),
        }
        record_event("kv_pool_alloc_end", detail)
        record_event("kv_pool_created", detail, with_stats=False)
        _native_scope("init_after_kv_pool")
    except Exception:
        log_error("on_kv_pool_alloc_end")


def on_attn_backend_init_begin(model_runner):
    try:
        state = _state()
        if state is None:
            return
        record_event("attention_backend_init_begin", {})
        _native_scope("attention_backend_init")
    except Exception:
        log_error("on_attn_backend_init_begin")


def on_attn_backend_init_end(model_runner):
    try:
        state = _state()
        if state is None:
            return
        ws = _workspace_summary(model_runner)
        detail = {
            "prefill_backend_str": ws.get("attention_backend_str_prefill"),
            "decode_backend_str": ws.get("attention_backend_str_decode"),
            "workspace_count": len(ws.get("records", [])),
            "workspaces": [
                {
                    "detail": r.get("detail"),
                    "storage_nbytes": r.get("storage_nbytes"),
                    "source": r.get("source"),
                }
                for r in ws.get("records", [])
            ],
            "backends": ws.get("backends"),
        }
        record_event("attention_backend_init_end", detail)
        record_event("workspace_created", detail, with_stats=False)
        _native_scope("init_after_attention_backend")
    except Exception:
        log_error("on_attn_backend_init_end")


def on_cuda_graphs_begin(model_runner):
    try:
        state = _state()
        if state is None:
            return
        scheduler = state.scheduler()
        record_event(
            "graph_capture_begin",
            {
                "prefill_cuda_graph_disabled_note": "prefill graph disable verified from capture snapshot metadata",
            },
        )
        _native_scope("cuda_graph_capture")
        state.capture_pre_stats = _mem_stats()
        try:
            snapshot = build_snapshot(state, scheduler, "pre_capture")
            state.capture_pre_stats = snapshot.get("stats")
            common.atomic_write_json(
                state.out_dir / f"rank{state.rank}_snapshot_pre_capture.json", snapshot
            )
            record_event(
                "pre_capture_snapshot",
                {
                    "file": f"rank{state.rank}_snapshot_pre_capture.json",
                    "stats": snapshot.get("stats"),
                },
                with_stats=False,
            )
        except Exception:
            log_error("pre_capture_snapshot")
        state.in_capture = True
    except Exception:
        log_error("on_cuda_graphs_begin")


def on_cuda_graphs_end(model_runner):
    try:
        state = _state()
        if state is None:
            return
        state.in_capture = False
        _native_scope("cuda_graph_capture_end")
        scheduler = state.scheduler()
        post_stats = _mem_stats()
        delta = None
        if state.capture_pre_stats and post_stats:
            delta = {
                key: int(post_stats.get(key, 0) - state.capture_pre_stats.get(key, 0))
                for key in (
                    "allocated_bytes",
                    "reserved_bytes",
                    "active_bytes",
                    "peak_allocated_bytes",
                    "peak_reserved_bytes",
                )
            }
            delta["note"] = (
                "capture before/after delta is informational only; NOT the graph private pool size"
            )
        state.capture_delta = delta
        graph_summary = {}
        try:
            snapshot = build_snapshot(state, scheduler, "post_capture")
            common.atomic_write_json(
                state.out_dir / f"rank{state.rank}_snapshot_post_capture.json", snapshot
            )
            graph_summary = snapshot.get("graph") or {}
            record_event(
                "post_capture_snapshot",
                {
                    "file": f"rank{state.rank}_snapshot_post_capture.json",
                    "graph": graph_summary,
                    "stats": snapshot.get("stats"),
                },
                with_stats=False,
            )
        except Exception:
            log_error("post_capture_snapshot")
        record_event(
            "graph_capture_end",
            {
                "graph": graph_summary,
                "capture_delta_informational": delta,
            },
        )
    except Exception:
        log_error("on_cuda_graphs_end")


def on_custom_allreduce_init_begin(obj):
    try:
        state = _state()
        if state is None:
            return
        record_event("custom_allreduce_init_begin", {}, with_stats=False)
        _native_scope("custom_allreduce_init")
    except Exception:
        log_error("on_custom_allreduce_init_begin")


def on_custom_allreduce_init_end(obj, state_obj=None):
    try:
        state = _state()
        if state is None:
            return
        records = []
        for tensor_attr in ("rank_data", "buffer", "_symm_tensor", "graph_params", "_push_counter"):
            tensor = getattr(obj, tensor_attr, None)
            rec = _storage_record(
                tensor,
                purpose="communication",
                section="communication",
                detail=f"{type(obj).__name__}.{tensor_attr}",
                source=f"hooks.CustomAllreduce.__init__.{tensor_attr}",
                confidence="high",
                names=[f"comm.CustomAllreduce.{tensor_attr}"],
            )
            if rec:
                records.append(rec)
                state.comm_init_records.append(rec)
        # Record local storage only. Peer IPC addresses do not own physical bytes.
        local = {r["detail"]: r["storage_ptr"] for r in records}
        rank = getattr(obj, "rank", None)
        for name in ("meta_ptrs", "buffer_ptrs"):
            ptrs = getattr(obj, name, None)
            if ptrs and isinstance(rank, int) and 0 <= rank < len(ptrs):
                local[name] = int(getattr(ptrs[rank], "value", ptrs[rank]))
        detail = {
            "class": type(obj).__name__,
            "local_storage": local,
            "visible_tensor_bytes": [r["storage_nbytes"] for r in records],
            "max_size": getattr(obj, "max_size", None),
            "world_size": getattr(obj, "world_size", None),
            "rank": getattr(obj, "rank", None),
            "disabled": getattr(obj, "disabled", None),
            "external_note": "Join local storage addresses with CUDA allocations and VMM mappings before counting.",
        }
        record_event("custom_allreduce_init_end", detail)
    except Exception:
        log_error("on_custom_allreduce_init_end")
    finally:
        _native_scope("init_after_custom_allreduce")


def _install_prefill_hooks(state: ProbeState, mr):
    if mr is None:
        return []
    model = getattr(mr, "model", None)
    if model is None:
        return []
    handles = []
    suffixes = ("qkv_proj", "gate_up_proj")

    def make_hook(module_name, module_type):
        def hook(module, inputs, output):
            try:
                _on_module_output(state, module_name, module_type, output)
            except Exception:
                log_error("module_output_hook")

        return hook

    try:
        for name, module in model.named_modules():
            if not name:
                continue
            last = name.rsplit(".", 1)[-1]
            if last not in suffixes:
                continue
            handles.append(
                module.register_forward_hook(make_hook(name, type(module).__name__))
            )
    except Exception:
        log_error("install_prefill_hooks")
    return handles


def _extract_tensors(obj, out, depth=0):
    if obj is None or depth > 2:
        return
    torch = _torch()
    if isinstance(obj, torch.Tensor):
        out.append(obj)
    elif isinstance(obj, (tuple, list)):
        for item in obj:
            _extract_tensors(item, out, depth + 1)
    elif isinstance(obj, dict):
        for item in obj.values():
            _extract_tensors(item, out, depth + 1)


def _on_module_output(state: ProbeState, module_name: str, module_type: str, output):
    if state.arm_prefill is None or not state.ready_done or state.in_capture:
        return
    if len(state.samples_by_window[state.window_idx]) > 1000:
        return
    torch = _torch()
    try:
        if torch.cuda.is_initialized() and torch.cuda.is_current_stream_capturing():
            return
    except Exception:
        pass
    tensors = []
    _extract_tensors(output, tensors)
    for tensor in tensors[:1]:
        meta = _tensor_meta(tensor)
        if meta is None:
            continue
        state.samples_by_window[state.window_idx].append(
            {
                "purpose": "activation",
                "module_name": module_name,
                "module_type": module_type,
                "layer_index": _layer_index(module_name),
                "step_idx": state.arm_prefill,
                "window_idx": state.window_idx,
                "wall_us": time.time_ns() // 1000,
                "source": "module_forward_hook",
                "confidence": "high",
                "numel": int(tensor.numel()),
                "nbytes": meta["nbytes"],
                "shape": meta["shape"],
                "dtype": meta["dtype"],
                "device": meta["device"],
                "data_ptr": meta["data_ptr"],
                "storage_data_ptr": meta["storage_ptr"],
                "storage_nbytes": meta["storage_nbytes"],
            }
        )


def _layer_index(module_name: str):
    for part in module_name.split("."):
        if part.isdigit():
            return int(part)
    return None


def on_forward_batch_begin(tp_worker, batch=None, forward_batch=None):
    try:
        state = _state()
        if state is None:
            return None
        maybe_process_control_before_step(state)
        if state.ready_done and state.window_finalized:
            _begin_new_window(state)
        mode = None
        if batch is not None:
            mode = getattr(batch, "forward_mode", None)
        if mode is None and forward_batch is not None:
            mode = getattr(forward_batch, "forward_mode", None)
        mode_name = getattr(mode, "name", str(mode)) if mode is not None else "UNKNOWN"
        is_extend = bool(mode.is_extend()) if hasattr(mode, "is_extend") else (mode_name in ("EXTEND", "MIXED", "SPLIT_PREFILL", "TARGET_VERIFY", "DLLM_EXTEND"))
        is_decode = bool(mode.is_decode()) if hasattr(mode, "is_decode") else (mode_name == "DECODE")
        input_ids = getattr(batch, "input_ids", None) if batch is not None else None
        if input_ids is None and forward_batch is not None:
            input_ids = getattr(forward_batch, "input_ids", None)
        num_tokens = int(input_ids.shape[0]) if hasattr(input_ids, "shape") else 0
        batch_size = 0
        rid = ""
        if batch is not None:
            reqs = getattr(batch, "reqs", None) or []
            batch_size = len(reqs)
            if reqs:
                rid = str(getattr(reqs[0], "rid", ""))[:120]
        elif forward_batch is not None:
            batch_size = int(getattr(forward_batch, "batch_size", 0) or 0)
        if is_decode:
            decode_tokens = num_tokens
            extend_tokens = 0
        elif is_extend:
            decode_tokens = 0
            raw_ext = getattr(batch, "extend_num_tokens", None) if batch is not None else None
            if raw_ext is None and forward_batch is not None:
                raw_ext = getattr(forward_batch, "extend_num_tokens", None)
            extend_tokens = int(raw_ext) if raw_ext is not None else num_tokens
        else:
            decode_tokens = 0
            extend_tokens = 0
        phase = "business" if state.ready_done else "startup_warmup"
        if phase == "startup_warmup":
            _native_scope("startup_warmup")
        elif is_decode:
            _native_scope("business_decode")
        elif is_extend:
            _native_scope("business_prefill")
        else:
            _native_scope("business_other")
        state.step_counter += 1
        step_idx = state.step_counter
        kv_before = _kv_usage(state)
        if (
            phase == "business"
            and is_extend
            and state.first_prefill_step_idx is None
        ):
            state.first_prefill_step_idx = step_idx
            state.arm_prefill = step_idx
            state.arm_prefill_window = state.window_idx
            record_event(
                "eager_prefill_arm",
                {
                    "step_idx": step_idx,
                    "forward_mode": mode_name,
                    "window_idx": state.window_idx,
                },
                with_stats=False,
            )
        ev_start = None
        ev_end = None
        try:
            torch = _torch()
            if (
                torch.cuda.is_initialized()
                and not state.in_capture
                and not torch.cuda.is_current_stream_capturing()
            ):
                ev_start = torch.cuda.Event(enable_timing=True)
                ev_end = torch.cuda.Event(enable_timing=True)
                ev_start.record()
        except Exception:
            log_error("cuda_event_begin")
            ev_start = None
            ev_end = None
        ctx = {
            "state_pid": state.pid,
            "step_idx": step_idx,
            "window_idx": state.window_idx,
            "phase": phase,
            "forward_mode": mode_name,
            "is_prefill": is_extend,
            "is_decode": is_decode,
            "num_tokens": num_tokens,
            "extend_tokens": extend_tokens,
            "decode_tokens": decode_tokens,
            "batch_size": batch_size,
            "rid": rid,
            "kv_before": kv_before,
            "ev_start": ev_start,
            "ev_end": ev_end,
            "wall_start_us": time.time_ns() // 1000,
            "mono_start_ns": time.monotonic_ns(),
            "perf_start_ns": time.perf_counter_ns(),
        }
        return ctx
    except Exception:
        log_error("on_forward_batch_begin")
        return None


def on_forward_batch_end(ctx, result=None, error_text=None):
    try:
        state = _state()
        if state is None or ctx is None or ctx.get("state_pid") != state.pid:
            return
        perf_end_ns = time.perf_counter_ns()
        wall_end_us = time.time_ns() // 1000
        mono_end_ns = time.monotonic_ns()
        if ctx.get("ev_end") is not None:
            try:
                ctx["ev_end"].record()
            except Exception:
                log_error("cuda_event_end")
        if state.arm_prefill == ctx["step_idx"]:
            state.arm_prefill = None
        graph_hit = bool(getattr(result, "can_run_cuda_graph", False)) if result is not None else False
        padding = 0
        if graph_hit and ctx["is_decode"]:
            mr = state.model_runner()
            runner = getattr(mr, "decode_cuda_graph_runner", None) if mr is not None else None
            if runner is not None:
                gbs = getattr(runner, "bs", None)
                rbs = getattr(runner, "raw_bs", None)
                if isinstance(gbs, int) and isinstance(rbs, int):
                    padding = max(gbs - rbs, 0)
                elif isinstance(gbs, int):
                    padding = max(gbs - int(ctx["batch_size"]), 0)
        kv_after = _kv_usage(state)
        stats = _mem_stats() or {}
        step = {
            "run_id": state.run_id,
            "rank": state.rank,
            "pid": state.pid,
            "step_idx": ctx["step_idx"],
            "window_idx": ctx["window_idx"],
            "phase": ctx["phase"],
            "forward_mode": ctx["forward_mode"],
            "is_prefill": ctx["is_prefill"],
            "is_decode": ctx["is_decode"],
            "num_tokens": ctx["num_tokens"],
            "extend_tokens": ctx["extend_tokens"],
            "decode_tokens": ctx["decode_tokens"],
            "batch_size": ctx["batch_size"],
            "padding": padding,
            "graph_hit": graph_hit,
            "eager": not graph_hit,
            "host_ms": (perf_end_ns - ctx["perf_start_ns"]) / 1e6,
            "stream_ms": None,
            "wall_start_us": ctx["wall_start_us"],
            "wall_end_us": wall_end_us,
            "mono_start_ns": ctx["mono_start_ns"],
            "mono_end_ns": mono_end_ns,
            "rid": ctx["rid"],
            "kv_used_tokens": kv_after.get("used_tokens"),
            "kv_used_pages": kv_after.get("used_pages"),
            "kv_cached_tokens": kv_after.get("cached_tokens"),
            "kv_free_tokens": kv_after.get("free_tokens"),
            "allocated": stats.get("allocated_bytes"),
            "reserved": stats.get("reserved_bytes"),
            "active": stats.get("active_bytes"),
            "peak_allocated": stats.get("peak_allocated_bytes"),
            "peak_reserved": stats.get("peak_reserved_bytes"),
            "peak_active": stats.get("peak_active_bytes"),
            "num_alloc_retries": stats.get("num_alloc_retries"),
            "num_ooms": stats.get("num_ooms"),
            "history_events": None,
            "history_transient_peak_bytes": None,
        }
        state.steps.append(step)
        state.step_events[step["step_idx"]] = (ctx.get("ev_start"), ctx.get("ev_end"))
        _append_step_row(state, step)
        if ctx["phase"] == "business":
            state.business_seen = True
            state.last_business_step_mono_ns = time.monotonic_ns()
            win = state.window_stats[ctx["window_idx"]]
            try:
                if kv_after.get("used_tokens") is not None:
                    win["max_kv_used_tokens"] = max(
                        win["max_kv_used_tokens"], int(kv_after["used_tokens"])
                    )
                if kv_after.get("used_pages") is not None:
                    win["max_kv_used_pages"] = max(
                        win["max_kv_used_pages"], float(kv_after["used_pages"])
                    )
            except Exception:
                pass
        name = "prefill_step" if ctx["is_prefill"] else ("decode_step" if ctx["is_decode"] else "step")
        detail = {
            "step_idx": step["step_idx"],
            "window_idx": step["window_idx"],
            "phase": step["phase"],
            "forward_mode": step["forward_mode"],
            "num_tokens": step["num_tokens"],
            "extend_tokens": step["extend_tokens"],
            "decode_tokens": step["decode_tokens"],
            "batch_size": step["batch_size"],
            "padding": step["padding"],
            "graph_hit": step["graph_hit"],
            "host_ms": step["host_ms"],
            "kv_used_tokens": step["kv_used_tokens"],
            "allocated": step["allocated"],
            "reserved": step["reserved"],
            "active": step["active"],
            "peak_allocated": step["peak_allocated"],
        }
        if error_text:
            detail["error"] = str(error_text)[:2000]
        record_event(name, detail, with_stats=False)
    except Exception:
        log_error("on_forward_batch_end")


def on_decode_graph_replay():
    try:
        state = _state()
        if state is None:
            return
        phase = "business" if state.ready_done else "startup_warmup"
        state.graph_replays[phase] = state.graph_replays.get(phase, 0) + 1
    except Exception:
        log_error("on_decode_graph_replay")


def maybe_process_control_before_step(state: ProbeState):
    try:
        if not state.ready_done and (state.out_dir / "control" / "ready").exists():
            scheduler = state.scheduler()
            if scheduler is not None:
                _process_ready(state, scheduler)
    except Exception:
        log_error("maybe_process_control_before_step")


def on_on_idle_begin(scheduler):
    try:
        state = _state()
        if state is None:
            return
        if not state.ready_done:
            if (state.out_dir / "control" / "ready").exists():
                _process_ready(state, scheduler)
            return
        if (
            state.business_seen
            and not state.window_finalized
            and state.last_business_step_mono_ns is not None
        ):
            try:
                fully_idle = bool(scheduler.is_fully_idle())
            except Exception:
                fully_idle = False
            elapsed = time.monotonic_ns() - state.last_business_step_mono_ns
            if fully_idle and elapsed >= state.quiescence_ns:
                _process_request_end(state, scheduler)
    except Exception:
        log_error("on_on_idle_begin")


def _process_ready(state: ProbeState, scheduler) -> None:
    if state.ready_done:
        return
    torch = _torch()
    if not torch.cuda.is_initialized():
        log_error("process_ready_cuda_not_initialized")
        return
    record_event("ready_control_detected", {}, with_stats=False)
    _native_scope("ready_snapshot")
    mr = state.model_runner()
    full = None
    try:
        full = torch.cuda.memory._snapshot()
    except Exception:
        log_error("ready_snapshot_full")
    snapshot = build_snapshot(state, scheduler, "ready", full_snapshot=full)
    snapshot["startup_peak_stats"] = snapshot.get("stats")
    snapshot["peak_reset_not_yet"] = True
    common.atomic_write_json(state.out_dir / f"rank{state.rank}_snapshot_ready.json", snapshot)
    state.startup_peak = snapshot.get("stats") or {}
    state.current_window_start = {
        "segments": snapshot.get("segments") or [],
        "stats": snapshot.get("stats"),
        "mono_ns": snapshot.get("mono_ns"),
    }
    try:
        torch.cuda.reset_peak_memory_stats()
    except Exception:
        log_error("reset_peak_memory_stats")
    state.post_reset_stats = _mem_stats() or {}
    record_event(
        "peak_reset",
        {
            "startup_peak": state.startup_peak,
            "post_reset_stats": state.post_reset_stats,
        },
    )
    max_entries = state.history_max_entries
    try:
        torch.cuda.memory._record_memory_history(
            enabled="all",
            context="all",
            stacks="python",
            max_entries=max_entries,
            clear_history=True,
        )
        state.history_enabled = True
        state.history_start_wall_us = time.time_ns() // 1000
    except Exception:
        log_error("record_memory_history_start")
        state.history_enabled = False
    record_event(
        "history_start",
        {
            "enabled": state.history_enabled,
            "max_entries": max_entries,
            "context": "all",
            "stacks": "python",
            "clear_history": True,
        },
        with_stats=False,
    )
    try:
        state.hook_handles = _install_prefill_hooks(state, mr)
    except Exception:
        log_error("install_prefill_hooks_call")
    state.ready_done = True
    state.window_idx = 1
    state.window_finalized = False
    state.business_seen = False
    state.first_prefill_step_idx = None
    state.arm_prefill = None
    state.ready_snapshot_mono_ns = snapshot.get("mono_ns")
    state.ready_snapshot_wall_ns = snapshot.get("wall_ns")
    record_event(
        "ready",
        {
            "snapshot_file": f"rank{state.rank}_snapshot_ready.json",
            "startup_peak_allocated_bytes": state.startup_peak.get("peak_allocated_bytes"),
            "startup_peak_reserved_bytes": state.startup_peak.get("peak_reserved_bytes"),
            "post_reset_allocated_bytes": state.post_reset_stats.get("allocated_bytes"),
            "post_reset_reserved_bytes": state.post_reset_stats.get("reserved_bytes"),
            "history_enabled": state.history_enabled,
            "history_max_entries": max_entries,
            "hook_count": len(state.hook_handles),
            "kv": snapshot.get("kv"),
            "graph": snapshot.get("graph"),
        },
        with_stats=False,
    )
    _native_flush("ready")
    common.atomic_write_json(
        state.out_dir / f"rank{state.rank}.ready.ack",
        {
            "rank": state.rank,
            "pid": state.pid,
            "uuid": state.uuid,
            "gpu_index": state.physical_gpu_index,
            "mono_ns": time.monotonic_ns(),
            "wall_ns": time.time_ns(),
            "ready_snapshot_mono_ns": state.ready_snapshot_mono_ns,
            "startup_peak_allocated_bytes": state.startup_peak.get("peak_allocated_bytes"),
            "startup_peak_reserved_bytes": state.startup_peak.get("peak_reserved_bytes"),
            "history_enabled": state.history_enabled,
            "history_max_entries": max_entries,
            "kv_capacity_tokens": (snapshot.get("kv") or {}).get("capacity_tokens"),
            "snapshot_file": f"rank{state.rank}_snapshot_ready.json",
        },
    )


def _begin_new_window(state: ProbeState):
    try:
        state.window_idx += 1
        state.window_finalized = False
        state.business_seen = False
        state.first_prefill_step_idx = None
        state.arm_prefill = None
        state.last_business_step_mono_ns = None
        torch = _torch()
        if torch.cuda.is_initialized():
            full = torch.cuda.memory._snapshot()
            state.current_window_start = {
                "segments": full.get("segments") or [],
                "stats": _mem_stats(),
                "mono_ns": time.monotonic_ns(),
            }
            state.history_start_wall_us = time.time_ns() // 1000
            state.history_max_entries = int(
                os.environ.get("SGMEM_HISTORY_MAX_ENTRIES", "200000")
            )
            try:
                torch.cuda.memory._record_memory_history(
                    enabled="all",
                    context="all",
                    stacks="python",
                    max_entries=state.history_max_entries,
                    clear_history=True,
                )
                state.history_enabled = True
            except Exception:
                log_error("begin_new_window_history")
                state.history_enabled = False
            state.hook_handles = _install_prefill_hooks(state, state.model_runner())
        record_event(
            "window_begin",
            {
                "window_idx": state.window_idx,
                "history_enabled": state.history_enabled,
                "max_entries": state.history_max_entries,
            },
            with_stats=False,
        )
    except Exception:
        log_error("_begin_new_window")


def _process_request_end(state: ProbeState, scheduler) -> None:
    _native_scope("request_end")
    if state.window_finalized:
        return
    torch = _torch()
    if not torch.cuda.is_initialized():
        return
    record_event("request_end_sync_begin", {}, with_stats=False)
    try:
        torch.cuda.synchronize()
    except Exception:
        log_error("request_end_synchronize")
    record_event("request_end_sync_end", {}, with_stats=False)
    window_idx = state.window_idx
    window_steps = [s for s in state.steps if s.get("window_idx") == window_idx]
    for step in state.steps:
        pair = state.step_events.get(step["step_idx"])
        if pair and pair[0] is not None and pair[1] is not None:
            try:
                step["stream_ms"] = float(pair[0].elapsed_time(pair[1]))
            except Exception:
                step["stream_ms"] = None
    full = None
    raw_traces = []
    try:
        full = torch.cuda.memory._snapshot()
        raw_traces = full.get("device_traces") or []
    except Exception:
        log_error("request_end_snapshot_full")
    end_wall_us = time.time_ns() // 1000
    snapshot = build_snapshot(state, scheduler, "request_end", full_snapshot=full)
    end_stats = snapshot.get("stats") or {}
    snapshot["startup_peak_stats"] = state.startup_peak
    snapshot["post_reset_stats"] = state.post_reset_stats
    snapshot["window_idx"] = window_idx
    snapshot["request_end_wall_us"] = end_wall_us
    snapshot["peaks_since_reset"] = {
        "peak_allocated_bytes": end_stats.get("peak_allocated_bytes"),
        "peak_reserved_bytes": end_stats.get("peak_reserved_bytes"),
        "peak_active_bytes": end_stats.get("peak_active_bytes"),
        "baseline_allocated_bytes": state.post_reset_stats.get("allocated_bytes"),
        "baseline_reserved_bytes": state.post_reset_stats.get("reserved_bytes"),
        "baseline_active_bytes": state.post_reset_stats.get("active_bytes"),
        "peak_allocated_delta_bytes": (
            int(end_stats.get("peak_allocated_bytes", 0))
            - int(state.post_reset_stats.get("allocated_bytes", 0))
        ),
        "peak_reserved_delta_bytes": (
            int(end_stats.get("peak_reserved_bytes", 0))
            - int(state.post_reset_stats.get("reserved_bytes", 0))
        ),
        "peak_active_delta_bytes": (
            int(end_stats.get("peak_active_bytes", 0))
            - int(state.post_reset_stats.get("active_bytes", 0))
        ),
    }
    samples = list(state.samples_by_window.get(window_idx, []))
    artifacts = {"events": [], "summary": {}, "step_peaks": {}, "samples": samples}
    try:
        artifacts = analysis.build_history_artifacts(
            start_segments=(state.current_window_start or {}).get("segments"),
            end_segments=snapshot.get("segments"),
            raw_traces=raw_traces,
            steps=window_steps,
            samples=samples,
            max_entries=state.history_max_entries,
            start_wall_us=state.history_start_wall_us,
            end_wall_us=end_wall_us,
        )
    except Exception:
        log_error("build_history_artifacts")
    for step in window_steps:
        sp = artifacts.get("step_peaks", {}).get(str(step["step_idx"]))
        if sp:
            step["history_events"] = sp.get("event_count")
            step["history_transient_peak_bytes"] = sp.get("transient_peak_bytes")
    snapshot["history_summary"] = artifacts.get("summary") or {}
    snapshot["activation_evidence"] = {
        "samples": artifacts.get("samples") or [],
        "first_eager_prefill": (artifacts.get("summary") or {}).get(
            "first_eager_prefill"
        ),
        "note": "activation evidence is from module forward hooks + torch memory history; transient peaks are history-replay live-bytes peaks, not forward-return diffs",
    }
    snapshot["window_stats"] = dict(state.window_stats.get(window_idx, {}))
    record_event(
        "peaks_since_reset",
        snapshot["peaks_since_reset"],
        with_stats=False,
    )
    suffix = "" if window_idx == 1 else f"_w{window_idx}"
    try:
        common.atomic_write_json(
            state.out_dir / f"rank{state.rank}{suffix}_snapshot_request_end.json",
            snapshot,
        )
    except Exception:
        log_error("write_request_end_snapshot")
    try:
        with (
            state.out_dir / f"rank{state.rank}{suffix}_history.jsonl"
        ).open("w", encoding="utf-8") as f:
            for ev in artifacts.get("events", []):
                f.write(json.dumps(common.sanitize(ev), ensure_ascii=True) + "\n")
            f.flush()
            os.fsync(f.fileno())
    except Exception:
        log_error("write_history_jsonl")
    try:
        common.atomic_write_json(
            state.out_dir / f"rank{state.rank}{suffix}_history_meta.json",
            {
                "run_id": state.run_id,
                "rank": state.rank,
                "pid": state.pid,
                "window_idx": window_idx,
                **artifacts.get("summary", {}),
                "start_snapshot_summary": analysis.summarize_segments(
                    (state.current_window_start or {}).get("segments")
                ),
                "end_snapshot_summary": analysis.summarize_segments(
                    snapshot.get("segments")
                ),
                "history_start_wall_us": state.history_start_wall_us,
                "history_end_wall_us": end_wall_us,
            },
        )
    except Exception:
        log_error("write_history_meta")
    try:
        torch.cuda.memory._record_memory_history(enabled=None)
        state.history_enabled = False
    except Exception:
        log_error("record_memory_history_stop")
    for handle in state.hook_handles:
        try:
            handle.remove()
        except Exception:
            pass
    state.hook_handles = []
    _rewrite_steps(state)
    record_event(
        "history_stop",
        {
            "event_count": (artifacts.get("summary") or {}).get("event_count"),
            "truncated": (artifacts.get("summary") or {}).get("truncated"),
        },
        with_stats=False,
    )
    state.window_finalized = True
    record_event(
        "request_end",
        {
            "window_idx": window_idx,
            "snapshot_file": f"rank{state.rank}{suffix}_snapshot_request_end.json",
            "history_file": f"rank{state.rank}{suffix}_history.jsonl",
            "history_summary": {
                k: (artifacts.get("summary") or {}).get(k)
                for k in (
                    "event_count",
                    "truncated",
                    "history_complete",
                    "request_release_events",
                    "replay",
                )
            },
            "peaks_since_reset": snapshot["peaks_since_reset"],
            "kv": snapshot.get("kv"),
            "graph_replay_counts": (snapshot.get("graph") or {}).get(
                "replay_counts"
            ),
            "activation_samples_count": len(artifacts.get("samples") or []),
        },
    )
    _native_flush("request_end")
    _nsys_flush("request_end")
    try:
        common.atomic_write_json(
            state.out_dir / f"rank{state.rank}{suffix}.request_end.ack",
            {
                "rank": state.rank,
                "pid": state.pid,
                "uuid": state.uuid,
                "gpu_index": state.physical_gpu_index,
                "window_idx": window_idx,
                "mono_ns": time.monotonic_ns(),
                "wall_ns": time.time_ns(),
                "snapshot_mono_ns": snapshot.get("mono_ns"),
                "snapshot_file": f"rank{state.rank}{suffix}_snapshot_request_end.json",
                "history_file": f"rank{state.rank}{suffix}_history.jsonl",
                "history_meta_file": f"rank{state.rank}{suffix}_history_meta.json",
                "history_event_count": (artifacts.get("summary") or {}).get(
                    "event_count"
                ),
                "history_truncated": (artifacts.get("summary") or {}).get(
                    "truncated"
                ),
                "history_verified": (
                    (artifacts.get("summary") or {})
                    .get("verification", {})
                    .get("matched")
                ),
            },
        )
    except Exception:
        log_error("write_request_end_ack")


def finalize_on_exit():
    try:
        state = _state()
        if state is None:
            return
        _native_scope("exit")
        record_event("probe_exit", {"window_finalized": state.window_finalized}, with_stats=False)
        for handle in state.hook_handles:
            try:
                handle.remove()
            except Exception:
                pass
        state.hook_handles = []
    except Exception:
        log_error("finalize_on_exit")
