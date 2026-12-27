"""Runtime injection for sgmem: installs a meta-path loader wrapper that
patches SGLang modules after import. No SGLang source files are modified."""

from __future__ import annotations

import functools
import importlib.machinery
import inspect
import json
import os
import sys
import time
import traceback
from pathlib import Path

_PATCH_FUNCS = {}
_PATCHED_MODULES = set()
_FINDER = None


def _log(where: str) -> None:
    try:
        out = os.environ.get("SGMEM_OUT", "")
        if not out:
            return
        path = Path(out) / "probe_errors.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    {
                        "mono_ns": time.monotonic_ns(),
                        "wall_ns": time.time_ns(),
                        "pid": os.getpid(),
                        "where": f"inject:{where}",
                        "traceback": traceback.format_exc()[-3000:],
                    }
                )
                + "\n"
            )
            f.flush()
    except Exception:
        pass


def _probe():
    from sgmem import probe

    return probe


class _PatchingLoader:
    def __init__(self, orig_loader, fullname, patch_fn):
        self._orig = orig_loader
        self._fullname = fullname
        self._patch_fn = patch_fn

    def create_module(self, spec):
        if hasattr(self._orig, "create_module"):
            return self._orig.create_module(spec)
        return None

    def exec_module(self, module):
        self._orig.exec_module(module)
        if self._fullname in _PATCHED_MODULES:
            return
        _PATCHED_MODULES.add(self._fullname)
        try:
            self._patch_fn(module)
        except Exception:
            _log(f"patch:{self._fullname}")

    def __getattr__(self, name):
        return getattr(self._orig, name)


class _PatchingFinder:
    def find_spec(self, fullname, path, target=None):
        patch_fn = _PATCH_FUNCS.get(fullname)
        if patch_fn is None or fullname in _PATCHED_MODULES:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path, target)
        if spec is None or spec.loader is None:
            return None
        spec.loader = _PatchingLoader(spec.loader, fullname, patch_fn)
        return spec


def _wrap(orig, wrapper_factory):
    if getattr(orig, "_sgmem_wrapped", False):
        return orig
    wrapped = wrapper_factory(orig)
    wrapped._sgmem_wrapped = True
    return functools.wraps(orig)(wrapped)


def _patch_torch_set_device():
    import torch

    orig = torch.cuda.set_device
    if getattr(orig, "_sgmem_wrapped", False):
        return

    @functools.wraps(orig)
    def wrapped(device):
        try:
            _probe().on_set_device_begin(device)
        except Exception:
            _log("set_device_begin")
        result = orig(device)
        try:
            _probe().on_set_device_end(device)
        except Exception:
            _log("set_device_end")
        return result

    wrapped._sgmem_wrapped = True
    torch.cuda.set_device = wrapped


def _patch_scheduler_module(mod):
    orig_run = mod.run_scheduler_process
    sig_run = inspect.signature(orig_run)

    def make_run_wrapper(orig):
        @functools.wraps(orig)
        def wrapper(*args, **kwargs):
            try:
                bound = sig_run.bind(*args, **kwargs)
                params = dict(bound.arguments)
                _probe().on_scheduler_process_start(
                    tp_rank=params.get("tp_rank"),
                    gpu_id=params.get("gpu_id"),
                    pp_rank=params.get("pp_rank"),
                    dp_rank=params.get("dp_rank"),
                    server_args=params.get("server_args"),
                )
            except Exception:
                _log("run_scheduler_process_enter")
            try:
                return orig(*args, **kwargs)
            finally:
                try:
                    _probe().finalize_on_exit()
                except Exception:
                    _log("finalize_on_exit")

        return wrapper

    mod.run_scheduler_process = _wrap(orig_run, make_run_wrapper)

    orig_init = mod.Scheduler.__init__
    sig_init = inspect.signature(orig_init)

    def make_init_wrapper(orig):
        @functools.wraps(orig)
        def wrapper(self, *args, **kwargs):
            try:
                bound = sig_init.bind(self, *args, **kwargs)
                params = dict(bound.arguments)
                _probe().on_scheduler_init_begin(
                    server_args=params.get("server_args"),
                    gpu_id=params.get("gpu_id", 0),
                    tp_rank=params.get("tp_rank", 0),
                    pp_rank=params.get("pp_rank", 0),
                    dp_rank=params.get("dp_rank"),
                )
            except Exception:
                _log("scheduler_init_begin")
            result = orig(self, *args, **kwargs)
            try:
                _probe().on_scheduler_init_end(self)
            except Exception:
                _log("scheduler_init_end")
            return result

        return wrapper

    mod.Scheduler.__init__ = _wrap(orig_init, make_init_wrapper)

    orig_on_idle = mod.Scheduler.on_idle

    def make_on_idle_wrapper(orig):
        @functools.wraps(orig)
        def wrapper(self, *args, **kwargs):
            try:
                _probe().on_on_idle_begin(self)
            except Exception:
                _log("on_idle_begin")
            return orig(self, *args, **kwargs)

        return wrapper

    mod.Scheduler.on_idle = _wrap(orig_on_idle, make_on_idle_wrapper)

    orig_loop = mod.Scheduler.run_event_loop

    def make_loop_wrapper(orig):
        @functools.wraps(orig)
        def wrapper(self, *args, **kwargs):
            try:
                _probe().on_event_loop_enter(self)
            except Exception:
                _log("event_loop_enter")
            try:
                return orig(self, *args, **kwargs)
            finally:
                try:
                    _probe().on_event_loop_exit(self)
                except Exception:
                    _log("event_loop_exit")

        return wrapper

    mod.Scheduler.run_event_loop = _wrap(orig_loop, make_loop_wrapper)
    try:
        _patch_torch_set_device()
    except Exception:
        _log("patch_torch_set_device")


def _patch_model_runner_module(mod):
    cls = mod.ModelRunner

    def wrap_simple(orig, begin_name, end_name):
        def make(orig_fn):
            @functools.wraps(orig_fn)
            def wrapper(self, *args, **kwargs):
                try:
                    getattr(_probe(), begin_name)(self)
                except Exception:
                    _log(begin_name)
                try:
                    result = orig_fn(self, *args, **kwargs)
                finally:
                    pass
                try:
                    getattr(_probe(), end_name)(self)
                except Exception:
                    _log(end_name)
                return result

            return wrapper

        return _wrap(orig, make)

    cls.__init__ = wrap_simple(
        cls.__init__, "on_model_runner_init_begin", "on_model_runner_init_end"
    )
    cls.init_torch_distributed = wrap_simple(
        cls.init_torch_distributed, "on_comm_init_begin", "on_comm_init_end"
    )
    cls.load_model = wrap_simple(
        cls.load_model, "on_weight_load_begin", "on_weight_load_end"
    )
    cls.alloc_memory_pool = wrap_simple(
        cls.alloc_memory_pool, "on_kv_pool_alloc_begin", "on_kv_pool_alloc_end"
    )
    cls.init_attention_backends = wrap_simple(
        cls.init_attention_backends,
        "on_attn_backend_init_begin",
        "on_attn_backend_init_end",
    )

    orig_graphs = cls.init_cuda_graphs

    def make_graphs(orig):
        @functools.wraps(orig)
        def wrapper(self, *args, **kwargs):
            try:
                _probe().on_cuda_graphs_begin(self)
            except Exception:
                _log("cuda_graphs_begin")
            result = None
            try:
                result = orig(self, *args, **kwargs)
                return result
            finally:
                try:
                    _probe().on_cuda_graphs_end(self)
                except Exception:
                    _log("cuda_graphs_end")

        return wrapper

    cls.init_cuda_graphs = _wrap(orig_graphs, make_graphs)
    try:
        _patch_torch_set_device()
    except Exception:
        _log("patch_torch_set_device_model_runner")


def _patch_tp_worker_module(mod):
    cls = mod.TpModelWorker
    orig = cls.forward_batch_generation
    sig = inspect.signature(orig)

    def make(orig_fn):
        @functools.wraps(orig_fn)
        def wrapper(self, *args, **kwargs):
            batch = None
            forward_batch = None
            try:
                params = sig.bind_partial(self, *args, **kwargs).arguments
                batch = params.get("batch")
                forward_batch = params.get("forward_batch")
            except Exception:
                pass
            ctx = None
            try:
                ctx = _probe().on_forward_batch_begin(
                    self, batch=batch, forward_batch=forward_batch
                )
            except Exception:
                _log("forward_batch_begin")
            result = None
            error_text = None
            try:
                result = orig_fn(self, *args, **kwargs)
                return result
            except Exception as exc:
                error_text = f"{type(exc).__name__}: {exc}"
                raise
            finally:
                try:
                    _probe().on_forward_batch_end(
                        ctx, result=result, error_text=error_text
                    )
                except Exception:
                    _log("forward_batch_end")

        return wrapper

    cls.forward_batch_generation = _wrap(orig, make)


def _patch_decode_runner_module(mod):
    cls = mod.DecodeCudaGraphRunner
    orig = cls.execute

    def make(orig_fn):
        @functools.wraps(orig_fn)
        def wrapper(self, *args, **kwargs):
            result = orig_fn(self, *args, **kwargs)
            try:
                _probe().on_decode_graph_replay()
            except Exception:
                _log("on_decode_graph_replay")
            return result

        return wrapper

    cls.execute = _wrap(orig, make)


def _patch_custom_ar_module(mod):
    cls = getattr(mod, "CustomAllReduceV2", None) or mod.CustomAllreduce
    orig = cls.__init__

    def make(orig_fn):
        @functools.wraps(orig_fn)
        def wrapper(self, *args, **kwargs):
            try:
                _probe().on_custom_allreduce_init_begin(self)
            except Exception:
                _log("custom_ar_begin")
            try:
                result = orig_fn(self, *args, **kwargs)
            except BaseException:
                try:
                    _probe()._native_scope("init_after_custom_allreduce")
                    _probe().record_event("custom_allreduce_init_failed", {}, with_stats=False)
                except Exception:
                    _log("custom_ar_failed")
                raise
            try:
                _probe().on_custom_allreduce_init_end(self)
            except Exception:
                _log("custom_ar_end")
            return result

        return wrapper

    cls.__init__ = _wrap(orig, make)


def install():
    global _FINDER
    if os.environ.get("SGMEM_ENABLE", "0") != "1":
        return
    if _FINDER is not None:
        return
    _PATCH_FUNCS.update(
        {
            "sglang.srt.managers.scheduler": _patch_scheduler_module,
            "sglang.srt.model_executor.model_runner": _patch_model_runner_module,
            "sglang.srt.managers.tp_worker": _patch_tp_worker_module,
            "sglang.srt.model_executor.runner.decode_cuda_graph_runner": _patch_decode_runner_module,
            "sglang.srt.distributed.device_communicators.custom_all_reduce": _patch_custom_ar_module,
            "sglang.srt.distributed.device_communicators.custom_all_reduce_v2": _patch_custom_ar_module,
        }
    )
    _FINDER = _PatchingFinder()
    sys.meta_path.insert(0, _FINDER)
