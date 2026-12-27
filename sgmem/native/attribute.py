"""Attribution dimensions, Torch overlap matching, and per-GPU reconciliation."""

from __future__ import annotations

import json
import os
from collections import defaultdict

from sgmem import analysis as torch_analysis
from sgmem.native import parse as native_parse

MIB = 1024 * 1024
GIB = 1024 * 1024 * 1024

COMPONENT_ORDER = [
    "nccl",
    "sglang_custom_allreduce",
    "cuda_context",
    "cublas_cublaslt",
    "cuda_driver_internal",
    "cuda_module_kernel_loading",
    "cuda_graph_executable",
    "flashinfer",
    "other_non_pytorch",
    "remaining_unknown",
]

COMPONENT_LABELS = {
    "nccl": "NCCL Communication Buffer",
    "sglang_custom_allreduce": "SGLang Custom AllReduce Buffer",
    "cuda_context": "CUDA Context",
    "cublas_cublaslt": "cuBLAS/cuBLASLt native allocations (workspace and internal)",
    "cuda_driver_internal": "CUDA Driver Internal Resources",
    "cuda_module_kernel_loading": "CUDA Module / Kernel Loading",
    "cuda_graph_executable": "CUDA Graph Executable Associated Resources",
    "flashinfer": "FlashInfer Native Allocation",
    "other_non_pytorch": "Other Non-PyTorch CUDA Allocation",
    "remaining_unknown": "Remaining Unknown Memory",
    "torch_allocator": "Torch Allocator (already in R)",
    "host_memory": "Host pinned/pageable memory (excluded from GPU totals)",
    "none": None,
}

PURPOSE_LABELS = {
    "nccl_communication_buffer": "NCCL communication buffer",
    "nccl_internal": "NCCL internal",
    "custom_allreduce_buffer": "SGLang Custom AllReduce buffer",
    "cuda_context_associated": "CUDA context associated",
    "cublas_internal": "cuBLAS internal allocation, workspace unconfirmed",
    "cublas_native_workspace": "cuBLAS/cuBLASLt native workspace",
    "cuda_driver_internal": "CUDA driver internal",
    "cuda_module_loading": "CUDA module / kernel loading",
    "cuda_graph_memory_node": "CUDA graph memory node",
    "cuda_graph_capture_direct": "CUDA graph capture direct allocation",
    "flashinfer_native": "FlashInfer native allocation",
    "other_native": "Other native CUDA allocation",
    "unknown_native": "Unknown native allocation",
    "torch_allocator": "Torch allocator segment",
    "cuda_module_static_data": "CUDA module static device data",
    "host_memory": "Host pinned/pageable allocation",
}


def _int(v, default=0):
    try:
        return int(v)
    except Exception:
        return default


def _hex(v, default=0):
    if v is None:
        return default
    if isinstance(v, int):
        return v
    s = str(v)
    try:
        return int(s, 16) if s.startswith("0x") else int(s)
    except Exception:
        return default


def _overlap(a0, a1, b0, b1):
    return a0 < b1 and b0 < a1


def _norm_scope(s: str | None) -> str:
    return (s or "").strip()


def build_torch_snapshot_info(run_context: dict) -> dict:
    """Map (rank, snapshot kind) -> segment list with purposes and wall time."""
    out = {}
    if not run_context:
        return out
    breakdown = run_context.get("breakdown_rows") or []
    blocks_by_rank_snap = defaultdict(list)
    for row in breakdown:
        if row.get("row_role") not in ("block", None, ""):
            continue
        try:
            rank = int(row.get("rank"))
            snap = row.get("snapshot") or ""
            blocks_by_rank_snap[(rank, snap)].append(row)
        except Exception:
            continue
    for rank in sorted((run_context.get("rank_info") or {}).keys()):
        for kind, snap_name in (("ready", "ready"), ("request_end", "request_end")):
            snap = (run_context.get("snapshots") or {}).get((rank, kind))
            if not snap:
                continue
            segs = []
            for seg in snap.get("segments") or []:
                saddr = _int(seg.get("address"))
                stotal = _int(seg.get("total_size"))
                send = saddr + stotal
                pool_id = str(seg.get("segment_pool_id"))
                pool = "default" if torch_analysis.normalize_pool_id(seg.get("segment_pool_id")) == torch_analysis.DEFAULT_POOL else "graph_private"
                purposes = defaultdict(int)
                graph_ref = False
                for row in blocks_by_rank_snap.get((rank, snap_name), []):
                    b0 = _int(row.get("address_start"))
                    b1 = _int(row.get("address_end"))
                    if b0 >= saddr and b1 <= send:
                        purposes[row.get("purpose") or "unknown_torch"] += _int(row.get("bytes"))
                        if str(row.get("graph_referenced")).lower() == "true":
                            graph_ref = True
                if not purposes:
                    purposes["unknown_torch"] = stotal
                segs.append(
                    {
                        "address": saddr,
                        "address_hex": seg.get("address"),
                        "total_size": stotal,
                        "allocated_size": _int(seg.get("allocated_size")),
                        "active_size": _int(seg.get("active_size")),
                        "pool": pool,
                        "pool_id": pool_id,
                        "purposes": dict(purposes),
                        "graph_referenced": graph_ref,
                        "blocks": seg.get("blocks") or [],
                    }
                )
            out[(rank, kind)] = {
                "wall_ns": _int(snap.get("wall_ns")),
                "mono_ns": _int(snap.get("mono_ns")),
                "segments": segs,
                "stats": snap.get("stats") or {},
                "raw": snap,
            }
    return out


def _build_hook_workspace_list(cublas_hooks: list[dict]) -> list[dict]:
    out = []
    for h in cublas_hooks:
        if h.get("site") not in ("exit", None) or h.get("result") not in (None, 0):
            continue
        ptr = _hex(h.get("workspace_ptr"))
        size = _int(h.get("workspace_size"))
        if ptr and size:
            out.append(
                {
                    "pid": _int(h.get("pid")),
                    "api": h.get("api"),
                    "handle": h.get("handle"),
                    "workspace_ptr": ptr,
                    "workspace_size": size,
                    "wall_ns": _int(h.get("wall_ns")),
                    "semantic_scope": h.get("semantic_scope"),
                    "raw": h,
                }
            )
    return out


def _api_intervals(api_events: list[dict], api_prefixes: tuple[str, ...]) -> list[dict]:
    out = []
    for ev in api_events:
        api = ev.get("api") or ""
        if not any(api.startswith(p) for p in api_prefixes):
            continue
        t0 = _int(ev.get("wall_enter_ns") or ev.get("wall_ns"))
        t1 = _int(ev.get("wall_exit_ns") or ev.get("wall_enter_ns") or ev.get("wall_ns"))
        if t0:
            out.append(
                {
                    "pid": _int(ev.get("pid")),
                    "api": api,
                    "t0": t0,
                    "t1": max(t0, t1),
                    "correlation_id": ev.get("correlation_id"),
                    "stack": ev.get("stack") or [],
                    "scope": ev.get("scope") or "",
                    "params": ev.get("params") or {},
                    "result": ev.get("result"),
                }
            )
    out.sort(key=lambda x: x["t0"])
    return out


def _time_in_interval(t: int, intervals: list[dict], pid: int) -> dict | None:
    if not t:
        return None
    for iv in intervals:
        if iv["pid"] != pid:
            continue
        if iv["t0"] <= t <= iv["t1"] + 1_000_000:  # 1 ms tolerance for driver-internal records
            return iv
    return None


def _classify_core(a: dict, context: dict) -> dict:
    """Classify a non-Torch allocation by source library, stack, API, VMM and scope."""
    src = (a.get("source_library") or "").lower()
    src_path = (a.get("source_library_path") or "").lower()
    mods = [m.lower() for m in (a.get("stack_modules") or [])]
    stack_paths = [str(x).lower() for x in (a.get("native_call_stack") or [])]
    hay = " ".join([src, src_path] + mods + stack_paths)
    api = (a.get("allocation_api") or "").lower()
    scope = _norm_scope(a.get("semantic_scope"))
    ts = _int(a.get("allocation_epoch_ns") or a.get("allocation_timestamp_ns"))
    pid = _int(a.get("pid"))
    tid = _int(a.get("tid"))
    alloc_addr = _int(a.get("allocation_address_u64"))
    alloc_size = _int(a.get("allocation_size"))
    vmm_kind = a.get("vmm_kind") or ""
    vmm_source = (a.get("vmm_caller_source") or "").lower()
    vmm_hay = hay + " " + vmm_source
    evidence = []
    grade = None
    component = None
    purpose = None
    owner = None
    confidence_basis = []

    def set_comp(comp, purp, own, gr, basis):
        nonlocal component, purpose, owner, grade
        component, purpose, owner, grade = comp, purp, own, gr
        confidence_basis.append(basis)

    # 0) Memory kind rules (host vs device static)
    mk = (a.get("memory_kind_name") or "").lower()
    if mk in ("host_pinned", "host_pageable"):
        set_comp(
            "host_memory",
            "host_memory",
            "host",
            "B",
            f"CUPTI MEMORY2 memory_kind={mk}; not GPU device memory; excluded from GPU totals",
        )
        return {
            "component": component,
            "component_label": COMPONENT_LABELS.get(component, component),
            "owner": owner,
            "purpose": purpose,
            "purpose_label": PURPOSE_LABELS.get(purpose, purpose),
            "evidence_grade": grade,
            "evidence_basis": "; ".join(confidence_basis),
        }
    if mk == "device_static":
        name = a.get("memory_name") or ""
        set_comp(
            "cuda_module_kernel_loading",
            "cuda_module_static_data",
            "module_loader",
            "B",
            f"direct CUPTI MEMORY2 DEVICE_STATIC symbol={name} source={a.get('source_library') or src}",
        )
        return {
            "component": component,
            "component_label": COMPONENT_LABELS.get(component, component),
            "owner": owner,
            "purpose": purpose,
            "purpose_label": PURPOSE_LABELS.get(purpose, purpose),
            "evidence_grade": grade,
            "evidence_basis": "; ".join(confidence_basis),
        }

    # 1) Direct library / stack / VMM caller attribution
    buffers = context.get("custom_buffers", {}).get((pid, alloc_addr), ())
    local = next((name for when, name in buffers
                  if ts and ts <= when and (not a.get("free_epoch_ns") or when < _int(a["free_epoch_ns"]))), None)
    if local:
        set_comp("sglang_custom_allreduce", "custom_allreduce_buffer",
                 "sglang_custom_allreduce", "A", f"live local buffer address from {local}")
    elif "libnccl" in vmm_hay or "nccl" in " ".join(mods + [src]):
        set_comp(
            "nccl",
            "nccl_communication_buffer",
            "nccl",
            "A" if (vmm_kind in ("physical_allocation", "cuMemCreate", "imported_handle") and (vmm_source or src)) else "B",
            f"direct source/stack: src={a.get('source_library') or a.get('vmm_caller_source') or ''} stack={mods[:3]}",
        )
    elif (
        "custom_all_reduce" in hay
        or "customallreduce" in hay
        or "sgl_kernel_jit_communicator" in hay
        or "jit_communicator" in hay
    ):
        set_comp(
            "sglang_custom_allreduce",
            "custom_allreduce_buffer",
            "sglang_custom_allreduce",
            "B",
            f"direct source/stack matches custom allreduce: {mods[:3]} src={src}",
        )
    elif "cublas" in vmm_hay or "cublas" in " ".join(mods + [src]):
        set_comp(
            "cublas_cublaslt",
            "cublas_native_workspace" if a.get("cublas_workspace_hook_match") else "cublas_internal",
            "cublas",
            "B",
            f"direct CUPTI source library {a.get('source_library') or a.get('vmm_caller_source') or ''} stack={mods[:3]}",
        )
    elif "flashinfer" in vmm_hay or "flashinfer" in " ".join(mods + [src]):
        set_comp(
            "flashinfer",
            "flashinfer_native",
            "flashinfer",
            "B",
            f"direct source/stack flashinfer: src={a.get('source_library') or ''} stack={mods[:3]}",
        )

    # 2) Module load / graph / context / driver generic rules (only if not assigned)
    if component is None:
        mod_iv = _time_in_interval(ts, context["module_intervals"], pid)
        graph_iv = _time_in_interval(ts, context["graph_intervals"], pid)
        ctx_iv = _time_in_interval(ts, context["context_intervals"], pid)
        stack_has_module = any(
            k in hay for k in ("cumoduleload", "culibraryload", "moduleload", "libraryload")
        ) or "module" in scope.lower()
        stack_has_graph = any(
            k in hay for k in ("cugraph", "cudagraph", "graphexec", "graphexecute")
        ) or scope in ("cuda_graph_capture", "cuda_graph_capture_end")
        stack_has_ctx = any(
            k in hay for k in ("cuctx", "cudadeviceprimaryctx", "cuinit", "cudart")
        ) or "context" in scope.lower() or scope in ("startup_pre_scheduler", "scheduler_process_start")
        if scope == "custom_allreduce_init" and api.startswith(("cudamalloc", "cumemalloc", "cumemcreate")):
            set_comp("sglang_custom_allreduce", "custom_allreduce_buffer",
                     "sglang_custom_allreduce", "C", "initialization scope only, local address unconfirmed")
        elif stack_has_module or mod_iv is not None:
            gr = "C" if (mod_iv is not None and not stack_has_module) else "D"
            set_comp(
                "cuda_module_kernel_loading",
                "cuda_module_loading",
                "module_loader",
                gr,
                f"allocation during module load interval/timing: api={mod_iv['api'] if mod_iv else None} scope={scope} src={src} stack={mods[:3]}",
            )
        elif stack_has_graph or graph_iv is not None:
            gr = "C" if (graph_iv is not None or stack_has_graph) else "D"
            set_comp(
                "cuda_graph_executable",
                "cuda_graph_memory_node" if vmm_kind not in ("physical_allocation",) else "cuda_graph_capture_direct",
                "cuda_graph",
                gr,
                f"allocation during graph capture/instantiate: api={graph_iv['api'] if graph_iv else None} scope={scope} src={src} stack={mods[:3]}",
            )
        elif ctx_iv is not None or "cuda_context" in scope or scope in ("startup_pre_scheduler",):
            gr = "B" if src.startswith("libcuda") or src.startswith("libcudart") else ("C" if ctx_iv is not None else "D")
            set_comp(
                "cuda_context",
                "cuda_context_associated",
                "cuda_driver",
                gr,
                f"context creation/init interval or scope: api={ctx_iv['api'] if ctx_iv else None} scope={scope} src={src} stack={mods[:3]}",
            )
        elif src.startswith("libcuda") or src.startswith("libcudart"):
            set_comp(
                "cuda_driver_internal",
                "cuda_driver_internal",
                "cuda_driver",
                "D",
                f"ownership unconfirmed, API source library {a.get('source_library')} (CUDA driver/runtime) api={a.get('allocation_api')} stack={mods[:3]}",
            )
        elif vmm_kind in ("physical_allocation", "imported_handle"):
            caller = vmm_source or src
            if "nccl" in caller:
                set_comp("nccl", "nccl_communication_buffer", "nccl", "A", f"VMM object caller {caller}")
            else:
                set_comp(
                    "other_non_pytorch",
                    "other_native",
                    "native_other",
                    "A" if (caller or mods) else "U",
                    f"VMM physical object with caller stack/src={caller or 'unknown'} mods={mods[:3]}",
                )
        elif src or mods:
            # Known caller outside Torch allocator and outside specific components.
            set_comp(
                "other_non_pytorch",
                "other_native",
                "native_other",
                "B",
                f"direct CUPTI source library {a.get('source_library') or mods[0]} api={a.get('allocation_api')} stack={mods[:3]}",
            )
        else:
            set_comp(
                "remaining_unknown",
                "unknown_native",
                "unknown",
                "U",
                "no source library, no native call stack, no VMM object identity",
            )

    return {
        "component": component,
        "component_label": COMPONENT_LABELS.get(component, component),
        "owner": owner,
        "purpose": purpose,
        "purpose_label": PURPOSE_LABELS.get(purpose, purpose),
        "evidence_grade": grade,
        "evidence_basis": "; ".join(confidence_basis),
    }


def _torch_overlap(a: dict, segs: list[dict]) -> dict | None:
    addr = _int(a.get("allocation_address_u64"))
    size = _int(a.get("allocation_size"))
    if not addr or not size:
        return None
    a1 = addr + size
    matches = []
    for seg in segs:
        s0 = seg["address"]
        s1 = s0 + seg["total_size"]
        if _overlap(addr, a1, s0, s1):
            exact = addr == s0 and size == seg["total_size"]
            matches.append(
                {
                    "segment_address": seg["address_hex"] or hex(s0),
                    "segment_address_u64": s0,
                    "segment_size": seg["total_size"],
                    "exact": exact,
                    "pool": seg["pool"],
                    "pool_id": seg["pool_id"],
                    "purposes": seg["purposes"],
                    "graph_referenced": seg["graph_referenced"],
                }
            )
    if not matches:
        return None
    # Prefer exact containment
    matches.sort(key=lambda m: (not m["exact"], -m["segment_size"]))
    best = matches[0]
    merged_purposes = defaultdict(int)
    for m in matches:
        for k, v in m["purposes"].items():
            merged_purposes[k] += v
    return {
        "segments": matches,
        "primary": best,
        "purposes": dict(merged_purposes),
        "pools": sorted({m["pool"] for m in matches}),
        "graph_referenced": any(m["graph_referenced"] for m in matches),
    }


def _lifetime_class(a: dict, rank_checkpoints: dict | None) -> str:
    t0 = _int(a.get("allocation_epoch_ns") or a.get("allocation_timestamp_ns"))
    t1 = a.get("free_epoch_ns")
    t1 = _int(t1) if t1 is not None else None
    if not rank_checkpoints:
        return "released" if t1 is not None else "active_at_exit"
    ready = _int(rank_checkpoints.get("ready"))
    end = _int(rank_checkpoints.get("request_end"))
    if ready and end and ready > end:
        ready, end = end, ready
    if not t0:
        return "unknown"
    if ready and t0 <= ready:
        if t1 is not None and t1 <= ready:
            return "startup_transient"
        if end and t1 is not None and t1 <= end:
            return "freed_during_request"
        return "persistent_after_ready"
    if end and t0 <= end:
        if t1 is not None and t1 <= end:
            return "request_temporary"
        return "request_allocated_persistent"
    return "post_request" if (end and t0 > end) else "unknown"


def build_attribution(
    run_context: dict,
    raw: dict,
    paired: dict,
    api_events: list[dict],
    vmm_result: dict,
    differential: dict | None = None,
) -> dict:
    differential = differential or {}
    allocations = paired["allocations"]
    processes = paired["processes"]
    ledger = vmm_result["ledger_rows"]
    ipc_rows = vmm_result["ipc_rows"]
    torch_info = build_torch_snapshot_info(run_context)
    rank_info = run_context.get("rank_info") or {}
    rank_by_pid = run_context.get("rank_by_pid") or {}

    # Checkpoint times per rank
    rank_checkpoints = {}
    for rank in rank_info:
        ready = (torch_info.get((rank, "ready")) or {}).get("wall_ns")
        end = (torch_info.get((rank, "request_end")) or {}).get("wall_ns")
        rank_checkpoints[rank] = {"ready": ready, "request_end": end}

    # API interval context
    module_intervals = _api_intervals(
        api_events,
        (
            "cuModuleLoad",
            "cuModuleLoadData",
            "cuModuleLoadDataEx",
            "cuModuleLoadFatBinary",
            "cuLibraryLoadData",
            "cuLibraryLoadFromFile",
        ),
    )
    graph_intervals = _api_intervals(
        api_events,
        (
            "cuGraphInstantiate",
            "cuGraphInstantiateWithFlags",
            "cuGraphUpload",
            "cuGraphCreate",
            "cudaGraphInstantiate",
            "cudaGraphUpload",
        ),
    )
    context_intervals = _api_intervals(
        api_events,
        (
            "cuDevicePrimaryCtxRetain",
            "cuCtxCreate",
            "cudaSetDevice",
            "cuInit",
        ),
    )
    context = {
        "custom_buffers": (run_context or {}).get("custom_buffers", {}),
        "module_intervals": module_intervals,
        "graph_intervals": graph_intervals,
        "context_intervals": context_intervals,
    }

    # VMM physical row evidence hints from cuMemCreate/caller stack
    vmm_hints = {}
    for ev in api_events:
        api = ev.get("api") or ""
        if api == "cuMemCreate":
            params = ev.get("params") or {}
            h = params.get("handle")
            pid = _int(ev.get("pid"))
            if h:
                stack = ev.get("stack") or []
                mods = [os.path.basename(str(s).split("+0x")[0]) for s in stack]
                vmm_hints[(pid, h, ev.get("wall_enter_ns") or ev.get("wall_ns"))] = {
                    "pid": pid,
                    "handle": h,
                    "stack": stack,
                    "stack_modules": mods,
                    "wall_ns": ev.get("wall_enter_ns") or ev.get("wall_ns"),
                    "scope": ev.get("scope") or "",
                    "params": params,
                }
    for row in ledger:
        if row.get("ledger_type") == "physical_allocation" and row.get("kind") == "cuMemCreate":
            hint = vmm_hints.get((_int(row.get("pid")), row.get("handle"), row.get("allocated_wall_ns")))
            if hint:
                row["_caller_stack"] = hint["stack"]
                row["_caller_scope"] = hint["scope"]
                row["_caller_modules"] = hint["stack_modules"]

    # Map physical_id -> ledger row
    ledger_by_id = {}
    for row in ledger:
        pid_key = row.get("physical_id")
        if not pid_key:
            continue
        # Prefer the physical row over mapping/suballocation rows sharing an id.
        if pid_key not in ledger_by_id or (
            row.get("counts_as_physical") == "true"
            and ledger_by_id[pid_key].get("counts_as_physical") != "true"
        ):
            ledger_by_id[pid_key] = row

    # Hook workspaces
    hook_workspaces = _build_hook_workspace_list(raw["cublas_hooks"])

    # Annotate allocations
    annotated = []
    for a in allocations:
        a = dict(a)
        pid = _int(a.get("pid"))
        info = rank_by_pid.get(pid) or {}
        if info:
            a["tp_rank"] = int(info["rank"])
            a["is_tp_worker"] = True
            if info.get("uuid"):
                a["gpu_uuid"] = info["uuid"]
        rank = a.get("tp_rank")
        safe_rank = int(rank) if rank is not None else -1
        # Torch overlaps at checkpoints
        ov_ready = None
        ov_end = None
        if a.get("is_gpu_memory", True):
            if (safe_rank, "ready") in torch_info:
                ov_ready = _torch_overlap(a, torch_info[(safe_rank, "ready")]["segments"])
            if (safe_rank, "request_end") in torch_info:
                ov_end = _torch_overlap(a, torch_info[(safe_rank, "request_end")]["segments"])
        # checkpoints chosen (request_end if available else ready)
        ov = ov_end or ov_ready
        a["torch_overlap_ready"] = bool(ov_ready)
        a["torch_overlap_request_end"] = bool(ov_end)
        a["torch_overlap"] = bool(ov or ov_ready or ov_end)
        a["torch_overlap_detail"] = ov or ov_ready or ov_end
        # Cublas hook workspace pointer containment
        ws_match = None
        base = _int(a.get("allocation_address_u64"))
        size = _int(a.get("allocation_size"))
        if base and size:
            for hw in hook_workspaces:
                if (hw["pid"] == pid and base <= hw["workspace_ptr"]
                        and hw["workspace_ptr"] + hw["workspace_size"] <= base + size
                        and 0 < _int(a.get("allocation_epoch_ns")) <= hw["wall_ns"]
                        and (not a.get("free_epoch_ns") or hw["wall_ns"] < _int(a["free_epoch_ns"]))):
                    ws_match = hw
                    break
        a["cublas_workspace_hook_match"] = ws_match
        if ws_match:
            a["purpose_cublas_workspace"] = True

        # VMM hints for physical rows / linked allocation
        phys_id = a.get("physical_id") or ""
        lrow = ledger_by_id.get(phys_id)
        vmm_kind = ""
        vmm_caller_source = ""
        vmm_caller_stack = []
        if lrow:
            vmm_kind = lrow.get("kind") or lrow.get("ledger_type") or ""
            if lrow.get("ledger_type") == "physical_allocation" and lrow.get("kind") == "cuMemCreate":
                vmm_caller_stack = lrow.get("_caller_stack") or []
                mods = lrow.get("_caller_modules") or []
                vmm_caller_source = " ".join(mods)
        a["vmm_kind"] = vmm_kind
        a["vmm_caller_source"] = vmm_caller_source
        a["vmm_caller_stack"] = vmm_caller_stack

        if a.get("torch_overlap"):
            purposes = {}
            detail = a.get("torch_overlap_detail") or {}
            for m in detail.get("segments") or []:
                for k, v in (m.get("purposes") or {}).items():
                    purposes[k] = purposes.get(k, 0) + v
            # use segment-dominant purpose if breakdown unavailable
            purposes_str = ";".join(f"{k}:{v}" for k, v in sorted(purposes.items(), key=lambda kv: -kv[1]))
            a["component"] = "torch_allocator"
            a["component_label"] = COMPONENT_LABELS["torch_allocator"]
            a["owner"] = "torch_allocator"
            a["purpose"] = "torch_allocator"
            a["purpose_label"] = "Torch allocator segment"
            a["allocator"] = "torch_native_allocator"
            a["evidence_grade"] = "A"
            a["evidence_basis"] = f"exact/overlap match to Torch snapshot segment: {purposes_str}; pools={detail.get('pools')}"
            a["torch_segment_purposes"] = purposes
            a["torch_segment_pool"] = (detail.get("primary") or {}).get("pool")
            a["torch_graph_referenced"] = bool(detail.get("graph_referenced"))
        else:
            cls = _classify_core(a, context)
            a.update(cls)
            if not a.get("is_gpu_memory", True):
                a["allocator"] = "host"
                a["purpose"] = "host_memory"
                a["purpose_label"] = PURPOSE_LABELS.get("host_memory", "host_memory")
            elif a.get("is_device_static"):
                a["allocator"] = "cuda_device_static"
            else:
                a["allocator"] = (
                    "cuda_vmm"
                    if vmm_kind in ("cuMemCreate", "imported_handle")
                    else ("cuda_async_pool" if a.get("is_async") else ("cuda_runtime" if a.get("allocation_api") else "unknown"))
                )
            # cublas workspace pointer passed from a non-Torch allocation
            if ws_match and a.get("component") not in ("cublas_cublaslt", "nccl", "sglang_custom_allreduce"):
                a["purpose"] = "cublas_user_provided_workspace"
                a["purpose_label"] = "cuBLAS workspace (caller-provided)"
                a["evidence_basis"] += f"; pointer passed to {ws_match['api']} workspace_size={ws_match['workspace_size']}"
            if ws_match and a.get("component") == "cublas_cublaslt":
                a["evidence_basis"] += f"; workspace pointer contained in allocation and passed to {ws_match['api']}"
            # purpose already from classification
        a["lifetime_class"] = _lifetime_class(a, rank_checkpoints.get(safe_rank))
        a["allocator_dimension"] = a.get("allocator")
        a["purpose_dimension"] = a.get("purpose")
        a["owner_dimension"] = a.get("owner")
        a["attribution_confidence"] = {
            "A": "direct_object",
            "B": "direct_library",
            "C": "controlled_differential",
            "D": "inferred",
            "U": "unknown",
        }.get(a.get("evidence_grade"), "unknown")
        if "counts_as_physical" in a:
            is_phys = bool(a.get("counts_as_physical"))
        elif lrow is not None:
            is_phys = lrow.get("counts_as_physical") == "true"
        else:
            is_phys = True
        a["is_physical"] = is_phys
        a["physical_id"] = a.get("physical_id") or (f"alloc-{a['allocation_id']}" if is_phys else "")
        annotated.append(a)

    allocations[:] = annotated

    # ---------------------------------------------------------------
    # Reconciliation per rank / checkpoint
    # ---------------------------------------------------------------
    reconc_rows = run_context.get("reconciliation") or []
    native_rec = []
    breakdown_rows = []
    evidence_rows = []
    unknown_rows = []

    # Build per-rank checkpoint snapshot info
    ranks = sorted(rank_info.keys()) if rank_info else sorted({a["tp_rank"] for a in allocations if a.get("tp_rank") is not None})
    by_rank_pid = {rank: info.get("pid") for rank, info in rank_info.items()}

    # extra physical ledger entries not derived from Memory2 allocations
    extra_physical = [
        r
        for r in ledger
        if r.get("counts_as_physical") == "true" and not r.get("allocation_id")
    ]
    extra_physical_ids = {r.get("physical_id") for r in extra_physical}

    # For each existing reconciliation checkpoint process ready/request_end_idle
    for rr in reconc_rows:
        try:
            rank = int(rr.get("rank"))
        except Exception:
            continue
        ckpt = rr.get("checkpoint")
        if ckpt == "post_exit":
            snap_kind = None
        elif ckpt == "ready":
            snap_kind = "ready"
        elif ckpt == "request_end_idle":
            snap_kind = "request_end"
        else:
            snap_kind = None
        T = _int(rr.get("T_bytes"))
        F = _int(rr.get("F_median_bytes"))
        D = _int(rr.get("D_bytes"))
        R = _int(rr.get("R_bytes"))
        E_old = _int(rr.get("E_bytes"))
        non_idle = T - F - D
        threshold = _int(rr.get("threshold_bytes")) or max(256 * MIB, int(0.02 * non_idle))
        checkpoint_wall_ns = None
        segs = []
        if snap_kind:
            ti = torch_info.get((rank, snap_kind)) or {}
            checkpoint_wall_ns = ti.get("wall_ns")
            segs = ti.get("segments") or []
        # Torch component breakdown from snapshot breakdown rows
        torch_components = defaultdict(int)
        torch_pool_components = defaultdict(int)
        if snap_kind:
            for row in run_context.get("breakdown_rows") or []:
                if row.get("snapshot") != snap_kind:
                    continue
                try:
                    if int(row.get("rank")) != rank:
                        continue
                except Exception:
                    continue
                if row.get("row_role") not in ("block", None, ""):
                    continue
                purpose = row.get("purpose") or "unknown_torch"
                b = _int(row.get("bytes"))
                torch_components[purpose] += b
                torch_pool_components[(row.get("pool") or "default", purpose)] += b

        # Active direct physical entries at checkpoint
        direct_active = []
        torch_overlap_active = []
        direct_unknown = []
        ext_by_comp = defaultdict(int)
        if snap_kind and checkpoint_wall_ns:
            pid_for_rank = by_rank_pid.get(rank)
            for a in allocations:
                if a.get("tp_rank") != rank:
                    continue
                if not a.get("is_gpu_memory", True):
                    continue
                if not a.get("is_physical", True):
                    continue
                t0 = _int(a.get("allocation_epoch_ns") or a.get("allocation_timestamp_ns"))
                t1 = a.get("free_epoch_ns")
                if not t0 or t0 > checkpoint_wall_ns:
                    continue
                if t1 is not None and _int(t1) <= checkpoint_wall_ns:
                    continue
                a_addr = _int(a.get("allocation_address_u64"))
                a_end = a_addr + _int(a.get("allocation_size"))
                seg_match = None
                for seg in segs:
                    s0 = seg["address"]
                    s1 = s0 + seg["total_size"]
                    if a_addr and a_end and _overlap(a_addr, a_end, s0, s1):
                        seg_match = seg
                        break
                if seg_match:
                    torch_overlap_active.append(a)
                    continue
                # direct external allocation
                gr = a.get("evidence_grade")
                comp = a.get("component") or "remaining_unknown"
                rec = {
                    "kind": "allocation",
                    "basis": a.get("evidence_basis"),
                    "allocation_id": a.get("allocation_id"),
                    "pid": a.get("pid"),
                    "address": a.get("allocation_address"),
                    "size": _int(a.get("allocation_size")),
                    "component": comp,
                    "owner": a.get("owner"),
                    "allocator": a.get("allocator"),
                    "purpose": a.get("purpose"),
                    "evidence_grade": gr,
                    "source_library": a.get("source_library"),
                    "allocation_api": a.get("allocation_api"),
                    "semantic_scope": a.get("semantic_scope"),
                    "stack": (a.get("native_call_stack") or [])[:6],
                    "torch_overlap": False,
                    "source_kind": "memory2_allocation",
                }
                if gr in ("A", "B") and comp != "remaining_unknown":
                    direct_active.append(rec)
                    ext_by_comp[comp] += rec["size"]
                else:
                    direct_unknown.append(rec)
            # extra physical rows
            for r in extra_physical:
                pid = _int(r.get("origin_pid") or r.get("pid"))
                rank_match = None
                if pid in rank_by_pid:
                    rank_match = int(rank_by_pid[pid]["rank"])
                elif pid == pid_for_rank:
                    rank_match = rank
                if rank_match != rank:
                    continue
                t0 = _int(r.get("allocated_wall_ns"))
                t1 = _int(r.get("freed_wall_ns")) if r.get("freed_wall_ns") not in (None, "") else None
                if not t0 or t0 > checkpoint_wall_ns:
                    continue
                if t1 is not None and t1 <= checkpoint_wall_ns:
                    continue
                # VMM physical rows have no single base address; check whether any
                # mapping VA overlaps a Torch snapshot segment (already in R).
                vmm_torch_overlap = False
                local_mapping = 0
                if r.get("kind") == "cuMemCreate":
                    try:
                        mranges = json.loads(r.get("mapped_va_ranges") or "[]")
                    except Exception:
                        mranges = []
                    for mr in mranges:
                        if (mr.get("pid") != pid or _int(mr.get("start")) > checkpoint_wall_ns
                                or (mr.get("end") and mr["end"] <= checkpoint_wall_ns)):
                            continue
                        mva = _hex(mr.get("va"))
                        msz = _int(mr.get("size"))
                        if not mva or not msz:
                            continue
                        # Only join rank-local addresses observed while this mapping lived.
                        seen = context["custom_buffers"].get((pid, mva), ())
                        if any(_int(mr.get("start")) <= when <= checkpoint_wall_ns for when, _ in seen):
                            local_mapping = mva
                        for seg in segs:
                            if _overlap(mva, mva + msz, seg["address"], seg["address"] + seg["total_size"]):
                                vmm_torch_overlap = True
                                break
                        if vmm_torch_overlap:
                            break
                if vmm_torch_overlap:
                    torch_overlap_active.append({"allocation_size": r.get("size"), "physical_id": r.get("physical_id"), "torch_overlap": True})
                    continue
                # build pseudo allocation for classification
                ltype = r.get("ledger_type")
                kind = r.get("kind")
                caller_mods = r.get("_caller_modules") or []
                pseudo = {
                    "pid": pid,
                    "allocation_address_u64": local_mapping or _hex(r.get("address")),
                    "free_epoch_ns": t1,
                    "allocation_size": _int(r.get("size")),
                    "allocation_epoch_ns": t0,
                    "allocation_api": r.get("allocation_api") or kind,
                    "source_library": r.get("source_library") or "",
                    "source_library_path": r.get("source_library") or "",
                    "native_call_stack": r.get("_caller_stack") or [],
                    "stack_modules": caller_mods,
                    "semantic_scope": r.get("semantic_scope") or "",
                    "vmm_kind": "physical_allocation" if kind == "cuMemCreate" else ltype,
                    "vmm_caller_source": " ".join(caller_mods),
                    "tid": 0,
                }
                if ltype == "memory_pool_reserved":
                    events = []
                    try:
                        events = json.loads(r.get("notes") or "{}").get("events") or []
                    except Exception:
                        events = []
                    ev0 = events[0] if events else {}
                    caller_mods = ev0.get("caller_stack_modules") or ev0.get("caller_modules") or []
                    caller_stack = ev0.get("caller_stack") or []
                    if caller_mods or caller_stack:
                        pseudo_pool = {
                            "pid": pid,
                            "allocation_address_u64": _hex(r.get("address")),
                            "allocation_size": _int(r.get("size")),
                            "allocation_epoch_ns": t0,
                            "allocation_api": ev0.get("api") or "cudaMemPoolCreate",
                            "source_library": "",
                            "source_library_path": "",
                            "native_call_stack": caller_stack,
                            "stack_modules": caller_mods,
                            "semantic_scope": ev0.get("caller_scope") or r.get("semantic_scope") or "",
                            "vmm_kind": "",
                            "vmm_caller_source": "",
                            "tid": 0,
                        }
                        cls = _classify_core(pseudo_pool, context)
                        cls["evidence_basis"] = "MEMORY_POOL activity + API caller stack: " + str(cls.get("evidence_basis"))
                        if cls.get("component") == "other_non_pytorch" and any("torch" in str(m).lower() for m in caller_mods):
                            cls["purpose"] = "torch_or_cuda_memory_pool_reserved"
                    else:
                        cls = {
                            "component": "cuda_driver_internal",
                            "owner": "cuda_driver",
                            "purpose": "cuda_async_memory_pool_reserved",
                            "evidence_grade": "B",
                            "evidence_basis": "direct MEMORY_POOL activity record (cudaMemPool reservation)",
                        }
                elif ltype == "imported_handle_identity_unconfirmed":
                    cls = {
                        "component": "remaining_unknown",
                        "owner": "unknown",
                        "purpose": "unknown_native",
                        "evidence_grade": "U",
                        "evidence_basis": "imported physical handle with unconfirmed cross-process identity",
                    }
                else:
                    cls = _classify_core(pseudo, context)
                rec = {
                    "kind": "physical_ledger",
                    "allocation_id": r.get("physical_id"),
                    "pid": pid,
                    "address": hex(local_mapping) if local_mapping else r.get("address"),
                    "size": _int(r.get("size")),
                    "component": cls.get("component"),
                    "owner": cls.get("owner"),
                    "allocator": (
                        "cuda_vmm"
                        if kind == "cuMemCreate"
                        else ("cuda_async_pool" if ltype == "memory_pool_reserved" else "cuda_runtime")
                    ),
                    "purpose": cls.get("purpose"),
                    "evidence_grade": cls.get("evidence_grade"),
                    "source_library": r.get("source_library"),
                    "allocation_api": r.get("allocation_api") or kind,
                    "basis": cls.get("evidence_basis"),
                    "semantic_scope": r.get("semantic_scope") or "",
                    "stack": (r.get("_caller_stack") or [])[:6],
                    "torch_overlap": False,
                    "source_kind": ltype,
                }
                if cls.get("evidence_grade") in ("A", "B") and cls.get("component") != "remaining_unknown":
                    direct_active.append(rec)
                    ext_by_comp[rec["component"]] += rec["size"]
                else:
                    direct_unknown.append(rec)

        X_direct = sum(rec["size"] for rec in direct_active)
        direct_unknown_bytes = sum(rec["size"] for rec in direct_unknown)
        # differential entries may be supplied: {"rank": {"ready": {...}}}
        diff_entry = {}
        try:
            diff_entry = (differential.get("by_rank") or {}).get(str(rank), {}).get(snap_kind or "", {})
        except Exception:
            diff_entry = {}
        X_diff = _int(diff_entry.get("bytes"))
        diff_components = diff_entry.get("components") or {}
        external_base = non_idle - R
        E_new = T - F - D - R - X_direct - X_diff
        row = {
            "rank": rank,
            "gpu_index": rr.get("gpu_index"),
            "uuid": rr.get("uuid"),
            "checkpoint": ckpt,
            "snapshot_wall_ns": checkpoint_wall_ns,
            "T_bytes": T,
            "F_median_bytes": F,
            "D_bytes": D,
            "R_bytes": R,
            "non_idle_bytes": non_idle,
            "external_base_bytes": external_base,
            "X_direct_bytes": X_direct,
            "X_direct_allocation_bytes": sum(rec["size"] for rec in direct_active if rec["kind"] == "allocation"),
            "X_direct_ledger_bytes": sum(rec["size"] for rec in direct_active if rec["kind"] == "physical_ledger"),
            "X_diff_bytes": X_diff,
            "E_new_bytes": E_new,
            "E_old_bytes": E_old,
            "E_new_over_non_idle": (E_new / non_idle) if non_idle else None,
            "E_new_over_T_minus_F": (E_new / (T - F)) if (T - F) else None,
            "E_new_over_external_base": (E_new / external_base) if external_base else None,
            "direct_coverage": (X_direct / external_base) if external_base and external_base > 0 else None,
            "differential_coverage": (X_diff / external_base) if external_base and external_base > 0 else None,
            "remaining_unknown_ratio": (E_new / non_idle) if non_idle else None,
            "threshold_bytes": threshold,
            "within_threshold": abs(E_new) <= threshold,
            "negative_residual": E_new < 0,
            "direct_unknown_native_bytes": direct_unknown_bytes,
            "torch_overlap_active_bytes": sum(_int(x.get("allocation_size")) for x in torch_overlap_active),
            "torch_overlap_active_count": len(torch_overlap_active),
            "torch_reserved_stats_bytes": _int(((torch_info.get((rank, snap_kind)) or {}).get("stats") or {}).get("reserved_bytes")),
            "notes": "E_new = T - F - D - R - X_direct - X_diff; direct measured native allocations that overlap Torch segments are excluded from X_direct (already in R); X_actual_external=NA; differential entries require supplied ablation evidence",
        }
        row["torch_graph_private_bytes"] = sum(seg["total_size"] for seg in segs if seg["pool"] == "graph_private")
        for comp in COMPONENT_ORDER:
            row[f"ext_{comp}_bytes"] = ext_by_comp.get(comp, 0)
        for comp, val in (diff_components or {}).items():
            row[f"diff_{comp}_bytes"] = _int(val)
        for k, v in torch_components.items():
            row[f"torch_{k}_bytes"] = v
        native_rec.append(row)

        # per-checkpoint breakdown rows (components)
        for purpose, b in sorted(torch_components.items()):
            breakdown_rows.append(
                {
                    "rank": rank,
                    "gpu_uuid": rr.get("uuid"),
                    "checkpoint": ckpt,
                    "dimension": "torch_purpose",
                    "component": "torch_allocator",
                    "owner": "torch_allocator",
                    "allocator": "torch_native_allocator",
                    "purpose": purpose,
                    "pool": "all",
                    "bytes": b,
                    "evidence_grade": "A",
                    "source": "Torch snapshot blocks (already in R)",
                    "detail": "",
                }
            )
        for comp, b in sorted(ext_by_comp.items()):
            breakdown_rows.append(
                {
                    "rank": rank,
                    "gpu_uuid": rr.get("uuid"),
                    "checkpoint": ckpt,
                    "dimension": "external_component",
                    "component": comp,
                    "owner": "",
                    "allocator": "",
                    "purpose": "",
                    "pool": "external_not_torch",
                    "bytes": b,
                    "evidence_grade": "A/B",
                    "source": "direct CUPTI allocation/VMM ledger",
                    "detail": COMPONENT_LABELS.get(comp, comp),
                }
            )
        for comp, b in (diff_components or {}).items():
            breakdown_rows.append(
                {
                    "rank": rank,
                    "gpu_uuid": rr.get("uuid"),
                    "checkpoint": ckpt,
                    "dimension": "differential_component",
                    "component": comp,
                    "owner": "",
                    "allocator": "",
                    "purpose": "",
                    "pool": "differential_opaque",
                    "bytes": _int(b),
                    "evidence_grade": "C",
                    "source": "controlled ablation/differential",
                    "detail": diff_entry.get("detail") or "",
                }
            )
        if E_new:
            breakdown_rows.append(
                {
                    "rank": rank,
                    "gpu_uuid": rr.get("uuid"),
                    "checkpoint": ckpt,
                    "dimension": "remaining_residual",
                    "component": "remaining_signed_residual",
                    "owner": "",
                    "allocator": "",
                    "purpose": "unattributed_opaque_or_driver_internal",
                    "pool": "residual",
                    "bytes": E_new,
                    "evidence_grade": "U",
                    "source": "T - F - D - R - X_direct - X_diff",
                    "detail": "signed residual; negative values preserved",
                }
            )
        breakdown_rows.append(
            {
                "rank": rank,
                "gpu_uuid": rr.get("uuid"),
                "checkpoint": ckpt,
                "dimension": "baseline_and_free",
                "component": "baseline_D",
                "owner": "",
                "allocator": "",
                "purpose": "prestart_baseline",
                "pool": "whole_gpu",
                "bytes": D,
                "evidence_grade": "A",
                "source": "NVML pre-start baseline",
                "detail": "",
            }
        )
        breakdown_rows.append(
            {
                "rank": rank,
                "gpu_uuid": rr.get("uuid"),
                "checkpoint": ckpt,
                "dimension": "baseline_and_free",
                "component": "free_F",
                "owner": "",
                "allocator": "",
                "purpose": "free",
                "pool": "whole_gpu",
                "bytes": F,
                "evidence_grade": "A",
                "source": "NVML stable-window median free",
                "detail": "",
            }
        )
        # evidence rows for direct components
        for comp, b in sorted(ext_by_comp.items()):
            recs = [x for x in direct_active if x["component"] == comp]
            sample_stacks = []
            for x in sorted(recs, key=lambda y: -y["size"])[:3]:
                if x.get("stack"):
                    sample_stacks.append({"basis": x.get("basis"), "address": x.get("address"), "bytes": x["size"], "stack": x["stack"][:4], "api": x.get("allocation_api")})
            evidence_rows.append(
                {
                    "rank": rank,
                    "gpu_uuid": rr.get("uuid"),
                    "checkpoint": ckpt,
                    "component": comp,
                    "component_label": COMPONENT_LABELS.get(comp, comp),
                    "bytes": b,
                    "allocation_count": len(recs),
                    "evidence_grade": ",".join(sorted({str(x.get("evidence_grade")) for x in recs})),
                    "measurement_method": "direct CUPTI MEMORY2 allocation or VMM/MEMORY_POOL object",
                    "source_libraries": ";".join(sorted({str(x.get("source_library")) for x in recs if x.get("source_library")})),
                    "allocation_apis": ";".join(sorted({str(x.get("allocation_api")) for x in recs if x.get("allocation_api")})),
                    "semantic_scopes": ";".join(sorted({str(x.get("semantic_scope")) for x in recs if x.get("semantic_scope")})),
                    "samples": json.dumps(sample_stacks, ensure_ascii=False),
                    "limitations": "",
                }
            )
        for comp, b in (diff_components or {}).items():
            evidence_rows.append(
                {
                    "rank": rank,
                    "gpu_uuid": rr.get("uuid"),
                    "checkpoint": ckpt,
                    "component": comp,
                    "component_label": COMPONENT_LABELS.get(comp, comp),
                    "bytes": _int(b),
                    "allocation_count": "",
                    "evidence_grade": "C",
                    "measurement_method": "controlled differential/ablation",
                    "source_libraries": "",
                    "allocation_apis": "",
                    "semantic_scopes": "",
                    "samples": "",
                    "limitations": "differential attribution; see ablation report",
                }
            )
        # unknown rows
        for rec in direct_unknown:
            unknown_rows.append(
                {
                    "rank": rank,
                    "gpu_uuid": rr.get("uuid"),
                    "checkpoint": ckpt,
                    "category": "direct_native_unclassified",
                    "allocation_id": rec.get("allocation_id"),
                    "pid": rec.get("pid"),
                    "address": rec.get("address"),
                    "size_bytes": rec.get("size"),
                    "component": rec.get("component"),
                    "source_library": rec.get("source_library"),
                    "allocation_api": rec.get("allocation_api"),
                    "semantic_scope": rec.get("semantic_scope"),
                    "evidence_grade": rec.get("evidence_grade"),
                    "stack": json.dumps(rec.get("stack") or []),
                    "reason": "direct native allocation not attributable to A/B named component",
                }
            )
        if E_new:
            unknown_rows.append(
                {
                    "rank": rank,
                    "gpu_uuid": rr.get("uuid"),
                    "checkpoint": ckpt,
                    "category": "remaining_signed_residual",
                    "allocation_id": "",
                    "pid": "",
                    "address": "",
                    "size_bytes": E_new,
                    "component": "remaining_signed_residual",
                    "source_library": "",
                    "allocation_api": "",
                    "semantic_scope": "",
                    "evidence_grade": "U",
                    "stack": "",
                    "reason": "T - F - D - R - X_direct - X_diff; includes opaque driver/context/module/graph-executable and any unobserved allocations; negative preserved",
                }
            )

    # component-level totals across all checkpoints/ranks (for report)
    totals = defaultdict(int)
    for row in native_rec:
        totals["T"] += row["T_bytes"]
        totals["F"] += row["F_median_bytes"]
        totals["D"] += row["D_bytes"]
        totals["R"] += row["R_bytes"]
        totals["X_direct"] += row["X_direct_bytes"]
        totals["X_diff"] += row["X_diff_bytes"]
        totals["E_new"] += row["E_new_bytes"]
        totals["E_old"] += row["E_old_bytes"]
        totals["direct_unknown"] += row["direct_unknown_native_bytes"]
        for k, v in row.items():
            if k.startswith("ext_") and k.endswith("_bytes"):
                totals[k] += v

    # graph / cublas / nccl detail rows
    graph_rows = build_graph_rows(run_context, raw, allocations, torch_info, differential)
    cublas_rows = build_cublas_rows(run_context, raw, allocations, hook_workspaces, torch_info)
    nccl_rows = build_nccl_rows(run_context, allocations, torch_info)
    return {
        "allocations": allocations,
        "ledger": ledger,
        "ipc": ipc_rows,
        "reconciliation": native_rec,
        "breakdown": breakdown_rows,
        "evidence": evidence_rows,
        "unknown": unknown_rows,
        "nccl": nccl_rows,
        "cublas": cublas_rows,
        "graph": graph_rows,
        "totals": dict(totals),
        "torch_info": torch_info,
        "rank_checkpoints": rank_checkpoints,
        "context": context,
        "hook_workspaces": hook_workspaces,
    }


def build_nccl_rows(run_context: dict, allocations: list[dict], torch_info: dict) -> list[dict]:
    rows = []
    for a in allocations:
        if a.get("component") != "nccl":
            continue
        rows.append(
            {
                "record_kind": "allocation",
                "rank": a.get("tp_rank"),
                "gpu_uuid": a.get("gpu_uuid"),
                "pid": a.get("pid"),
                "allocation_id": a.get("allocation_id"),
                "address": a.get("allocation_address"),
                "bytes": a.get("allocation_size"),
                "api": a.get("allocation_api"),
                "source_library": a.get("source_library"),
                "semantic_scope": a.get("semantic_scope"),
                "evidence_grade": a.get("evidence_grade"),
                "evidence_basis": a.get("evidence_basis"),
                "allocated_epoch_ns": a.get("allocation_epoch_ns"),
                "freed_epoch_ns": a.get("free_epoch_ns"),
                "lifetime_class": a.get("lifetime_class"),
                "native_call_stack": json.dumps((a.get("native_call_stack") or [])[:8]),
            }
        )
    # per-rank/component summary
    by_rank = defaultdict(lambda: {"allocations": 0, "total": 0, "persistent": 0})
    for a in allocations:
        if a.get("component") != "nccl":
            continue
        rk = str(a.get("tp_rank"))
        by_rank[rk]["allocations"] += 1
        by_rank[rk]["total"] += _int(a.get("allocation_size"))
        if a.get("lifetime_class") == "persistent_after_ready":
            by_rank[rk]["persistent"] += _int(a.get("allocation_size"))
    for rk, s in by_rank.items():
        rows.append(
            {
                "record_kind": "summary",
                "rank": rk,
                "gpu_uuid": "",
                "pid": "",
                "allocation_id": "",
                "address": "",
                "bytes": s["persistent"],
                "api": "",
                "source_library": "libnccl",
                "semantic_scope": "",
                "evidence_grade": "B",
                "evidence_basis": f"allocation_count={s['allocations']} total_requested_bytes={s['total']} persistent_after_ready_bytes={s['persistent']}",
                "allocated_epoch_ns": "",
                "freed_epoch_ns": "",
                "lifetime_class": "",
                "native_call_stack": "",
            }
        )
    return rows


def build_cublas_rows(run_context: dict, raw: dict, allocations: list[dict], hook_workspaces: list[dict], torch_info: dict) -> list[dict]:
    rows = []
    rank_by_pid = (run_context or {}).get("rank_by_pid") or {}
    # native allocations attributable to cublas
    for a in allocations:
        if a.get("component") != "cublas_cublaslt" and not a.get("cublas_workspace_hook_match"):
            continue
        ws = a.get("cublas_workspace_hook_match")
        ws_source = ""
        if ws:
            ws_source = "torch_allocator" if a.get("torch_overlap") else (
                "cublas_native" if a.get("component") == "cublas_cublaslt" else "caller_allocated")
        elif a.get("component") == "cublas_cublaslt":
            ws_source = "internal_unconfirmed"
        rows.append(
            {
                "record_kind": "allocation",
                "rank": a.get("tp_rank"),
                "gpu_uuid": a.get("gpu_uuid"),
                "pid": a.get("pid"),
                "allocation_id": a.get("allocation_id"),
                "address": a.get("allocation_address"),
                "bytes": a.get("allocation_size"),
                "api": a.get("allocation_api"),
                "source_library": a.get("source_library"),
                "hook_api": ws.get("api") if ws else "",
                "handle": ws.get("handle") if ws else "",
                "workspace_ptr": ws.get("workspace_ptr") if ws else "",
                "workspace_size": ws.get("workspace_size") if ws else "",
                "workspace_source": ws_source,
                "semantic_scope": a.get("semantic_scope"),
                "evidence_grade": a.get("evidence_grade"),
                "evidence_basis": a.get("evidence_basis"),
                "native_call_stack": json.dumps((a.get("native_call_stack") or [])[:8]),
            }
        )
    # hook records
    def _hook_rank(h):
        pid = h.get("pid")
        try:
            info = rank_by_pid.get(int(pid)) if pid is not None else None
        except Exception:
            info = None
        if info is not None:
            return int(info["rank"])
        rk = h.get("tp_rank")
        if rk is not None and int(rk) >= 0:
            return rk
        return -1
    for h in raw.get("cublas_hooks") or []:
        rows.append(
            {
                "record_kind": "hook",
                "rank": _hook_rank(h),
                "gpu_uuid": "",
                "pid": h.get("pid"),
                "allocation_id": "",
                "address": h.get("workspace_ptr") if h.get("workspace_size") else "",
                "bytes": h.get("workspace_size") or 0,
                "api": h.get("api"),
                "source_library": "libcublas/libcublasLt hook",
                "hook_api": h.get("api"),
                "handle": h.get("handle"),
                "workspace_ptr": h.get("workspace_ptr"),
                "workspace_size": h.get("workspace_size"),
                "workspace_source": "plugin_hook",
                "semantic_scope": h.get("semantic_scope"),
                "evidence_grade": "A",
                "evidence_basis": f"api hook site={h.get('site')} result={h.get('result')} m={h.get('m')} n={h.get('n')} k={h.get('k')}",
                "native_call_stack": "",
            }
        )
    # summary by rank/api
    summary = defaultdict(lambda: {"calls": 0, "workspace_bytes": 0, "api": ""})
    for h in raw.get("cublas_hooks") or []:
        key = (str(_hook_rank(h)), h.get("api"))
        summary[key]["calls"] += 1
        summary[key]["api"] = h.get("api")
        summary[key]["workspace_bytes"] = max(summary[key]["workspace_bytes"], _int(h.get("workspace_size")))
    for (rk, api), s in summary.items():
        rows.append(
            {
                "record_kind": "hook_summary",
                "rank": rk,
                "gpu_uuid": "",
                "pid": "",
                "allocation_id": "",
                "address": "",
                "bytes": s["workspace_bytes"],
                "api": api,
                "source_library": "",
                "hook_api": api,
                "handle": "",
                "workspace_ptr": "",
                "workspace_size": s["workspace_bytes"],
                "workspace_source": "",
                "semantic_scope": "",
                "evidence_grade": "A",
                "evidence_basis": f"hook_call_count={s['calls']} max_workspace_size={s['workspace_bytes']}",
                "native_call_stack": "",
            }
        )
    return rows


def build_graph_rows(run_context: dict, raw: dict, allocations: list[dict], torch_info: dict, differential: dict) -> list[dict]:
    rows = []
    rank_info = (run_context or {}).get("rank_info") or {}
    for rank in sorted(rank_info.keys()) if rank_info else []:
        for kind, snap_name in (("ready", "ready"), ("request_end", "request_end")):
            ti = torch_info.get((rank, kind))
            if not ti:
                continue
            # graph private pool bytes from snapshot segments/purposes + breakdown rows
            private_total = 0
            private_inactive = 0
            graph_ref_ordinary = 0
            for row in (run_context.get("breakdown_rows") or []):
                if row.get("snapshot") != snap_name:
                    continue
                try:
                    if int(row.get("rank")) != rank:
                        continue
                except Exception:
                    continue
                if row.get("row_role") not in ("block", None, ""):
                    continue
                b = _int(row.get("bytes"))
                if row.get("pool") == "graph_private":
                    private_total += b
                    if row.get("purpose") == "inactive_free" or row.get("state") == "inactive":
                        private_inactive += b
                if str(row.get("graph_referenced")).lower() == "true":
                    graph_ref_ordinary += b
            rows.append(
                {
                    "rank": rank,
                    "checkpoint": snap_name,
                    "gpu_uuid": rank_info.get(rank, {}).get("uuid"),
                    "category": "torch_graph_private_pool_reserved",
                    "bytes": private_total,
                    "evidence_grade": "A",
                    "measurement": "Torch snapshot private pools by segment_pool_id",
                    "detail": f"inactive_free_in_private_pool={private_inactive}",
                }
            )
            rows.append(
                {
                    "rank": rank,
                    "checkpoint": snap_name,
                    "gpu_uuid": rank_info.get(rank, {}).get("uuid"),
                    "category": "graph_referenced_ordinary_allocation",
                    "bytes": graph_ref_ordinary,
                    "evidence_grade": "A",
                    "measurement": "Torch snapshot blocks outside graph private pool referenced by captured graph (static IO/logits/workspace)",
                    "detail": "out-of-pool graph-referenced buffers are counted in their purpose/pool bucket once",
                }
            )
            rows.append(
                {
                    "rank": rank,
                    "checkpoint": snap_name,
                    "gpu_uuid": rank_info.get(rank, {}).get("uuid"),
                    "category": "graph_memory_nodes_direct",
                    "bytes": 0,
                    "evidence_grade": "A",
                    "measurement": "CUPTI MEMORY2 allocations during graph capture not overlapping Torch segments (if any)",
                    "detail": "see native allocations with semantic_scope=cuda_graph_capture",
                }
            )
    # resource event counts per rank / pid
    from collections import Counter

    counts = Counter()
    ref_rank_by_pid = {info.get("pid"): r for r, info in rank_info.items()}
    for ev in raw.get("resource_events") or []:
        rank = ref_rank_by_pid.get(_int(ev.get("pid")))
        counts[(rank, ev.get("event"))] += 1
    for (rank, ev_name), c in sorted(counts.items(), key=lambda kv: str(kv[0])):
        rows.append(
            {
                "rank": rank if rank is not None else "",
                "checkpoint": "whole_run",
                "gpu_uuid": "",
                "category": "resource_event_count",
                "bytes": 0,
                "evidence_grade": "A",
                "measurement": f"CUPTI resource callback {ev_name}",
                "detail": f"count={c}",
            }
        )
    # graph executable differential if provided
    for item in differential.get("graph_executable") or []:
        rows.append(
            {
                "rank": item.get("rank", ""),
                "checkpoint": "differential",
                "gpu_uuid": item.get("gpu_uuid", ""),
                "category": "graph_executable_associated_opaque",
                "bytes": _int(item.get("bytes")),
                "evidence_grade": item.get("evidence_grade", "C"),
                "measurement": item.get("measurement", "controlled differential (Graph enabled vs disabled)"),
                "detail": item.get("detail", ""),
            }
        )
    # allocation direct graph rows
    for a in allocations:
        if a.get("component") == "cuda_graph_executable" and not a.get("torch_overlap"):
            rows.append(
                {
                    "rank": a.get("tp_rank"),
                    "checkpoint": "allocation",
                    "gpu_uuid": a.get("gpu_uuid"),
                    "category": "direct_native_graph_allocation",
                    "bytes": _int(a.get("allocation_size")),
                    "evidence_grade": a.get("evidence_grade"),
                    "measurement": "direct CUPTI MEMORY2 allocation during graph capture",
                    "detail": f"id={a.get('allocation_id')} api={a.get('allocation_api')} scope={a.get('semantic_scope')}",
                }
            )
    return rows
