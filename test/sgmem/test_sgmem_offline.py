"""Offline (no GPU, no inference) fixture tests for sgmem."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from sgmem import analysis, common, report

MIB = 1024 * 1024
GIB = 1024 * MIB
T_BYTES = 10240 * MIB
UUID = "GPU-test-uuid-0001"
BASE_NS = 10**12
WALL_US = 1_700_000_000_000_000


def _block(addr, size, state, req=None):
    return {
        "address": addr,
        "size": size,
        "requested_size": size if req is None else req,
        "state": state,
        "frames": [],
    }


def _segments(include_unknown_graph=True):
    default_blocks = [
        _block(0x10000000, 100 * MIB, "active_allocated"),
        _block(0x20000000, 50 * MIB, "active_allocated"),
        _block(0x30000000, 30 * MIB, "active_allocated"),
        _block(0x40000000, 10 * MIB, "active_allocated"),
        _block(0x50000000, 5 * MIB, "active_allocated"),
        _block(0x60000000, 10 * MIB, "active_allocated"),
        _block(0x70000000, 100 * MIB, "inactive", req=0),
    ]
    graph_blocks = []
    if include_unknown_graph:
        graph_blocks.append(_block(0x80000000, 20 * MIB, "active_allocated"))
    graph_blocks.append(_block(0x90000000, 30 * MIB, "inactive", req=0))
    return [
        {
            "device": 0,
            "address": 0x1000000,
            "total_size": 305 * MIB,
            "allocated_size": 205 * MIB,
            "active_size": 205 * MIB,
            "requested_size": 205 * MIB,
            "stream": 0,
            "segment_type": "large",
            "segment_pool_id": [0, 0],
            "is_expandable": False,
            "blocks": default_blocks,
        },
        {
            "device": 0,
            "address": 0x2000000,
            "total_size": 50 * MIB,
            "allocated_size": 20 * MIB if include_unknown_graph else 0,
            "active_size": 20 * MIB if include_unknown_graph else 0,
            "requested_size": 20 * MIB if include_unknown_graph else 0,
            "stream": 0,
            "segment_type": "large",
            "segment_pool_id": [0, 1],
            "is_expandable": False,
            "blocks": graph_blocks,
        },
    ]


def _storage_record(purpose, detail, ptr, nbytes, *, graph_ref=False, names=None, source="test"):
    return {
        "purpose": purpose,
        "detail": detail,
        "names": names or [detail],
        "storage_ptr": ptr,
        "storage_nbytes": nbytes,
        "data_ptr": ptr,
        "offset_bytes": 0,
        "nbytes": nbytes,
        "shape": [1],
        "dtype": "torch.bfloat16",
        "source": source,
        "confidence": "high",
        "graph_referenced": graph_ref,
        "graph_reference_basis": "test basis" if graph_ref else None,
    }


def _storages():
    return {
        "weights": [
            _storage_record(
                "weights",
                "parameter:model.embed_tokens.weight",
                ptr=0x10000000,
                nbytes=100 * MIB,
                names=["model.embed_tokens.weight", "model.lm_head.weight"],
            )
        ],
        "kv": [
            _storage_record(
                "kv_cache", "k_buffer[0]", 0x20000000, 25 * MIB, names=["kv.k_buffer[0]"]
            ),
            _storage_record(
                "kv_cache", "v_buffer[0]", 0x20080000, 25 * MIB, names=["kv.v_buffer[0]"]
            ),
        ],
        "kv_metadata": [],
        "workspace": [
            _storage_record(
                "workspace",
                "attn_backend:FlashInferAttnBackend.workspace_buffer",
                0x30000000,
                30 * MIB,
                graph_ref=True,
                source="flashinfer_backend.py:429",
            )
        ],
        "logits": [
            _storage_record(
                "logits",
                "graph_shared_output._logits_buffers[151936]",
                0x40000000,
                10 * MIB,
                graph_ref=True,
            )
        ],
        "sampling": [],
        "communication": [
            _storage_record(
                "communication",
                "tp_group.ca_comm.rank_data",
                0x50000000,
                5 * MIB,
            )
        ],
        "static_io": [
            _storage_record(
                "static_io",
                "decode.buffers.next_token_logits_buffer",
                0x40000000,
                10 * MIB,
                graph_ref=True,
            )
        ],
    }


def _kv_summary(end=False):
    return {
        "pool_class": "MHATokenToKVPool",
        "allocator_class": "TokenToKVPoolAllocator",
        "capacity_tokens": 8192,
        "page_size": 1,
        "total_pages": 8192,
        "available_tokens": 6141 if end else 8192,
        "used_tokens": 2051 if end else 0,
        "used_pages": 2051 if end else 0,
        "cached_tokens": 2051 if end else 0,
        "evictable_tokens": 2051 if end else 0,
        "protected_tokens": 0,
        "max_total_num_tokens_runner": 8192,
        "max_total_tokens_config": 8192,
        "layer_num": 36,
        "head_num": 4,
        "head_dim": 128,
        "v_head_dim": 128,
        "dtype": "torch.bfloat16",
        "k_buffer_layers": 36,
        "v_buffer_layers": 36,
        "kv_storage_bytes": 50 * MIB,
        "k_storage_bytes": 25 * MIB,
        "v_storage_bytes": 25 * MIB,
        "radix_cache_enabled": True,
    }


def _graph_summary(business_replays=3, pool_handle=None):
    return {
        "decode": {
            "runner_class": "DecodeCudaGraphRunner",
            "capture_bs": [1],
            "max_bs": 1,
            "captured_req_width": 1,
            "bs": 1,
            "raw_bs": 1,
            "backend_class": "FullCudaGraphBackend",
            "capture_count": 1,
            "capture_list": ["ShapeKey(bs=1)"],
            "pool_handle": [0, 1] if pool_handle is None else pool_handle,
        },
        "prefill": {"runner_class": "EagerRunner", "disabled": True},
        "graph_memory_usage": {"decode": 0.05},
        "graph_time_usage": {"decode": 0.1},
        "replay_counts": {"startup_warmup": 1, "business": business_replays},
        "capture_delta_informational": {
            "reserved_bytes": 50 * MIB,
            "note": "capture before/after delta is informational only; NOT the graph private pool size",
        },
    }


def _snapshot(kind, *, segments=None, stats=None, kv=None, graph=None):
    segs = _segments() if segments is None else segments
    summ = analysis.summarize_segments(segs)
    st = stats or {
        "allocated_bytes": summ["active_allocated_bytes"],
        "reserved_bytes": summ["block_bytes"],
        "active_bytes": summ["active_allocated_bytes"],
        "peak_allocated_bytes": summ["active_allocated_bytes"] + 50 * MIB,
        "peak_reserved_bytes": summ["block_bytes"] + 50 * MIB,
        "peak_active_bytes": summ["active_allocated_bytes"] + 50 * MIB,
        "num_alloc_retries": 0,
        "num_ooms": 0,
    }
    return {
        "schema": "sgmem.snapshot.v1",
        "kind": kind,
        "run_id": "fix",
        "rank": 0,
        "pid": 1234,
        "tp_rank": 0,
        "pp_rank": 0,
        "local_gpu_id": 0,
        "gpu_index": 0,
        "uuid": UUID,
        "mono_ns": BASE_NS + 5_150_000_000 if kind == "ready" else BASE_NS + 8_500_000_000,
        "wall_ns": 1_700_000_000_000_000_000,
        "stats": st,
        "segments": segs,
        "storages": _storages(),
        "kv": _kv_summary(end=(kind == "request_end")),
        "workspace": {
            "backends": [
                {
                    "path": "attn_backend:FlashInferAttnBackend",
                    "class": "FlashInferAttnBackend",
                    "workspace_attrs_found": ["workspace_buffer"],
                }
            ],
            "records": _storages()["workspace"],
            "gemm_workspace": {"status": "NA", "evidence": "no torch-visible GEMM workspace"},
            "attention_backend_str_prefill": "flashinfer",
            "attention_backend_str_decode": "flashinfer",
        },
        "communication": {
            "groups": [
                {
                    "group": "tp_group",
                    "ca_comm_present": True,
                    "ca_comm_class": "CustomAllreduce",
                    "ca_disabled": False,
                }
            ],
            "records": _storages()["communication"],
            "nccl_note": "NCCL external -> residual E",
        },
        "logits_sampling": {
            "notes": ["no persistent tensor attributes on sampler"],
            "logits_count": 1,
            "sampling_count": 0,
        },
        "graph": _graph_summary() if graph is None else graph,
        "startup_peak_stats": st if kind == "ready" else None,
    }


def _steps_rows():
    rows = []
    def add(idx, window, phase, mode, is_pre, is_dec, num, ext, dec, bs, pad, hit, wall_s, wall_e, stream=1.0, kv=0, hist=None, peak=None):
        rows.append(
            {
                "run_id": "fix",
                "rank": 0,
                "pid": 1234,
                "step_idx": idx,
                "window_idx": window,
                "phase": phase,
                "forward_mode": mode,
                "is_prefill": is_pre,
                "is_decode": is_dec,
                "num_tokens": num,
                "extend_tokens": ext,
                "decode_tokens": dec,
                "batch_size": bs,
                "padding": pad,
                "graph_hit": hit,
                "eager": not hit,
                "host_ms": 2.0,
                "stream_ms": stream,
                "wall_start_us": wall_s,
                "wall_end_us": wall_e,
                "mono_start_ns": BASE_NS + idx * 1_000_000_000,
                "mono_end_ns": BASE_NS + idx * 1_000_000_000 + 500_000_000,
                "rid": "req-1",
                "kv_used_tokens": kv,
                "kv_used_pages": kv,
                "kv_cached_tokens": kv,
                "kv_free_tokens": 8192 - kv,
                "allocated": 225 * MIB,
                "reserved": 355 * MIB,
                "active": 225 * MIB,
                "peak_allocated": 225 * MIB + 50 * MIB,
                "peak_reserved": 355 * MIB + 50 * MIB,
                "peak_active": 225 * MIB + 50 * MIB,
                "num_alloc_retries": 0,
                "num_ooms": 0,
                "history_events": hist,
                "history_transient_peak_bytes": peak,
            }
        )
    add(1, 0, "startup_warmup", "EXTEND", True, False, 10, 10, 0, 1, 0, False, WALL_US - 10**6, WALL_US - 900_000, kv=10)
    add(2, 0, "startup_warmup", "DECODE", False, True, 1, 0, 1, 1, 0, True, WALL_US - 800_000, WALL_US - 700_000, kv=11)
    add(3, 1, "business", "EXTEND", True, False, 1024, 1024, 0, 1, 0, False, WALL_US, WALL_US + 1_000_000, kv=1024, hist=12, peak=15 * MIB)
    add(4, 1, "business", "EXTEND", True, False, 1024, 1024, 0, 1, 0, False, WALL_US + 1_100_000, WALL_US + 2_100_000, kv=2048, hist=2, peak=4 * MIB)
    add(5, 1, "business", "DECODE", False, True, 1, 0, 1, 1, 0, True, WALL_US + 2_200_000, WALL_US + 2_300_000, stream=0.5, kv=2049, hist=0, peak=0)
    add(6, 1, "business", "DECODE", False, True, 1, 0, 1, 1, 0, True, WALL_US + 2_400_000, WALL_US + 2_500_000, stream=0.5, kv=2050, hist=0, peak=0)
    add(7, 1, "business", "DECODE", False, True, 1, 0, 1, 1, 0, True, WALL_US + 2_600_000, WALL_US + 2_700_000, stream=0.5, kv=2051, hist=0, peak=0)
    return rows


def _history_events():
    events = []
    t = WALL_US + 200_000
    specs = [
        (0xA0000000, 4 * MIB, "sglang/srt/models/qwen3.py", 173, "qwen3_attention_forward"),
        (0xA1000000, 8 * MIB, "sglang/srt/models/qwen3.py", 300, "qwen3_mlp_forward"),
        (0xA2000000, 1 * MIB, "sglang/srt/sampling/sampler.py", 42, "sample"),
        (0xA3000000, 2 * MIB, "sglang/srt/layers/logits_processor.py", 55, "logits"),
        (0xA4000000, 4 * MIB, "sglang/srt/models/qwen3.py", 174, "second_chunk_activation"),
    ]
    for addr, size, fn, line, name in specs:
        events.append(
            {
                "action": "alloc",
                "addr": addr,
                "size": size,
                "stream": 0,
                "time_us": t,
                "pool_id": [0, 0],
                "frames": [{"name": name, "filename": fn, "line": line}],
            }
        )
        t += 50_000
        events.append(
            {
                "action": "free_requested",
                "addr": addr,
                "size": size,
                "stream": 0,
                "time_us": t,
                "pool_id": [0, 0],
                "frames": [{"name": "release", "filename": fn, "line": line + 1}],
            }
        )
        t += 10_000
        events.append(
            {
                "action": "free_completed",
                "addr": addr,
                "size": size,
                "stream": 0,
                "time_us": t,
                "pool_id": [0, 0],
                "frames": [],
            }
        )
        t += 40_000
    return events


def _samples(first_step_idx=3):
    return [
        {
            "purpose": "activation",
            "module_name": "model.layers.0.self_attn.qkv_proj",
            "module_type": "QKVParallelLinear",
            "layer_index": 0,
            "step_idx": first_step_idx,
            "window_idx": 1,
            "wall_us": WALL_US + 250_000,
            "numel": 1024 * 3072,
            "nbytes": 4 * MIB,
            "storage_nbytes": 4 * MIB,
            "shape": [1024, 3072],
            "dtype": "torch.bfloat16",
            "device": "cuda:0",
            "data_ptr": 0xA0000000,
            "storage_data_ptr": 0xA0000000,
            "source": "module_forward_hook",
            "confidence": "high",
        },
        {
            "purpose": "activation",
            "module_name": "model.layers.0.mlp.gate_up_proj",
            "module_type": "MergedColumnParallelLinear",
            "layer_index": 0,
            "step_idx": first_step_idx,
            "window_idx": 1,
            "wall_us": WALL_US + 300_000,
            "numel": 1024 * 12288,
            "nbytes": 8 * MIB,
            "storage_nbytes": 8 * MIB,
            "shape": [1024, 12288],
            "dtype": "torch.bfloat16",
            "device": "cuda:0",
            "data_ptr": 0xA1000000,
            "storage_data_ptr": 0xA1000000,
            "source": "module_forward_hook",
            "confidence": "high",
        },
    ]


def _write_fixture(
    root: Path,
    *,
    tp=1,
    e_ready_target=100 * MIB,
    e_end_target=100 * MIB,
    truncated=False,
    manifest_status="completed",
    http_status=200,
    completion_tokens=128,
    build_rank1=False,
):
    root.mkdir(parents=True, exist_ok=True)
    ready_snap = _snapshot("ready")
    end_snap = _snapshot("request_end")
    R = analysis.summarize_segments(ready_snap["segments"])["block_bytes"]
    D = 100 * MIB
    # E = T - F - D - R  =>  F = T - D - R - E
    F_base = T_BYTES - D
    F_ready = T_BYTES - D - R - e_ready_target
    F_end = T_BYTES - D - R - e_end_target
    timeline = {
        "baseline_start_ns": BASE_NS,
        "baseline_end_ns": BASE_NS + 2_000_000_000,
        "server_start_ns": BASE_NS + 2_000_000_000,
        "ready_detected_ns": BASE_NS + 5_000_000_000,
        "ready_ack_ns": BASE_NS + 5_100_000_000,
        "ready_idle_end_ns": BASE_NS + 7_000_000_000,
        "request_submit_ns": BASE_NS + 7_000_000_000,
        "request_response_ns": BASE_NS + 8_000_000_000,
        "idle_end_ns": BASE_NS + 10_000_000_000,
        "server_exit_ns": BASE_NS + 11_000_000_000,
        "post_exit_end_ns": BASE_NS + 13_000_000_000,
        "exit_code": 0,
    }
    manifest = {
        "schema": "sgmem.manifest.v1",
        "run_id": "fix",
        "mode": "smoke",
        "params": {
            "tp": tp,
            "dp": 1,
            "pp": 1,
            "gpus": list(range(tp)),
            "host": "127.0.0.1",
            "port": 30000,
            "dtype": "bfloat16",
            "context_length": 4096,
            "max_total_tokens": 8192,
            "max_running_requests": 1,
            "chunked_prefill_size": 1024,
            "cuda_graph_backend_decode": "full",
            "cuda_graph_bs_decode": [1],
            "cuda_graph_max_bs_decode": 1,
            "cuda_graph_backend_prefill": "disabled",
            "max_new_tokens": 128,
        },
        "runtime": {
            "sglang_version": "0.5.20",
            "sglang_import_path": "/repo/python/sglang/__init__.py",
            "git": {"commit": "abc123"},
            "torch_version": "2.13.0+cu130",
            "torch_cuda_version": "13.0",
            "torch_allocator_backend": "native",
            "kvcached": {"injected": False},
        },
        "model": {
            "requested_path": "/example/missing/Qwen/Qwen3-8B",
            "used_path": "/example/models/Qwen/Qwen3-8B",
            "note": "requested path missing; explicitly provided alternative (test fixture)",
        },
        "server_info": {
            "model_config_summary": {"architectures": ["Qwen3ForCausalLM"]}
        },
        "timeline": timeline,
        "status": manifest_status,
        "shutdown": {"exit_code": 0, "forced": manifest_status != "completed"},
        "request": {
            "input": {"count": 2048, "seed": 42, "sha256": "deadbeef"},
            "result": {
                "http_status": http_status,
                "prompt_tokens": 2048,
                "completion_tokens": completion_tokens,
                "error": None if http_status == 200 else "boom",
                "meta_info": {
                    "prompt_tokens": 2048,
                    "completion_tokens": completion_tokens,
                },
            },
        },
    }
    common.atomic_write_json(root / "manifest.json", manifest)
    common.atomic_write_json(
        root / "nvml_meta.json",
        {
            "driver_version": "620.70.06",
            "cuda_driver_version": 13050,
            "driver_reserved_supported": False,
            "driver_reserved_note": "total/free/used only",
            "gpus": [
                {
                    "index": 0,
                    "uuid": UUID,
                    "name": "NVIDIA A100-SXM4-40GB",
                    "total_bytes": T_BYTES,
                    "free_bytes": F_base,
                    "used_bytes": D,
                    "driver_reserved_bytes": None,
                }
            ],
        },
    )
    common.atomic_write_json(root / "nvml_stop.json", {"nvml_rows": 1, "proc_rows": 1})
    # NVML samples across phases (10ms spacing, median exact with noise)
    mono_samples = []
    def add_window(start_ns, end_ns, free_center):
        step = 10_000_000
        i = 0
        while True:
            mono = start_ns + i * step
            if mono > end_ns:
                break
            noise = (-2 * MIB, 0, 2 * MIB)[i % 3]
            mono_samples.append((mono, T_BYTES, free_center + noise, T_BYTES - (free_center + noise)))
            i += 1
    add_window(BASE_NS, BASE_NS + 2_000_000_000, F_base)
    add_window(BASE_NS + 5_250_000_000, BASE_NS + 7_000_000_000, F_ready)
    add_window(BASE_NS + 8_600_000_000, BASE_NS + 10_000_000_000, F_end)
    add_window(BASE_NS + 11_100_000_000, BASE_NS + 13_000_000_000, F_base)
    with (root / "nvml.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["mono_ns", "wall_ns", "gpu_index", "uuid", "total_bytes", "free_bytes", "used_bytes", "driver_reserved_bytes", "interval_ns"])
        prev = None
        for mono, total, free, used in mono_samples:
            w.writerow([mono, 1_700_000_000_000_000_000, 0, UUID, total, free, used, "", (mono - prev) if prev else ""])
            prev = mono
    with (root / "nvml_processes.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["mono_ns", "wall_ns", "gpu_index", "uuid", "pid", "used_bytes", "process_name", "rank"])
        w.writerow([BASE_NS + 5_500_000_000, 1, 0, UUID, 1234, 300 * MIB, "python", 0])
    # steps
    step_rows = _steps_rows()
    if truncated:
        for s in step_rows:
            if s["step_idx"] == 3:
                s["history_events"] = 15
    common.write_csv_rows(root / "rank0_steps.csv", list(step_rows[0].keys()), step_rows)
    # events
    events = [
        ("process_start", {}),
        ("cuda_context_init_end", {"device": "cuda:0"}),
        ("comm_init_end", {"tp_size": 1}),
        ("weight_load_end", {"model_class": "Qwen3ForCausalLM"}),
        ("kv_pool_alloc_end", {"capacity_tokens": 8192}),
        ("workspace_created", {"workspace_count": 1}),
        ("graph_capture_begin", {}),
        ("pre_capture_snapshot", {"file": "rank0_snapshot_pre_capture.json"}),
        ("graph_capture_end", {"graph": _graph_summary()}),
        ("ready", {"snapshot_file": "rank0_snapshot_ready.json"}),
        ("history_start", {"max_entries": 200000}),
        ("request_end", {"window_idx": 1}),
    ]
    with (root / "rank0_events.jsonl").open("w", encoding="utf-8") as f:
        for idx, (name, detail) in enumerate(events, 1):
            f.write(json.dumps({"seq": idx, "run_id": "fix", "rank": 0, "pid": 1234, "name": name, "mono_ns": BASE_NS + idx * 100_000_000, "wall_ns": 1, "detail": detail}) + "\n")
    # snapshots
    pre_seg = [
        {
            "segment_pool_id": [0, 0],
            "total_size": 100 * MIB,
            "blocks": [_block(0x10000000, 100 * MIB, "active_allocated")],
        }
    ]
    pre_snap = _snapshot("pre_capture", segments=pre_seg, stats={
        "allocated_bytes": 100 * MIB,
        "reserved_bytes": 100 * MIB,
        "active_bytes": 100 * MIB,
        "peak_allocated_bytes": 100 * MIB,
        "peak_reserved_bytes": 100 * MIB,
        "peak_active_bytes": 100 * MIB,
    })
    pre_snap["storages"] = {
        "weights": _storages()["weights"],
        "kv": [],
        "kv_metadata": [],
        "workspace": [],
        "logits": [],
        "sampling": [],
        "communication": [],
        "static_io": [],
    }
    pre_snap["graph"] = {"decode": None, "prefill": None}
    pre_snap["kv"] = {}
    pre_snap["workspace"] = {}
    pre_snap["communication"] = {}
    pre_snap["logits_sampling"] = {}
    common.atomic_write_json(root / "rank0_snapshot_pre_capture.json", pre_snap)
    ready_snap_out = dict(ready_snap)
    ready_snap_out["startup_peak_stats"] = {
        "peak_allocated_bytes": 300 * MIB,
        "peak_reserved_bytes": 400 * MIB,
    }
    common.atomic_write_json(root / "rank0_snapshot_ready.json", ready_snap_out)
    end_snap_out = dict(end_snap)
    end_snap_out["post_reset_stats"] = {
        "allocated_bytes": 225 * MIB,
        "reserved_bytes": 355 * MIB,
        "active_bytes": 225 * MIB,
    }
    end_snap_out["peaks_since_reset"] = {
        "peak_allocated_bytes": 275 * MIB,
        "peak_reserved_bytes": 405 * MIB,
        "peak_active_bytes": 275 * MIB,
        "peak_allocated_delta_bytes": 50 * MIB,
        "peak_reserved_delta_bytes": 50 * MIB,
        "peak_active_delta_bytes": 50 * MIB,
    }
    end_snap_out["window_stats"] = {"max_kv_used_tokens": 2051, "max_kv_used_pages": 2051.0}
    events_list = _history_events()
    if truncated:
        # Simulate a ring-buffer truncation by lowering max_entries to event count.
        max_entries = len(events_list)
    else:
        max_entries = 200000
    from sgmem import analysis as an
    replay = an.replay_history(ready_snap["segments"], events_list)
    verification = an.verify_history(replay, end_snap["segments"])
    history_summary = {
        "max_entries": max_entries,
        "event_count": len(events_list),
        "counts": replay["counts"],
        "truncated": bool(truncated),
        "history_complete": not truncated,
        "verification": {"matched": verification["matched"]},
        "replay": {
            "transient_peak_bytes": replay["transient_peak_bytes"],
            "peak_active_bytes": replay["peak_active_bytes"],
            "start_active_bytes": replay["start_active_bytes"],
            "final_active_bytes": replay["final_active_bytes"],
            "anomaly_count": len(replay["anomalies"]),
        },
        "request_release_events": {
            "free_requested": replay["counts"].get("free_requested", 0),
            "free_completed": replay["counts"].get("free_completed", 0),
        },
    }
    end_snap_out["history_summary"] = history_summary
    end_snap_out["activation_evidence"] = {
        "samples": an.analyze_samples(_samples(first_step_idx=3), replay),
        "first_eager_prefill": {"step_idx": 3},
        "note": "test fixture",
    }
    common.atomic_write_json(root / "rank0_snapshot_request_end.json", end_snap_out)
    with (root / "rank0_history.jsonl").open("w", encoding="utf-8") as f:
        for idx, ev in enumerate(replay["events"], 1):
            ev2 = dict(ev)
            ev2["seq"] = idx
            f.write(json.dumps(ev2) + "\n")
    common.atomic_write_json(
        root / "rank0_history_meta.json",
        {
            "run_id": "fix",
            "rank": 0,
            "pid": 1234,
            "window_idx": 1,
            "max_entries": max_entries,
            "event_count": len(events_list),
            "counts": replay["counts"],
            "truncated": bool(truncated),
            "history_complete": not truncated,
            "verification": verification,
            "start_snapshot_summary": an.summarize_segments(ready_snap["segments"]),
            "end_snapshot_summary": an.summarize_segments(end_snap["segments"]),
        },
    )
    common.atomic_write_json(
        root / "rank0.proc.json",
        {
            "rank": 0,
            "tp_rank": 0,
            "pp_rank": 0,
            "pid": 1234,
            "physical_gpu_index": 0,
            "uuid": UUID,
            "device_name": "NVIDIA A100-SXM4-40GB",
            "total_bytes": T_BYTES,
        },
    )
    common.atomic_write_json(
        root / "rank0.ready.ack",
        {
            "rank": 0,
            "pid": 1234,
            "uuid": UUID,
            "gpu_index": 0,
            "mono_ns": timeline["ready_ack_ns"],
            "ready_snapshot_mono_ns": ready_snap["mono_ns"],
        },
    )
    common.atomic_write_json(
        root / "rank0.request_end.ack",
        {
            "rank": 0,
            "pid": 1234,
            "uuid": UUID,
            "gpu_index": 0,
            "mono_ns": timeline["request_response_ns"] + 100_000_000,
            "snapshot_mono_ns": end_snap["mono_ns"],
        },
    )
    # rank1 intentionally empty in missing-rank tests
    return manifest, timeline, R, F_base, F_ready, F_end


class OfflineFixtureTests(unittest.TestCase):
    def test_reconciliation_formula_and_median_alignment(self):
        rows = []
        for i in range(30):
            rows.append(
                {
                    "mono_ns": 1000 + i * 10,
                    "uuid": UUID,
                    "total_bytes": 10240 * MIB,
                    "free_bytes": 9740 * MIB + (-2 if i % 3 == 0 else (0 if i % 3 == 1 else 2)) * MIB,
                    "used_bytes": 500 * MIB,
                    "interval_ns": 10,
                }
            )
        st = analysis.stable_window_stats(rows, UUID, 1000, 1300)
        self.assertEqual(st["sample_count"], 30)
        self.assertEqual(st["free_bytes"]["median"], 9740 * MIB)
        rec = analysis.compute_reconciliation(
            total_bytes=10240 * MIB,
            free_bytes=9740 * MIB,
            baseline_non_idle_bytes=100 * MIB,
            torch_reserved_bytes=300 * MIB,
            external_evidence_bytes=0,
        )
        self.assertEqual(rec["E_bytes"], 100 * MIB)
        self.assertAlmostEqual(
            rec["E_over_non_idle"], 100 * MIB / (500 * MIB), places=6
        )
        self.assertTrue(rec["within_threshold"])
        self.assertFalse(rec["negative_residual"])
        neg = analysis.compute_reconciliation(
            total_bytes=10240 * MIB,
            free_bytes=10240 * MIB - 100 * MIB,
            baseline_non_idle_bytes=100 * MIB,
            torch_reserved_bytes=300 * MIB,
        )
        self.assertEqual(neg["E_bytes"], -300 * MIB)
        self.assertTrue(neg["negative_residual"])
        self.assertFalse(neg["within_threshold"])

    def test_summarize_segments_and_conservation(self):
        summ = analysis.summarize_segments(_segments())
        self.assertTrue(summ["conservation_ok"])
        self.assertEqual(summ["segment_block_delta_bytes"], 0)
        self.assertEqual(
            summ["active_allocated_bytes"]
            + summ["active_awaiting_free_bytes"]
            + summ["inactive_bytes"],
            summ["block_bytes"],
        )
        self.assertEqual(summ["block_bytes"], 355 * MIB)
        self.assertEqual(summ["reserved_segment_bytes"], 355 * MIB)
        self.assertEqual(summ["pools"]["(0,1)"]["reserved_bytes"], 50 * MIB)

    def test_view_and_tied_storage_dedupe(self):
        recs = [
            {
                "purpose": "weights",
                "storage_ptr": 0x1000,
                "storage_nbytes": 4 * MIB,
                "names": ["embed.weight"],
                "views": [{"name": "embed.weight", "offset_bytes": 0, "nbytes": 4 * MIB}],
                "source": "model.named_parameters",
                "confidence": "high",
            },
            {
                "purpose": "weights",
                "storage_ptr": 0x1000,
                "storage_nbytes": 4 * MIB,
                "names": ["lm_head.weight"],
                "views": [{"name": "lm_head.weight", "offset_bytes": 0, "nbytes": 4 * MIB}],
                "source": "model.named_parameters",
                "confidence": "high",
            },
            {
                "purpose": "weights",
                "storage_ptr": 0x2000,
                "storage_nbytes": 2 * MIB,
                "names": ["proj.weight"],
                "views": [{"name": "proj.weight", "offset_bytes": 1 * MIB, "nbytes": 1 * MIB}],
                "source": "model.named_parameters",
                "confidence": "high",
            },
        ]
        deduped = analysis.dedupe_storage_records(recs)
        self.assertEqual(len(deduped), 2)
        first = [x for x in deduped if x["storage_ptr"] == 0x1000][0]
        self.assertEqual(sorted(first["names"]), ["embed.weight", "lm_head.weight"])
        self.assertEqual(first["storage_nbytes"], 4 * MIB)
        snap = {
            "segments": [
                {
                    "segment_pool_id": [0, 0],
                    "total_size": 8 * MIB,
                    "blocks": [
                        _block(0x1000, 4 * MIB, "active_allocated"),
                        _block(0x2000, 4 * MIB, "active_allocated"),
                    ],
                }
            ],
            "storages": {"weights": recs},
        }
        res = analysis.match_snapshot_storages(
            snap,
            graph_pool_id=None,
            snapshot_kind="ready",
            run_id="fix",
            rank=0,
            pid=1,
            uuid=UUID,
            gpu_index=0,
            time_ns=1,
        )
        weight_rows = [r for r in res["block_rows"] if r["purpose"] == "weights"]
        self.assertEqual(len(weight_rows), 2)
        self.assertEqual(sum(r["bytes"] for r in weight_rows), 8 * MIB)
        self.assertEqual(sum(r["bytes"] for r in res["storage_only_rows"]), 0)

    def test_address_reuse_generations(self):
        start = []
        events = [
            {"action": "alloc", "addr": 0x1000, "size": 100, "time_us": 10, "pool_id": [0, 0], "frames": [{"name": "a", "filename": "f.py", "line": 1}]},
            {"action": "free_requested", "addr": 0x1000, "size": 100, "time_us": 20, "pool_id": [0, 0], "frames": []},
            {"action": "free_completed", "addr": 0x1000, "size": 100, "time_us": 30, "pool_id": [0, 0], "frames": []},
            {"action": "alloc", "addr": 0x1000, "size": 200, "time_us": 40, "pool_id": [0, 0], "frames": [{"name": "b", "filename": "f.py", "line": 2}]},
            {"action": "free_requested", "addr": 0x1000, "size": 200, "time_us": 50, "pool_id": [0, 0], "frames": []},
        ]
        replay = analysis.replay_history(start, events)
        self.assertEqual(replay["counts"].get("alloc"), 2)
        self.assertEqual(replay["counts"].get("free_requested"), 2)
        self.assertEqual(replay["counts"].get("free_completed"), 1)
        gens = [e["alloc_gen"] for e in replay["events"] if e["action"] == "alloc"]
        self.assertEqual(gens, ["h1", "h2"])
        self.assertEqual(replay["final_active_bytes"], 0)
        self.assertEqual(replay["final_awaiting_bytes"], 200)
        end = [
            {
                "segment_pool_id": [0, 0],
                "total_size": 1024,
                "blocks": [
                    {"address": 0x1000, "size": 200, "requested_size": 200, "state": "active_awaiting_free", "frames": []},
                    {"address": 0x2000, "size": 824, "requested_size": 0, "state": "inactive", "frames": []},
                ],
            }
        ]
        ver = analysis.verify_history(replay, end)
        self.assertTrue(ver["matched"])
        self.assertEqual(ver["snapshot_awaiting_bytes"], 200)
        self.assertEqual(len(replay["anomalies"]), 0)

    def test_shared_graph_pool_and_shared_block(self):
        segs = _segments()
        # Duplicate the graph-pool segment to emulate two capture entries sharing one pool.
        graph_seg = dict(segs[1])
        segs.append(graph_seg)
        pools = analysis.summarize_segments(segs)["pools"]
        self.assertEqual(len(pools), 2)
        self.assertEqual(pools["(0,1)"]["reserved_bytes"], 100 * MIB)
        self.assertEqual(pools["(0,1)"]["active_allocated_bytes"], 40 * MIB)
        snap = {
            "segments": _segments(),
            "storages": _storages(),
        }
        res = analysis.match_snapshot_storages(
            snap,
            graph_pool_id=(0, 1),
            snapshot_kind="ready",
            run_id="fix",
            rank=0,
            pid=1,
            uuid=UUID,
            gpu_index=0,
            time_ns=1,
        )
        shared_rows = [r for r in res["block_rows"] if r["shared"]]
        self.assertEqual(len(shared_rows), 1)
        self.assertEqual(shared_rows[0]["purpose"], "shared(logits+static_io)")
        self.assertEqual(shared_rows[0]["bytes"], 10 * MIB)
        self.assertEqual(shared_rows[0]["pool"], "default")
        self.assertEqual(shared_rows[0]["state"], "active_allocated")
        graph_rows = [r for r in res["block_rows"] if r["pool"] == "graph_private"]
        self.assertEqual(sum(r["bytes"] for r in graph_rows if r["live"]), 20 * MIB)
        self.assertEqual(sum(r["bytes"] for r in graph_rows if not r["live"]), 30 * MIB)
        self.assertEqual(res["crosstab"].get("shared(logits+static_io)||default"), 10 * MIB)

    def test_complete_fixture_passes_and_shared_attribution(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _write_fixture(root)
            summary = report.generate_report(root)
            self.assertEqual(summary["overall"], "PASS", summary["coverage"])
            # breakdown.csv has shared block counted once
            rows = common.read_csv_dicts(root / "breakdown.csv")
            ready_rows = [r for r in rows if r["snapshot"] == "ready" and r["row_role"] == "block"]
            shared = [r for r in ready_rows if r["shared"] == "True" or r["shared"] is True]
            self.assertEqual(len(shared), 1)
            self.assertEqual(shared[0]["purpose"], "shared(logits+static_io)")
            self.assertEqual(int(shared[0]["bytes"]), 10 * MIB)
            # crosstab sums to R (blocks)
            total_ready = sum(int(r["bytes"]) for r in ready_rows)
            recon = common.read_csv_dicts(root / "reconciliation.csv")
            ready_rec = [r for r in recon if r["checkpoint"] == "ready"][0]
            self.assertEqual(int(ready_rec["R_bytes"]), total_ready)
            self.assertEqual(int(float(ready_rec["E_bytes"])), 100 * MIB)
            self.assertEqual(ready_rec["within_threshold"].lower(), "true")
            # activation evidence in breakdown
            act_rows = [r for r in rows if r["purpose"] == "activation" and r["row_role"] == "activation_observed"]
            self.assertTrue(any("qkv_proj" in r["detail"] for r in act_rows))
            self.assertTrue(any("gate_up_proj" in r["detail"] for r in act_rows))
            # report.md and pie chart exist
            self.assertTrue((root / "report.md").exists())
            self.assertTrue((root / "memory_pie.png").exists() or (root / "memory_pie.svg").exists())
            self.assertTrue((root / "coverage.csv").exists())

    def test_negative_residual_preserved(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _write_fixture(root, e_ready_target=-300 * MIB, e_end_target=-300 * MIB)
            summary = report.generate_report(root)
            self.assertEqual(summary["overall"], "PARTIAL")
            recon = common.read_csv_dicts(root / "reconciliation.csv")
            ready_rec = [r for r in recon if r["checkpoint"] == "ready"][0]
            self.assertEqual(int(float(ready_rec["E_bytes"])), -300 * MIB)
            self.assertEqual(ready_rec["negative_residual"].lower(), "true")
            self.assertEqual(ready_rec["within_threshold"].lower(), "false")
            cov = {r["item"]: r for r in summary["coverage"]}
            self.assertEqual(cov["reconciliation_ready_rank_0"]["status"], "PARTIAL")
            # no forced classification: unknown block remains unknown_torch
            rows = common.read_csv_dicts(root / "breakdown.csv")
            unknown = [
                r
                for r in rows
                if r["snapshot"] == "ready" and r["purpose"] == "unknown_torch"
            ]
            self.assertEqual(sum(int(r["bytes"]) for r in unknown), 30 * MIB)

    def test_missing_rank_fails(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _write_fixture(root, tp=2, build_rank1=False)
            summary = report.generate_report(root)
            self.assertEqual(summary["overall"], "FAIL")
            cov = {r["item"]: r for r in summary["coverage"]}
            self.assertEqual(cov["all_ranks_present"]["status"], "FAIL")
            self.assertEqual(cov["rank_1_data"]["status"], "FAIL")
            self.assertIn("rank1_steps.csv", cov["rank_1_data"]["evidence_files"])

    def test_history_truncation_partial(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _write_fixture(root, truncated=True)
            summary = report.generate_report(root)
            self.assertEqual(summary["overall"], "PARTIAL")
            cov = {r["item"]: r for r in summary["coverage"]}
            self.assertEqual(cov["rank_0_history"]["status"], "PARTIAL")
            self.assertEqual(cov["rank_0_activation"]["status"], "PARTIAL")
            self.assertIn("history truncated", cov["rank_0_activation"]["detail"])
            self.assertIn("whole-request", cov["rank_0_activation"]["detail"])
            # sample sizes still listed even with truncation
            rows = common.read_csv_dicts(root / "breakdown.csv")
            act_rows = [r for r in rows if r["purpose"] == "activation" and r["row_role"] == "activation_observed"]
            self.assertTrue(act_rows)

    def test_request_failure_fails(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _write_fixture(root, manifest_status="failed", http_status=500, completion_tokens=0)
            summary = report.generate_report(root)
            self.assertEqual(summary["overall"], "FAIL")
            cov = {r["item"]: r for r in summary["coverage"]}
            self.assertEqual(cov["request_success"]["status"], "FAIL")
            self.assertEqual(cov["server_lifecycle"]["status"], "FAIL")

    def test_unreadable_manifest_fails(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "manifest.json").write_text("{not json", encoding="utf-8")
            summary = report.generate_report(root)
            self.assertEqual(summary["overall"], "FAIL")
            self.assertTrue((root / "report.md").exists())


if __name__ == "__main__":
    unittest.main()
