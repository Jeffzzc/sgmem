"""Minimal FlashInfer single-decode attention microbenchmark."""
import json
import os
import time

import torch
import flashinfer

MARKER = os.environ.get("SGMEM_BENCH_MARKER", "/tmp/flashinfer_markers.jsonl")


def mark(phase, detail=""):
    row = {
        "phase": phase,
        "wall_ns": time.time_ns(),
        "mono_ns": time.monotonic_ns(),
        "detail": detail,
    }
    with open(MARKER, "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
    print("PHASE", phase, detail, flush=True)


mark("process_start")
torch.cuda.init()
_warm_stream = torch.cuda.Stream()
_warm_event = torch.cuda.Event()
torch.cuda.synchronize()
del _warm_stream, _warm_event
mark("context_ready")
time.sleep(1.2)
num_qo_heads = 32
num_kv_heads = 8
head_dim = 128
kv_len = 4096
q = torch.randn(num_qo_heads, head_dim, device="cuda", dtype=torch.bfloat16)
k = torch.randn(kv_len, num_kv_heads, head_dim, device="cuda", dtype=torch.bfloat16)
v = torch.randn(kv_len, num_kv_heads, head_dim, device="cuda", dtype=torch.bfloat16)
torch.cuda.synchronize()
mark("before_flashinfer_decode", "q=32x128 k/v=4096x8x128 bf16")
time.sleep(0.8)
out = flashinfer.single_decode_with_kv_cache(q, k, v, kv_layout="NHD")
torch.cuda.synchronize()
mark("after_flashinfer_decode", f"out_shape={list(out.shape)}")
time.sleep(1.5)
out2 = flashinfer.single_decode_with_kv_cache(q, k, v, kv_layout="NHD")
torch.cuda.synchronize()
mark("after_second_decode")
time.sleep(0.8)
del q, k, v, out, out2
torch.cuda.synchronize()
mark("before_exit")
time.sleep(0.5)
mark("process_exit")
