"""cuBLAS/cuBLASLt GEMM microbenchmark with hook-attributable workspace behavior."""
import json
import os
import time

import torch

MARKER = os.environ.get("SGMEM_BENCH_MARKER", "/tmp/cublas_markers.jsonl")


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
# Fully create the CUDA context before marking context_ready so the measured
# matmul increment excludes context-associated overhead.
_warm_stream = torch.cuda.Stream()
_warm_event = torch.cuda.Event()
torch.cuda.synchronize()
del _warm_stream, _warm_event
mark("context_ready")
time.sleep(1.2)
dtype = getattr(torch, os.environ.get("SGMEM_CUBLAS_DTYPE", "bfloat16"))
n = int(os.environ.get("SGMEM_CUBLAS_N", "1024"))
a = torch.randn(n, n, device="cuda", dtype=dtype)
b = torch.randn(n, n, device="cuda", dtype=dtype)
torch.cuda.synchronize()
mark("before_matmul", f"n={n} dtype={dtype} user_tensor_bytes={2 * n * n * a.element_size()}")
time.sleep(0.8)
c = a @ b
torch.cuda.synchronize()
mark("after_matmul", f"output_tensor_bytes={n * n * c.element_size()}")
time.sleep(1.5)
# second call to verify steady-state workspace reuse
d = a @ b
torch.cuda.synchronize()
mark("after_second_matmul")
time.sleep(0.8)
del a, b, c, d
torch.cuda.synchronize()
mark("before_exit")
time.sleep(0.5)
mark("process_exit")
