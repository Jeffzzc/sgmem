"""PyTorch CUDA initialization benchmark with phase markers."""
import json
import os
import time

import torch

MARKER = os.environ.get("SGMEM_BENCH_MARKER", "/tmp/pytorch_init_markers.jsonl")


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
mark("context_ready")
time.sleep(1.5)
stream = torch.cuda.Stream()
event = torch.cuda.Event()
mark("stream_event_ready")
time.sleep(1.5)
# First tiny CUDA op: captures lazy PyTorch/CUDA runtime initialization after
# the full primary context exists (no model tensors or inference workload).
xt = torch.empty(1024, device="cuda", dtype=torch.float32)
xt.add_(1.0)
torch.cuda.synchronize()
mark("after_first_op", "torch.empty(1024)+add_")
time.sleep(1.5)
del xt, stream, event
torch.cuda.synchronize()
mark("before_exit")
time.sleep(0.5)
mark("process_exit")
