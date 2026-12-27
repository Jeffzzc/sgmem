"""One rank of an NCCL all-reduce memory microbenchmark."""
import json
import os
import sys
import time

import torch
import torch.distributed as dist

MARKER = os.environ.get("SGMEM_BENCH_MARKER", "/tmp/nccl_rank_markers.jsonl")
RANK = int(os.environ.get("RANK", "0"))
WORLD = int(os.environ.get("WORLD_SIZE", "2"))
LOCAL_RANK = int(os.environ.get("LOCAL_RANK", str(RANK)))
MIB = 1024 * 1024


def mark(phase, detail=""):
    row = {
        "phase": phase,
        "rank": RANK,
        "world": WORLD,
        "wall_ns": time.time_ns(),
        "mono_ns": time.monotonic_ns(),
        "detail": detail,
    }
    with open(MARKER, "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
    print("PHASE", RANK, phase, detail, flush=True)


mark("process_start")
torch.cuda.init()
torch.cuda.set_device(LOCAL_RANK)
# Fully initialize the CUDA context before the context_ready phase.
_warm_stream = torch.cuda.Stream()
_warm_event = torch.cuda.Event()
torch.cuda.synchronize()
del _warm_stream, _warm_event
mark("context_ready")
time.sleep(1.0)
port = os.environ.get("MASTER_PORT", "29555")
os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
dist.init_process_group(
    backend="nccl",
    init_method=f"tcp://127.0.0.1:{port}",
    rank=RANK,
    world_size=WORLD,
)
torch.cuda.synchronize()
mark("nccl_comm_ready")
time.sleep(1.0)
# First collective triggers NCCL communicator buffer allocation on first use.
warm = torch.empty(1 * MIB, dtype=torch.uint8, device=f"cuda:{LOCAL_RANK}")
torch.cuda.synchronize()
mark("before_first_collective", "size_mib=1")
dist.all_reduce(warm, op=dist.ReduceOp.SUM)
torch.cuda.synchronize()
del warm
torch.cuda.empty_cache()
torch.cuda.synchronize()
mark("first_collective_done", "warmup_size_mib=1")
time.sleep(1.0)
sizes_mib = [int(x) for x in os.environ.get("SGMEM_NCCL_SIZES_MIB", "1,16,64,256").split(",") if x.strip()]
for size_mib in sizes_mib:
    nbytes = size_mib * MIB
    mark("before_alloc_tensor", f"size_mib={size_mib}")
    x = torch.empty(nbytes, dtype=torch.uint8, device=f"cuda:{LOCAL_RANK}")
    torch.cuda.synchronize()
    mark("before_allreduce", f"size_mib={size_mib} user_tensor_bytes={nbytes}")
    time.sleep(0.4)
    dist.all_reduce(x, op=dist.ReduceOp.SUM)
    torch.cuda.synchronize()
    mark("after_allreduce", f"size_mib={size_mib} user_tensor_bytes={nbytes}")
    time.sleep(0.5)
    del x
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    mark("after_free_tensor", f"size_mib={size_mib}")
    time.sleep(0.3)
mark("before_destroy")
time.sleep(0.8)
dist.destroy_process_group()
torch.cuda.synchronize()
mark("after_destroy")
time.sleep(0.8)
mark("process_exit")
