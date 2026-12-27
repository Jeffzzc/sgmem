"""CUDA Graph capture/instantiate/replay/destroy memory benchmark."""
import json
import os
import time

import torch
from cuda.bindings import runtime as rt

MARKER = os.environ.get("SGMEM_BENCH_MARKER", "/tmp/graph_markers.jsonl")
OUTDIR = os.path.dirname(MARKER) or "."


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


def graph_attrs():
    out = {}
    for name in (
        "cudaGraphMemAttrUsedMemCurrent",
        "cudaGraphMemAttrUsedMemHigh",
        "cudaGraphMemAttrReservedMemCurrent",
        "cudaGraphMemAttrReservedMemHigh",
    ):
        try:
            attr = getattr(rt.cudaGraphMemAttributeType, name)
            err, val = rt.cudaDeviceGetGraphMemAttribute(0, attr)
            out[name] = int(val) if int(err) == 0 else {"error": int(err)}
        except Exception as exc:
            out[name] = {"error": str(exc)}
    return out


mark("process_start")
torch.cuda.init()
_warm_stream = torch.cuda.Stream()
_warm_event = torch.cuda.Event()
torch.cuda.synchronize()
del _warm_stream, _warm_event
mark("context_ready", json.dumps({"graph_attrs": graph_attrs()}))
time.sleep(1.2)
static_x = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16)
s = torch.cuda.Stream()
with torch.cuda.stream(s):
    static_out = static_x * 2
    torch.cuda.synchronize()
    mark("before_capture", json.dumps({"graph_attrs": graph_attrs()}))
    time.sleep(0.8)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        static_out = static_x * 2
    mark("graph_captured", json.dumps({"graph_attrs": graph_attrs()}))
    time.sleep(1.2)
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    mark("graph_replayed", json.dumps({"graph_attrs": graph_attrs()}))
    time.sleep(1.0)
    # Torch allocator snapshot while graph and private pool exist.
    try:
        snap = torch.cuda.memory._snapshot()
        with open(os.path.join(OUTDIR, "torch_snapshot_graph_live.json"), "w", encoding="utf-8") as f:
            json.dump(snap, f, default=str)
    except Exception as exc:
        print("snapshot error", exc, flush=True)
    del g
    torch.cuda.synchronize()
    try:
        err, = rt.cudaDeviceGraphMemTrim(0)
        trim_result = int(err)
    except Exception as exc:
        trim_result = str(exc)
    mark("graph_destroyed_trimmed", json.dumps({"graph_attrs": graph_attrs(), "trim_result": trim_result}))
    time.sleep(1.0)
    del static_x, static_out
    torch.cuda.synchronize()
    mark("before_exit", json.dumps({"graph_attrs": graph_attrs()}))
    time.sleep(0.4)
mark("process_exit")
