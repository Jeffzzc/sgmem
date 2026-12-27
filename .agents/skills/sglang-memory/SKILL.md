---
name: sglang-memory
description: Analyze SGLang GPU memory by rank and checkpoint. Use sgmem for 显存分析, NCCL, Custom AllReduce, CUDA context, driver, module, cuBLAS, graph, Torch pool, KV, workspace, native CUPTI, VMM/IPC and offline reconciliation.
---

# SGLang memory analysis

Use scripts/sgmem.sh or python -m sgmem from the target SGLang environment.
In the source tree use the repository .venv. For a portable deployment install the
sgmem wheel into the target interpreter and copy this skill folder. The live extra
requires nvidia-ml-py and requests. Preserve the installed Torch and SGLang versions.
Offline reports need only Python 3.10+ and the wheel. Pillow adds PNG output.

## Choose the workflow

- Start from saved artifacts if available. Preserve raw inputs with a separate --out.
- For live work use only the specified model, idle allocated physical GPUs and approved
  budget. Respect CUDA_VISIBLE_DEVICES. Never substitute checkpoints. Do not add
  extra requests, calibration, ablations or benchmarks without an appropriate budget.
  Terminate only servers started for this run and check post-exit NVML recovery.
- Run doctor --native first. Verify model, versions, allocator, driver, hardware,
  snapshot APIs, kvcached, compiler and collector loading. Set CUDA_HOME to the
  chosen toolkit with CUPTI and cuBLAS headers. A loadable collector still requires
  per-worker coverage verification. Avoid simultaneous Nsight Systems or another
  CUPTI subscriber. If native mode fails, record the reason and label any Torch-only
  fallback explicitly.
- Use wrap to preserve an existing launch and workload. Match the original visible
  GPU order and TP. Wrap waits for normal requests and server exit. Do not assume
  a request-end checkpoint exists. Already running workers require a restart for
  injection. Keep PP=1 for rank-indexed files. DP/EP and multinode runs are unverified.
- Smoke runs one startup and one business request. Defaults are BF16, context 4096,
  KV capacity 8192 tokens, chunked prefill 1024, decode graph bs=1, input 2048,
  output 128 and seed 42. Distinguish built-in warmup from the business request.
- --calibrate runs a separate primary-context program twice per device before
  startup, first without CUPTI and then with CUPTI. Use physical indices. Save
  calibration/differential.json alongside the run. Do not transfer calibration
  between environments. Without it, context overhead stays in the residual.
- The resources command runs a separate no-model diagnostic for streams, module
  load, first launch, graph instantiate, launch, destroy and async pool trim.
  Keep these sequential differences outside the application totals.

## Commands

Replace shell variables with the actual authorized paths and devices.
Use a fresh folder for each capture or benchmark.

```bash
python -m sgmem doctor --native --model "$MODEL"
python -m sgmem wrap --native --out "$RUN" -- python -m sglang.launch_server --model-path "$MODEL" --tp-size "$TP"
python -m sgmem smoke --native --calibrate --model "$MODEL" --tp "$TP" --gpus "$GPUS" --out "$RUN"
python -m sgmem report --input "$RUN" --out "$REPORT"
python -m sgmem compare --input "$REPORT" "$OTHER_REPORT" --out "$COMPARISON"
python -m sgmem resources --gpu "$GPU" --out "$BENCH"
```

Report automatically reads native/raw and paired calibration. For historical
runs with separate calibration use --differential only with matching evidence.
Use compare for arbitrary models, capacities and TP. The historical
sgmem.native.master_report and overall_pie scripts describe the original
Qwen3 experiment matrix and are unsuitable for general reporting.

## Interpret and verify

1. Check manifest.json for run status, ranks, server flags, model, versions,
   NVML UUIDs, device order and interference. Check coverage.csv and
   native/collector_coverage.csv separately. Report missing ranks, failed requests,
   incomplete snapshots, dropped records, enable errors and history truncation.
   Never treat a missing record as a measured zero.
2. Use breakdown.csv, rank snapshots and history for weights, KV, activation
   peaks, workspace, static IO and shared storage. Distinguish graph private
   pools from default-pool graph references. Never retain tensor references,
   call empty_cache, or allocate, synchronize or snapshot inside graph capture.
3. At ready and request_end_idle reconcile each GPU using native/full_reconciliation.csv.
   T is NVML capacity, F stable free, D idle baseline, R Torch reserved.
   E_old = T - F - D - R. E_new = E_old - X_direct - X_diff.
   The context and collector split already sums to X_diff. Preserve signed E_new.
   Report coverage against E_old and residual share of non-idle separately.
   Flag abs(E_new) above max(256 MiB, 2% non-idle). A Torch-only residual can be
   PARTIAL while Native passes. Show both and distinguish all other failed checks.
4. A means object identity, B library or stack, C controlled differential or
   scoped candidate, D heuristic and U unknown. Only A/B external physical bytes
   count directly. Deduct C only via explicit calibration. Review
   native/attribution_evidence.csv, unknown_allocations.csv and resource_counts.csv.
   Identify NCCL, Custom AllReduce, context, cuBLAS workspace vs internal allocations,
   driver, modules, graph executables, other native and remaining unknown.
5. Exclude host memory, virtual reservations, remote imports, duplicate mappings,
   Torch overlaps and pool configuration sizes. Distinguish requested symmetric
   storage from rounded VMM physical bytes and Torch local buffers. Do not sum
   repeated cuBLAS hooks. Cubin sizes and graph counts are diagnostic. Imported
   POSIX fd numbers across processes do not establish physical identity.
6. Present per-rank and aggregate totals, largest rank differences, actual
   evidence paths, missing confidence and the next focused diagnostic if needed.
   Avoid presenting controlled microbenchmark deltas as additive application cost.
