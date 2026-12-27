# sgmem · GPU memory attribution for SGLang

Profile SGLang workers with NVML, PyTorch allocator history and optional native CUDA tracing via CUPTI. Inspect per-rank memory usage, activation peaks, graph pools and signed residuals in an offline HTML report.

## Quick start

From this repository, in the Python environment used by your SGLang server:

```bash
python -m pip install './sgmem[live,png]'
python -m sgmem doctor --native --model "$MODEL"
python -m sgmem wrap --native --out results/run -- python -m sglang.launch_server --model-path "$MODEL" --tp-size "$TP"
```

Set MODEL, TP and CUDA_VISIBLE_DEVICES for your allocation. Send the normal workload to the server, then shut it down to finalize the report. Native collection requires Linux, a C++17 compiler and a CUDA toolkit with CUPTI and cuBLAS headers. Set CUDA_HOME if needed. Keep traces private as they may contain local paths and request data.

## Offline use

```bash
python -m pip install ./sgmem
python -m sgmem report --input results/run --out results/report
python -m unittest discover -s test/sgmem -p '*offline.py'
```

Open results/report/native/report.html for a native run or results/report/report.html for Torch-only results. Activation is estimated from allocation stacks. Timeline generation requires a verified request history.

- [Usage and build guide](sgmem/README.md)
- [Agent skill](.agents/skills/sglang-memory/SKILL.md) — copy this skill directory to another workspace to reuse the workflow.
