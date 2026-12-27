# sgmem 1.1

Install the wheel into the Python environment used to launch SGLang. The package
keeps the existing SGLang and Torch installations. Use Linux, Bash, a C++17
compiler and a matching CUDA toolkit with CUPTI and cuBLAS headers for live
native collection. Set CUDA_HOME if the default nvcc is unsuitable.

```bash
python -m pip install 'sgmem[live,png]==1.1.0' --find-links .
python -m sgmem doctor --native --model "$MODEL"
python -m sgmem wrap --native --out "$RUN" -- python -m sglang.launch_server --model-path "$MODEL" --tp-size "$TP"
```

Set CUDA_VISIBLE_DEVICES before launch. Pass the original command after --.
For a fixed single-request acceptance run on idle physical devices use the following.

```bash
python -m sgmem smoke --native --calibrate --model "$MODEL" --tp "$TP" --gpus "$GPUS" --out "$RUN"
```

Calibration is opt-in and creates two primary contexts in separate processes per
GPU. Omit --calibrate to leave this estimate unresolved. The resources subcommand
performs a separate diagnostic and never subtracts its findings from application runs.

For offline analysis use Python 3.10+ and install the wheel without extras.
Pillow is optional. Copy the manifest, NVML CSVs and metadata, rank files, logs,
request files, native/raw and calibration alongside each other. Preserve sensitive
traces locally. Use a separate output directory to retain previous reports.

```bash
python -m sgmem report --input "$RUN" --out "$REPORT"
python -m sgmem compare --input "$REPORT" "$OTHER_REPORT" --out "$COMPARISON"
```

Read native/report.md and native/collector_coverage.csv alongside the original
Torch report. Signed unexplained bytes equal the original residual less directly
measured physical allocations and paired estimates. Check both coverage tables.
Do not reuse differential files across runs. The original TP2/TP4 master_report
and overall_pie scripts are historical experiments. Use report and compare for
portable analyses. Copy the included sglang-memory folder to .agents/skills in a
target workspace to enable the agent workflow.

Build from the source checkout using the repository Python and setuptools.

```bash
uv build --wheel --no-build-isolation --python .venv/bin/python sgmem --out-dir results/sgmem-dist
.venv/bin/python -m unittest discover -s test/sgmem
```

GPU collector tests require an explicitly set SGMEM_TEST_GPU and a manually built
collector from bash sgmem/native/csrc/build.sh. The CLI builds its own cached copy.

## Full GPU breakdown and inference timeline

Open native/report.html for the self-contained Native report, or report.html
for a Torch-only run. The primary capacity chart shows all GPUs at the same
estimated activation peak. The checkpoint chart uses request-end idle values.
Only verified allocation histories support peak replay. With missing history
the report uses the available checkpoint. Private-pool blocks count only in
Torch Graph Pool. Default-pool allocations use their individual purposes.
The timeline CSV contains bytes at allocator events and regular sample points.
The display retains the peak transient sample in each horizontal pixel.
External memory uses the nearest NVML sample. The peak pie carries forward
external categories that agree at both checkpoints as estimates.
