#!/usr/bin/env bash
# Build a local deployment archive. Keep captures, caches and model files out.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
out="${1:-results/sgmem-dist}"
mkdir -p "$out"
python="${SGMEM_PYTHON:-$root/.venv/bin/python}"
uv build --offline --no-build-isolation --python "$python" --wheel sgmem --out-dir "$out"
version="$("$python" -c 'from sgmem import __version__; print(__version__)')"
wheel="sgmem-$version-py3-none-any.whl"
tar -czf "$out/sgmem-$version.tar.gz" -C "$root/sgmem" README.md \
    -C "$root/.agents/skills" sglang-memory/SKILL.md sglang-memory/scripts/sgmem.sh \
    -C "$root/test/sgmem" test_native_offline.py test_portable_offline.py test_sgmem_offline.py \
    -C "$(realpath "$out")" "$wheel"
