#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
if [[ -f "$root/sgmem/__main__.py" ]]; then
    export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
    if [[ -x "$root/.venv/bin/python" ]]; then
        exec "$root/.venv/bin/python" -m sgmem "$@"
    fi
fi
exec "${SGMEM_PYTHON:-python}" -m sgmem "$@"
