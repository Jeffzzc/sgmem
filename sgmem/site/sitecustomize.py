"""Automatic worker injection entrypoint loaded via PYTHONPATH."""

import os

if os.environ.get("SGMEM_ENABLE", "0") == "1":
    try:
        from sgmem.inject import install

        install()
    except Exception:
        try:
            out = os.environ.get("SGMEM_OUT", "")
            if out:
                import json
                import time
                import traceback
                from pathlib import Path

                path = Path(out) / "probe_errors.jsonl"
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("a", encoding="utf-8") as f:
                    f.write(
                        json.dumps(
                            {
                                "mono_ns": time.monotonic_ns(),
                                "wall_ns": time.time_ns(),
                                "pid": os.getpid(),
                                "where": "sitecustomize",
                                "traceback": traceback.format_exc()[-3000:],
                            }
                        )
                        + "\n"
                    )
        except Exception:
            pass
