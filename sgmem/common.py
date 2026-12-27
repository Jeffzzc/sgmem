"""Shared helpers for sgmem. This module must stay importable without a GPU."""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import os
import platform
import random
import re
import subprocess
import sys
import time
from pathlib import Path

from sgmem import __version__ as SG_VERSION
REPO_ROOT = Path(__file__).resolve().parent.parent
INJECT_DIR = REPO_ROOT / "sgmem" / "site"

READY_LOG_MARKER = "The server is fired up and ready to roll!"
MIB = 1024 * 1024
GIB = 1024 * 1024 * 1024


def now_mono_ns() -> int:
    return time.monotonic_ns()


def now_wall_ns() -> int:
    return time.time_ns()


def iso_utc(wall_ns: int | None = None) -> str:
    if wall_ns is None:
        wall_ns = time.time_ns()
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(wall_ns / 1e9))


def sanitize(obj):
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, dict):
        return {str(k): sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [sanitize(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


def atomic_write_json(path: str | os.PathLike, obj, indent: int = 2) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(sanitize(obj), f, indent=indent, sort_keys=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def append_jsonl(path: str | os.PathLike, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(sanitize(obj), ensure_ascii=True) + "\n")
        f.flush()


def read_json(path: str | os.PathLike, default=None):
    try:
        with Path(path).open("r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return default
    except json.JSONDecodeError:
        if default is None:
            raise
        return default


def read_jsonl(path: str | os.PathLike) -> list:
    rows = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def read_csv_dicts(path: str | os.PathLike) -> list:
    with Path(path).open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv_rows(path: str | os.PathLike, header: list[str], rows: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=header, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in header})
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def rel(path: str | os.PathLike, base: str | os.PathLike) -> str:
    try:
        return str(Path(path).resolve().relative_to(Path(base).resolve()))
    except ValueError:
        return str(path)


def sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def run_cmd(cmd: list[str], timeout: float = 120.0, env: dict | None = None):
    try:
        p = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
            check=False,
        )
        return {"returncode": p.returncode, "stdout": p.stdout, "stderr": p.stderr}
    except Exception as exc:
        return {"returncode": -1, "stdout": "", "stderr": f"{type(exc).__name__}: {exc}"}


def git_info(repo_root: Path = REPO_ROOT) -> dict:
    head = run_cmd(["git", "-C", str(repo_root), "rev-parse", "HEAD"], timeout=10)
    branch = run_cmd(
        ["git", "-C", str(repo_root), "rev-parse", "--abbrev-ref", "HEAD"], timeout=10
    )
    status = run_cmd(["git", "-C", str(repo_root), "status", "--short"], timeout=10)
    return {
        "commit": head["stdout"].strip() or None,
        "branch": branch["stdout"].strip() or None,
        "dirty_files": len([x for x in status["stdout"].splitlines() if x.strip()]),
    }


def kvcached_status() -> dict:
    spec = importlib.util.find_spec("kvcached")
    env_hits = sorted(
        k
        for k, v in os.environ.items()
        if "KVCACHED" in k.upper() and str(v).strip()
    )
    return {
        "module_present": spec is not None,
        "module_origin": getattr(spec, "origin", None) if spec is not None else None,
        "injected": bool(env_hits) or spec is not None,
        "env_hits": env_hits,
    }


def inspect_model_path(model_path: str) -> dict:
    path = Path(model_path)
    info = {
        "path": model_path,
        "exists": path.exists(),
        "is_dir": path.is_dir(),
        "config": None,
        "generation_config": None,
        "tokenizer_files": [],
        "weight_files": [],
        "weight_bytes": 0,
        "tensor_parallel": {},
        "error": None,
    }
    if not path.is_dir():
        info["error"] = "model path missing or not a directory"
        return info
    try:
        cfg_path = path / "config.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        info["config"] = cfg
        gen_path = path / "generation_config.json"
        if gen_path.exists():
            info["generation_config"] = json.loads(gen_path.read_text(encoding="utf-8"))
        tok_files = [
            p.name
            for p in path.iterdir()
            if p.name
            in {
                "tokenizer.json",
                "tokenizer_config.json",
                "vocab.json",
                "merges.txt",
                "special_tokens_map.json",
            }
        ]
        info["tokenizer_files"] = sorted(tok_files)
        weights = sorted(path.glob("*.safetensors")) + sorted(path.glob("*.bin"))
        info["weight_files"] = [p.name for p in weights]
        info["weight_bytes"] = sum(p.stat().st_size for p in weights if p.is_file())
        heads = cfg.get("num_attention_heads")
        kv_heads = cfg.get("num_key_value_heads", heads)
        tp_support = {}
        for tp in (1, 2, 4, 8):
            if isinstance(heads, int) and isinstance(kv_heads, int):
                tp_support[str(tp)] = {
                    "heads_divisible": heads % tp == 0,
                    "kv_heads_divisible": kv_heads % tp == 0,
                    "supported": heads % tp == 0 and kv_heads % tp == 0,
                }
        info["tensor_parallel"] = tp_support
    except Exception as exc:
        info["error"] = f"{type(exc).__name__}: {exc}"
    return info


def collect_runtime_info(model_path: str | None = None, check_help: bool = True) -> dict:
    import torch
    import sglang

    sglang_path = Path(sglang.__file__).resolve()
    try:
        sglang_ver = getattr(sglang, "__version__", None)
    except Exception:
        sglang_ver = None
    help_flags = {}
    if check_help:
        res = run_cmd([sys.executable, "-m", "sglang.launch_server", "--help"], timeout=90)
        help_text = (res.get("stdout") or "") + "\n" + (res.get("stderr") or "")
        wanted = [
            "--cuda-graph-backend-prefill",
            "--cuda-graph-backend-decode",
            "--cuda-graph-bs-decode",
            "--cuda-graph-max-bs-decode",
            "--cuda-graph-bs-prefill",
            "--cuda-graph-max-bs-prefill",
            "--disable-prefill-cuda-graph",
            "--disable-decode-cuda-graph",
            "--max-total-tokens",
            "--chunked-prefill-size",
            "--max-running-requests",
            "--attention-backend",
            "--disable-radix-cache",
            "--skip-server-warmup",
        ]
        help_flags = {
            "returncode": res.get("returncode"),
            "flags": {flag: (flag in help_text) for flag in wanted},
        }
    try:
        allocator_backend = torch.cuda.memory.get_allocator_backend()
    except Exception as exc:
        allocator_backend = f"error:{type(exc).__name__}:{exc}"
    snap_api = {
        "memory_snapshot": hasattr(torch.cuda, "memory_snapshot"),
        "record_memory_history": hasattr(torch.cuda.memory, "_record_memory_history"),
        "snapshot": hasattr(torch.cuda.memory, "_snapshot"),
    }
    try:
        import inspect

        sig = inspect.signature(torch.cuda.memory._record_memory_history)
        snap_api["record_memory_history_params"] = list(sig.parameters.keys())
    except Exception:
        snap_api["record_memory_history_params"] = []
    try:
        nccl_available = torch.distributed.is_nccl_available()
    except Exception:
        nccl_available = None
    rt = {
        "sgmem_version": SG_VERSION,
        "python": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "sglang_version": sglang_ver,
        "sglang_import_path": str(sglang_path),
        "sglang_package_dir": str(sglang_path.parent),
        "git": git_info(),
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "torch_import_path": str(Path(torch.__file__).resolve()),
        "torch_allocator_backend": allocator_backend,
        "torch_cuda_initialized": bool(torch.cuda.is_initialized()),
        "pytorch_cuda_alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF", ""),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "cuda_device_order": os.environ.get("CUDA_DEVICE_ORDER", ""),
        "kvcached": kvcached_status(),
        "snapshot_api": snap_api,
        "nccl_available": nccl_available,
        "launch_server_help": help_flags,
        "env_pythonpath": os.environ.get("PYTHONPATH", ""),
    }
    if model_path:
        rt["model"] = inspect_model_path(model_path)
    return rt


def nvml_driver_and_gpus(indices: list | None = None, uuids: list | None = None) -> dict:
    import pynvml

    out = {
        "nvml_version": None,
        "driver_version": None,
        "cuda_driver_version": None,
        "driver_reserved_supported": False,
        "gpus": [],
        "error": None,
    }
    try:
        pynvml.nvmlInit()
        out["nvml_version"] = pynvml.nvmlSystemGetNVMLVersion()
        out["driver_version"] = pynvml.nvmlSystemGetDriverVersion()
        try:
            out["cuda_driver_version"] = pynvml.nvmlSystemGetCudaDriverVersion_v2()
        except Exception:
            out["cuda_driver_version"] = pynvml.nvmlSystemGetCudaDriverVersion()
        if indices is None and uuids is None:
            count = pynvml.nvmlDeviceGetCount()
            indices = list(range(count))
        handles = []
        if uuids:
            for u in uuids:
                handles.append((None, pynvml.nvmlDeviceGetHandleByUUID(u.encode())))
        else:
            for idx in indices:
                handles.append((idx, pynvml.nvmlDeviceGetHandleByIndex(idx)))
        for idx, handle in handles:
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            uuid = str(pynvml.nvmlDeviceGetUUID(handle))
            name = str(pynvml.nvmlDeviceGetName(handle))
            if idx is None:
                idx = pynvml.nvmlDeviceGetIndex(handle)
            try:
                major, minor = pynvml.nvmlDeviceGetCudaComputeCapability(handle)
            except Exception:
                major, minor = None, None
            try:
                pci = pynvml.nvmlDeviceGetPciInfo(handle)
                pci_bus = pci.busId
            except Exception:
                pci_bus = None
            reserved = getattr(mem, "reserved", None)
            if reserved is not None:
                out["driver_reserved_supported"] = True
            out["gpus"].append(
                {
                    "index": int(idx),
                    "uuid": uuid,
                    "name": name,
                    "total_bytes": int(mem.total),
                    "free_bytes": int(mem.free),
                    "used_bytes": int(mem.used),
                    "driver_reserved_bytes": int(reserved) if reserved is not None else None,
                    "driver_reserved_note": (
                        None if reserved is not None else "NVML binding exposes total/free/used only"
                    ),
                    "compute_capability": [major, minor],
                    "pci_bus_id": pci_bus,
                }
            )
    except Exception as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass
    return out


def normalize_uuid(u: str | None) -> str:
    if not u:
        return ""
    u = str(u).strip()
    if u.startswith("GPU-"):
        return u
    if re.fullmatch(r"[0-9a-fA-F-]{36}", u):
        return "GPU-" + u
    return u


def resolve_physical_gpu_token(local_gpu_id: int) -> int | str:
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if cvd:
        parts = [p.strip() for p in cvd.split(",") if p.strip()]
        if local_gpu_id < len(parts):
            token = parts[local_gpu_id]
        else:
            token = str(local_gpu_id)
        if token.startswith("GPU-"):
            return token
        try:
            return int(token)
        except ValueError:
            return token
    return int(local_gpu_id)


def generate_request_input_ids(
    model_path: str, count: int = 2048, seed: int = 42
) -> dict:
    tokenizer_json = Path(model_path) / "tokenizer.json"
    special_ids = set()
    vocab_ids = set()
    vocab_size = None
    if tokenizer_json.exists():
        raw = json.loads(tokenizer_json.read_text(encoding="utf-8"))
        model_vocab = raw.get("model", {}).get("vocab", {})
        if isinstance(model_vocab, dict):
            vocab_ids.update(int(v) for v in model_vocab.values())
        elif isinstance(model_vocab, list):
            vocab_ids.update(range(len(model_vocab)))
        for added in raw.get("added_tokens", []) or []:
            tid = int(added["id"])
            vocab_ids.add(tid)
            if added.get("special"):
                special_ids.add(tid)
        vocab_size = len(vocab_ids)
    else:
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(tokenizer_json))
        vocab = tok.get_vocab()
        vocab_ids.update(int(v) for v in vocab.values())
        for item in tok.get_added_tokens_decoder().values():
            if item.special:
                special_ids.add(int(item.id))
        vocab_size = len(vocab_ids)
    cfg_path = Path(model_path) / "config.json"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        for key in ("bos_token_id", "eos_token_id", "pad_token_id"):
            val = cfg.get(key)
            if isinstance(val, int):
                special_ids.add(val)
    gen_path = Path(model_path) / "generation_config.json"
    if gen_path.exists():
        gen = json.loads(gen_path.read_text(encoding="utf-8"))
        for key in ("bos_token_id", "eos_token_id", "pad_token_id"):
            val = gen.get(key)
            if isinstance(val, int):
                special_ids.add(val)
            elif isinstance(val, list):
                special_ids.update(int(x) for x in val if isinstance(x, int))
    try:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        special_ids.update(int(x) for x in getattr(tok, "all_special_ids", []) or [])
        vocab_size = max(vocab_size or 0, int(getattr(tok, "vocab_size", 0) or 0))
    except Exception:
        pass
    valid_ids = sorted(i for i in vocab_ids if i not in special_ids and i >= 0)
    if len(valid_ids) < count:
        raise RuntimeError(
            f"only {len(valid_ids)} non-special token ids available, need {count}"
        )
    rng = random.Random(seed)
    input_ids = [int(rng.choice(valid_ids)) for _ in range(count)]
    payload_text = json.dumps(input_ids, separators=(",", ":"))
    return {
        "seed": seed,
        "count": count,
        "method": "random.Random(seed).choice over tokenizer non-special vocab ids",
        "vocab_size": vocab_size,
        "valid_vocab_ids": len(valid_ids),
        "special_ids_excluded_count": len(special_ids),
        "special_ids_sample": sorted(special_ids)[:16],
        "min_id": min(input_ids),
        "max_id": max(input_ids),
        "first_ids": input_ids[:16],
        "sha256": sha256_hex(payload_text),
        "input_ids": input_ids,
    }
