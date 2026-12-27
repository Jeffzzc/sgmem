"""Inspect and summarize Nsight Systems SQLite exports (preliminary validation)."""

from __future__ import annotations

import json
import sqlite3
from collections import Counter
from pathlib import Path


def _table_rows(con: sqlite3.Connection, table: str):
    try:
        cur = con.execute(f'SELECT * FROM "{table}"')
        cols = [d[0] for d in cur.description]
        rows = cur.fetchall()
        return cols, rows
    except Exception:
        return [], []


def _enum_map(con: sqlite3.Connection, table: str) -> dict:
    out = {}
    try:
        for r in con.execute(f'SELECT id, name FROM "{table}"'):
            out[int(r[0])] = r[1]
    except Exception:
        pass
    return out


def summarize_sqlite(sqlite_path: str | Path) -> dict:
    path = Path(sqlite_path)
    out = {
        "sqlite": str(path),
        "exists": path.exists(),
        "size_bytes": path.stat().st_size if path.exists() else 0,
        "tables_nonempty": {},
        "memory_events": {},
        "api": {},
        "context": {},
        "module": {},
        "memory_pool": {},
        "processes": [],
        "limitations": [],
    }
    if not path.exists():
        return out
    con = sqlite3.connect(str(path))
    try:
        tables = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")]
        for t in tables:
            try:
                n = con.execute(f'SELECT count(*) FROM "{t}"').fetchone()[0]
            except Exception:
                n = 0
            if n:
                out["tables_nonempty"][t] = n
        # Memory usage events
        if "CUDA_GPU_MEMORY_USAGE_EVENTS" in tables:
            cols, rows = _table_rows(con, "CUDA_GPU_MEMORY_USAGE_EVENTS")
            idx = {c: i for i, c in enumerate(cols)}
            mem_kind = _enum_map(con, "ENUM_CUDA_MEM_KIND")
            dev_op = _enum_map(con, "ENUM_CUDA_DEV_MEM_EVENT_OPER")
            pool_type = _enum_map(con, "ENUM_CUDA_MEMPOOL_TYPE")
            # also inspect any table that looks like an operation enum
            for ent in tables:
                if ent.startswith("ENUM_") and ("MEM" in ent.upper() or "DEV" in ent.upper()):
                    m = _enum_map(con, ent)
                    if m:
                        for k, v in m.items():
                            if "MEM" in ent.upper():
                                mem_kind.setdefault(k, v)
            pids = Counter()
            devs = Counter()
            ctxs = Counter()
            ops = Counter()
            kinds = Counter()
            pool_types = Counter()
            total_alloc = 0
            total_free = 0
            total_bytes = 0
            samples = []
            for r in rows:
                g = lambda name, default=None: r[idx[name]] if name in idx else default
                pid = g("globalPid")
                if pid is not None:
                    pids[pid] += 1
                if g("deviceId") is not None:
                    devs[g("deviceId")] += 1
                if g("contextId") is not None:
                    ctxs[g("contextId")] += 1
                op = g("memoryOperationType")
                ops[op] += 1
                kind = g("memKind")
                kinds[kind] += 1
                pt = g("localMemoryPoolAddress")
                if pt is not None:
                    pool_types[pt] += 1
                b = int(g("bytes") or 0)
                total_bytes += b
                if len(samples) < 12:
                    samples.append(
                        {
                            "globalPid": pid,
                            "deviceId": g("deviceId"),
                            "contextId": g("contextId"),
                            "address": hex(int(g("address") or 0)) if g("address") is not None else None,
                            "bytes": b,
                            "memKind": kind,
                            "memoryOperationType": op,
                            "correlationId": g("correlationId"),
                            "streamId": g("streamId"),
                            "localMemoryPoolAddress": g("localMemoryPoolAddress"),
                            "localMemoryPoolSize": g("localMemoryPoolSize"),
                            "localMemoryPoolUtilizedSize": g("localMemoryPoolUtilizedSize"),
                            "importedMemoryPoolAddress": g("importedMemoryPoolAddress"),
                            "importedMemoryPoolProcessId": g("importedMemoryPoolProcessId"),
                        }
                    )
            out["memory_events"] = {
                "count": len(rows),
                "columns": cols,
                "total_bytes_sum": total_bytes,
                "operation_counts": {str(k): v for k, v in ops.items()},
                "operation_counts_named": {str(dev_op.get(k, k)): v for k, v in ops.items()},
                "mem_kind_counts": {str(k): v for k, v in kinds.items()},
                "mem_kind_counts_named": {str(mem_kind.get(k, k)): v for k, v in kinds.items()},
                "mem_kind_enum": {str(k): v for k, v in mem_kind.items()},
                "dev_event_oper_enum": {str(k): v for k, v in dev_op.items()},
                "distinct_global_pids": [int(x) for x in pids.keys()],
                "events_per_global_pid": {str(k): v for k, v in pids.items()},
                "distinct_devices": [int(x) for x in devs.keys()],
                "distinct_contexts": [int(x) for x in ctxs.keys()],
                "events_with_local_memory_pool": sum(1 for r in rows if idx.get("localMemoryPoolAddress") is not None and r[idx["localMemoryPoolAddress"]]),
                "events_with_imported_memory_pool": sum(1 for r in rows if idx.get("importedMemoryPoolAddress") is not None and r[idx["importedMemoryPoolAddress"]]),
                "samples": samples,
            }
        # API tables
        api = {}
        for t in ("CUPTI_ACTIVITY_KIND_RUNTIME", "CUPTI_ACTIVITY_KIND_DRIVER", "CUPTI_ACTIVITY_KIND_CUDA_DRIVER", "CUDA_API"):
            if t in tables:
                cols, rows = _table_rows(con, t)
                api[t] = {"count": len(rows), "columns": cols}
                if "nameId" in cols:
                    try:
                        idname = {}
                        for r in con.execute("SELECT id, value FROM StringIds"):
                            idname[int(r[0])] = r[1]
                        names = Counter()
                        for r in rows:
                            names[idname.get(int(r[cols.index("nameId")]), str(r[cols.index("nameId")]))] += 1
                        api[t]["top_api_names"] = names.most_common(30)
                    except Exception:
                        pass
        out["api"] = api
        # Context info
        if "TARGET_INFO_CUDA_CONTEXT_INFO" in tables:
            cols, rows = _table_rows(con, "TARGET_INFO_CUDA_CONTEXT_INFO")
            out["context"] = {"count": len(rows), "columns": cols, "rows": [dict(zip(cols, r)) for r in rows[:20]]}
        # Module-like tables
        for t in tables:
            if any(k in t.upper() for k in ("MODULE", "KERNEL", "MEMCPY", "MEMSET", "GRAPH")):
                try:
                    n = con.execute(f'SELECT count(*) FROM "{t}"').fetchone()[0]
                    if n:
                        out.setdefault("module", {})[t] = n
                except Exception:
                    pass
        # Memory pool info from enum / events
        pool = {}
        for t in tables:
            if "MEMPOOL" in t.upper() or "MEMORY_POOL" in t.upper():
                try:
                    n = con.execute(f'SELECT count(*) FROM "{t}"').fetchone()[0]
                    pool[t] = n
                except Exception:
                    pass
        if "CUDA_GPU_MEMORY_USAGE_EVENTS" in tables:
            cols, rows = _table_rows(con, "CUDA_GPU_MEMORY_USAGE_EVENTS")
            idx = {c: i for i, c in enumerate(cols)}
            if "localMemoryPoolAddress" in idx:
                pool["events_with_pool"] = sum(1 for r in rows if r[idx["localMemoryPoolAddress"]])
                pool["distinct_local_pool_addresses"] = len({r[idx["localMemoryPoolAddress"]] for r in rows if r[idx["localMemoryPoolAddress"]]})
                pool["distinct_imported_pool_addresses"] = len({r[idx["importedMemoryPoolAddress"]] for r in rows if "importedMemoryPoolAddress" in idx and r[idx["importedMemoryPoolAddress"]]})
        if "CUDA_GPU_MEMORY_POOL_EVENTS" in tables:
            pcols, prows = _table_rows(con, "CUDA_GPU_MEMORY_POOL_EVENTS")
            pidx = {c: i for i, c in enumerate(pcols)}
            pool_type_enum = _enum_map(con, "ENUM_CUDA_MEMPOOL_TYPE")
            pool_op_enum = _enum_map(con, "ENUM_CUDA_MEMPOOL_OPER")
            op_counts = Counter()
            type_counts = Counter()
            samples = []
            for r in prows:
                gg = lambda name, default=None: r[pidx[name]] if name in pidx else default
                op = gg("operationType")
                pt = gg("poolType")
                op_counts[str(pool_op_enum.get(op, op))] += 1
                type_counts[str(pool_type_enum.get(pt, pt))] += 1
                if len(samples) < 12:
                    samples.append(
                        {
                            "globalPid": gg("globalPid"),
                            "deviceId": gg("deviceId"),
                            "address": hex(int(gg("address") or 0)),
                            "operationType": pool_op_enum.get(op, op),
                            "poolType": pool_type_enum.get(pt, pt),
                            "correlationId": gg("correlationId"),
                            "releaseThreshold": gg("localMemoryPoolReleaseThreshold"),
                            "poolSize": gg("localMemoryPoolSize"),
                            "poolUtilizedSize": gg("localMemoryPoolUtilizedSize"),
                        }
                    )
            pool["pool_event_table"] = "CUDA_GPU_MEMORY_POOL_EVENTS"
            pool["pool_events_total"] = len(prows)
            pool["pool_event_operation_counts"] = {str(k): v for k, v in op_counts.items()}
            pool["pool_event_type_counts"] = {str(k): v for k, v in type_counts.items()}
            pool["pool_event_samples"] = samples
        out["memory_pool"] = pool
        if "PROCESSES" in tables:
            cols, rows = _table_rows(con, "PROCESSES")
            out["processes"] = [dict(zip(cols, r)) for r in rows[:50]]
        # assessment of what is present / missing relative to required attribution fields
        out["limitations"] = [
            "Nsight Systems CUDA memory usage events expose allocation/free address/size/context/stream/correlationId/mempool fields, but no CUPTI source-library field and no native call stack.",
            "Torch allocator segment/block/purpose mapping is not present; associating nsys memory events to PyTorch segments requires external snapshot correlation.",
            "VMM physical allocation handle/mapping ledger (cuMemCreate/cuMemMap/cuMemExport/Import) and cross-process physical identity are not exposed as a ledger in the exported SQLite.",
            "Context/module information is limited to context metadata (TARGET_INFO_CUDA_CONTEXT_INFO) and module/kernel activity counts; driver-internal CUDA context/module memory bytes are not reported by Nsight Systems.",
            "CUDA Graph executable internal driver memory and graph memory attributes are not reported as bytes; graph traces list launches/nodes but not opaque executable-associated memory.",
            "Memory pool info is limited to CUDA_GPU_MEMORY_POOL_EVENTS configuration records and pool address/utilized size embedded in memory events; there is no complete pool lifecycle ledger or physical-vs-active separation (pool configuration size is not physical bytes).",
            "Nsight Systems export for this capture has no CUDA module/library memory table; module loading/cubin sizes and driver-internal module memory are not exposed as bytes.",
        ]
    finally:
        con.close()
    return out
