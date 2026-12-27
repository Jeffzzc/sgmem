"""Physical allocation ledger, VMM mapping lifecycle, and CUDA IPC tracking.

Key invariants:
  * cuMemCreate physical allocations are counted once per handle.
  * cuMemAddressReserve/Free are virtual reservations only (never physical).
  * Multiple cuMemMap mappings of one physical handle are listed but counted once.
  * cuMemRelease marks handle release; physical lifetime lasts until mappings and
    imported handles are gone (we do not assume immediate free).
  * Sub-allocations from cudaMallocAsync pools are active allocations, not extra
    physical memory when the pool reservation is present.
  * Unmatched cross-process imports are flagged with explicit uncertainty.
"""

from __future__ import annotations

import json
import os
from collections import defaultdict


def _int(v, default=0):
    try:
        return int(v)
    except Exception:
        return default


def _hex(v, default=0):
    if v is None:
        return default
    if isinstance(v, int):
        return v
    try:
        return int(str(v), 16) if str(v).startswith("0x") else int(str(v))
    except Exception:
        return default


def _result_ok(ev: dict) -> bool:
    r = ev.get("result")
    return r is None or int(r) == 0


LEDGER_FIELDS = [
    "ledger_type",
    "physical_id",
    "counts_as_physical",
    "kind",
    "origin_pid",
    "pid",
    "handle",
    "address",
    "size",
    "allocated_wall_ns",
    "freed_wall_ns",
    "state",
    "active_mapping_count",
    "mapped_va_ranges",
    "exported_handle",
    "imported_from",
    "linked_physical_id",
    "is_shared",
    "is_imported",
    "uncertainty",
    "potential_duplicate",
    "evidence_grade",
    "api",
    "source_library",
    "allocation_id",
    "allocation_api",
    "semantic_scope",
    "active_at_checkpoint",
    "notes",
]

IPC_FIELDS = [
    "ipc_kind",
    "handle_kind",
    "handle",
    "exported_pid",
    "exported_va",
    "exported_address",
    "exported_physical_id",
    "exported_allocation_id",
    "imported_pid",
    "imported_va",
    "imported_address",
    "exported_wall_ns",
    "imported_wall_ns",
    "closed_wall_ns",
    "state",
    "linked_physical_id",
    "identity_confidence",
    "uncertainty",
    "notes",
]


def build_vmm_and_ipc(
    raw: dict,
    api_events: list[dict],
    allocations: list[dict],
    memory_pools: list[dict],
    run_context: dict | None = None,
) -> dict:
    run_context = run_context or {}
    rank_by_pid = run_context.get("rank_by_pid") or {}

    ledger_rows: list[dict] = []
    ipc_rows: list[dict] = []

    physical_by_handle: dict[tuple, dict] = {}
    physical_rows: list[dict] = []
    mapping_rows: dict[tuple, dict] = {}
    va_rows: dict[tuple, dict] = {}
    exported_handles: list[dict] = []
    imported_handle_links: dict[tuple, dict] = {}
    ipc_exports: list[dict] = []
    ipc_imports_active: list[dict] = []
    seen_ipc_export_keys: set = set()
    seen_ipc_open_keys: set = set()

    def add_ledger(row: dict):
        base = {k: "" for k in LEDGER_FIELDS}
        base.update(row)
        ledger_rows.append(base)
        return base

    # ---------------------------------------------------------------
    # VMM / IPC API events (successful exit preferred)
    # ---------------------------------------------------------------
    def _is_cu_ipc(api_name: str) -> bool:
        return api_name in (
            "cuIpcGetMemHandle",
            "cuIpcOpenMemHandle",
            "cuIpcOpenMemHandle_v2",
            "cuIpcCloseMemHandle",
        )

    for ev in api_events:
        api = ev.get("api") or ""
        params = ev.get("params") or {}
        pid = int(ev.get("pid") or 0)
        ts = ev.get("wall_exit_ns") or ev.get("wall_ns") or 0
        ts_enter = ev.get("wall_enter_ns") or ts
        result = ev.get("result")
        if "cuMem" not in api and "Ipc" not in api and "ipc" not in api and "MemPool" not in api:
            continue
        ok = _result_ok(ev)
        if not ok:
            # Keep failed ops out of the ledger state machine; API trace has them.
            continue

        if api == "cuMemCreate":
            handle = params.get("handle")
            size = int(params.get("size") or 0)
            if not handle:
                continue
            row = add_ledger(
                {
                    "ledger_type": "physical_allocation",
                    "physical_id": f"vmm-{pid}-{handle}-{ts_enter}",
                    # CU_MEM_LOCATION_TYPE_HOST, HOST_NUMA and HOST_NUMA_CURRENT
                    # are CPU backed even when mapped into a GPU address space.
                    "counts_as_physical": _int(params.get("location_type")) not in (2, 3, 4),
                    "kind": "cuMemCreate",
                    "origin_pid": pid,
                    "pid": pid,
                    "handle": handle,
                    "address": "",
                    "size": size,
                    "allocated_wall_ns": ts_enter,
                    "freed_wall_ns": None,
                    "state": "active",
                    "active_mapping_count": 0,
                    "mapped_va_ranges": "[]",
                    "exported_handle": "",
                    "imported_from": "",
                    "linked_physical_id": "",
                    "is_shared": False,
                    "is_imported": False,
                    "uncertainty": "low",
                    "potential_duplicate": False,
                    "evidence_grade": "A",
                    "api": api,
                    "source_library": "libcuda.so",
                    "allocation_id": "",
                    "allocation_api": api,
                    "semantic_scope": ev.get("scope") or "",
                    "active_at_checkpoint": "",
                    "notes": json.dumps(
                        {
                            "prop_type": params.get("prop_type"),
                            "requested_handle_types": params.get("requested_handle_types"),
                            "location_type": params.get("location_type"),
                            "location_id": params.get("location_id"),
                            "handle_release_wall_ns": None,
                        }
                    ),
                }
            )
            row["_mappings"] = []
            row["_handle_released_wall_ns"] = None
            physical_by_handle[(pid, handle)] = row
            physical_rows.append(row)

        elif api in ("cuMemAddressReserve",):
            ptr = params.get("ptr")
            if not ptr:
                continue
            row = add_ledger(
                {
                    "ledger_type": "va_reservation",
                    "physical_id": "",
                    "counts_as_physical": False,
                    "kind": api,
                    "origin_pid": pid,
                    "pid": pid,
                    "handle": "",
                    "address": ptr,
                    "size": int(params.get("size") or 0),
                    "allocated_wall_ns": ts_enter,
                    "freed_wall_ns": None,
                    "state": "reserved",
                    "active_mapping_count": 0,
                    "mapped_va_ranges": "[]",
                    "is_shared": False,
                    "is_imported": False,
                    "uncertainty": "low",
                    "potential_duplicate": False,
                    "evidence_grade": "A",
                    "api": api,
                    "source_library": "libcuda.so",
                    "notes": "virtual address reservation only; not physical memory",
                }
            )
            va_rows[(pid, ptr)] = row

        elif api == "cuMemAddressFree":
            ptr = params.get("ptr")
            row = va_rows.get((pid, ptr))
            if row:
                row["freed_wall_ns"] = ts
                row["state"] = "freed"
                row["size"] = int(params.get("size") or row.get("size") or 0)

        elif api == "cuMemMap":
            ptr = params.get("ptr")
            handle = params.get("handle")
            size = int(params.get("size") or 0)
            if not ptr or not handle:
                continue
            phys = physical_by_handle.get((pid, handle))
            linked_id = ""
            counts_phys = False
            is_imported = False
            linked_row = None
            if phys is not None:
                linked_id = phys.get("physical_id", "")
                linked_row = phys
            elif (pid, handle) in imported_handle_links:
                link = imported_handle_links[(pid, handle)]
                linked_id = link.get("linked_physical_id") or ""
                counts_phys = False
                is_imported = True
                linked_row = link.get("_physical_row")
            else:
                # Mapping an unknown/imported handle: record uncertainty.
                linked_id = f"unknown-handle-{pid}-{handle}"
            row = add_ledger(
                {
                    "ledger_type": "mapping",
                    "physical_id": linked_id,
                    "counts_as_physical": counts_phys,
                    "kind": api,
                    "origin_pid": pid,
                    "pid": pid,
                    "handle": handle,
                    "address": ptr,
                    "size": size,
                    "allocated_wall_ns": ts_enter,
                    "freed_wall_ns": None,
                    "state": "mapped",
                    "active_mapping_count": 0,
                    "mapped_va_ranges": json.dumps([{"va": ptr, "size": size, "offset": int(params.get("offset") or 0)}]),
                    "is_shared": bool(linked_row and linked_row.get("is_shared")),
                    "is_imported": is_imported,
                    "uncertainty": "low" if linked_row else "high",
                    "potential_duplicate": not bool(linked_row),
                    "evidence_grade": "A" if linked_row else "U",
                    "api": api,
                    "source_library": "libcuda.so",
                    "linked_physical_id": linked_id,
                    "notes": json.dumps({"offset": int(params.get("offset") or 0), "handle_known": bool(linked_row)}),
                }
            )
            mapping_rows[(pid, ptr, size)] = row
            if linked_row is not None:
                mapped = linked_row.setdefault("_mappings", [])
                mapped.append(row)
                linked_row["active_mapping_count"] = sum(
                    1 for m in mapped if m.get("state") in ("mapped", "mapped_accessible")
                )
                linked_row["mapped_va_ranges"] = json.dumps(
                    [{"pid": m["pid"], "va": m["address"], "size": m["size"], "state": m["state"]} for m in mapped]
                )
                linked_row["size"] = max(int(linked_row.get("size") or 0), size)
            if is_imported and linked_row is not None:
                linked_row["is_shared"] = True

        elif api == "cuMemUnmap":
            ptr = params.get("ptr")
            size = int(params.get("size") or 0)
            row = mapping_rows.get((pid, ptr, size))
            if row is None:
                # match by ptr alone
                for key, cand in mapping_rows.items():
                    if key[0] == pid and key[1] == ptr and cand.get("state") == "mapped":
                        row = cand
                        break
            if row:
                row["freed_wall_ns"] = ts
                row["state"] = "unmapped"
                phys = physical_by_handle.get((pid, row.get("handle"))) or row.get("_physical_row")
                if phys is None:
                    # find physical by linked id
                    for p in physical_rows:
                        if p.get("physical_id") == row.get("linked_physical_id"):
                            phys = p
                            break
                if phys is not None:
                    mapped = phys.setdefault("_mappings", [])
                    phys["active_mapping_count"] = sum(
                        1 for m in mapped if m.get("state") in ("mapped", "mapped_accessible")
                    )
                    phys["mapped_va_ranges"] = json.dumps(
                        [{"pid": m["pid"], "va": m["address"], "size": m["size"], "state": m["state"]} for m in mapped]
                    )
                    if phys.get("_handle_released_wall_ns") is not None and phys["active_mapping_count"] == 0:
                        phys["freed_wall_ns"] = max(
                            int(phys["_handle_released_wall_ns"]), int(ts)
                        )
                        phys["state"] = "released_after_unmap"

        elif api == "cuMemSetAccess":
            ptr = params.get("ptr")
            size = int(params.get("size") or 0)
            row = mapping_rows.get((pid, ptr, size))
            if row:
                row["notes"] = json.dumps(
                    {
                        "access_flags": params.get("access_flags"),
                        "location_type": params.get("location_type"),
                        "location_id": params.get("location_id"),
                        "set_access_wall_ns": ts,
                    }
                )
                row["state"] = "mapped_accessible"

        elif api == "cuMemExportToShareableHandle":
            handle = params.get("handle")
            phys = physical_by_handle.get((pid, handle))
            handle_type = params.get("handle_type")
            fd = params.get("shareable_fd")
            hhex = params.get("shareable_handle_hex")
            u64 = params.get("shareable_handle_u64")
            export = {
                "pid": pid,
                "handle": handle,
                "handle_type": handle_type,
                "fd": fd,
                "u64": u64,
                "hex": hhex,
                "wall_ns": ts,
                "physical_row": phys,
            }
            exported_handles.append(export)
            identity = f"type={handle_type};fd={fd};hex={hhex};u64={u64}"
            if phys:
                phys["exported_handle"] = identity
                phys["is_shared"] = True
            ipc_rows.append(
                {
                    **{k: "" for k in IPC_FIELDS},
                    "ipc_kind": "vmm_shareable_export",
                    "handle_kind": f"cuMemCreate.handle_type={handle_type}",
                    "handle": identity,
                    "exported_pid": pid,
                    "exported_physical_id": phys.get("physical_id") if phys else "",
                    "exported_wall_ns": ts_enter,
                    "state": "exported",
                    "linked_physical_id": phys.get("physical_id") if phys else "",
                    "identity_confidence": "A_direct_handle" if phys else "U_unknown_handle",
                    "uncertainty": "low" if phys else "high",
                    "notes": json.dumps({"api": api, "params": params}),
                }
            )

        elif api == "cuMemImportFromShareableHandle":
            new_handle = params.get("handle")
            handle_type = params.get("handle_type")
            fd = params.get("os_handle_fd")
            fabric = params.get("fabric_handle_hex") or ""
            # POSIX fd numbers are process-local; only accept a same-pid export
            # match.  For cross-process imports, or fabric handles, require exact
            # shareable handle bytes/value; otherwise the physical identity is
            # explicitly unconfirmed and the row is NOT counted as new physical
            # memory (avoids double counting a peer mapping).
            match = None
            for exp in reversed(exported_handles):
                if exp.get("handle_type") != handle_type:
                    continue
                if fd is not None and exp.get("fd") == fd:
                    if exp.get("pid") == pid:
                        match = exp
                        break
                    # same numeric fd on another pid is not an identity proof
                    continue
                if handle_type == 8 and len(fabric) == 128 and fabric == exp.get("hex"):
                    match = exp
                    break
            linked_phys = match.get("physical_row") if match else None
            linked_id = linked_phys.get("physical_id") if linked_phys else ""
            row = add_ledger(
                {
                    "ledger_type": "imported_handle" if linked_phys else "imported_handle_identity_unconfirmed",
                    "physical_id": "" if linked_phys else f"import-unconfirmed-{pid}-{new_handle}",
                    "counts_as_physical": False,
                    "kind": api,
                    "origin_pid": match.get("pid") if match else None,
                    "pid": pid,
                    "handle": new_handle,
                    "address": "",
                    "size": linked_phys.get("size") if linked_phys else 0,
                    "allocated_wall_ns": ts_enter,
                    "freed_wall_ns": None,
                    "state": "imported_handle_active",
                    "active_mapping_count": 0,
                    "mapped_va_ranges": "[]",
                    "exported_handle": "",
                    "imported_from": f"pid={match.get('pid')}" if match else "unknown_external_process",
                    "linked_physical_id": linked_id,
                    "is_shared": True,
                    "is_imported": True,
                    "uncertainty": "low" if linked_phys else "high_cross_process_identity_unconfirmed",
                    "potential_duplicate": not bool(linked_phys),
                    "evidence_grade": "A" if linked_phys else "U",
                    "api": api,
                    "source_library": "libcuda.so",
                    "notes": json.dumps({
                        "handle_type": handle_type,
                        "fd": fd,
                        "matched_export": bool(match),
                        "physical_count_note": "unconfirmed cross-process imported handle excluded from counts_as_physical to avoid double counting; physical allocation is counted on exporter when observed",
                    }),
                }
            )
            if linked_phys:
                imported_handle_links[(pid, new_handle)] = {
                    "linked_physical_id": linked_id,
                    "_physical_row": linked_phys,
                    "row": row,
                }
            else:
                imported_handle_links[(pid, new_handle)] = {
                    "linked_physical_id": row["physical_id"],
                    "_physical_row": row,
                    "row": row,
                }
                physical_rows.append(row)
            ipc_rows.append(
                {
                    **{k: "" for k in IPC_FIELDS},
                    "ipc_kind": "vmm_shareable_import",
                    "handle_kind": f"cuMemCreate.handle_type={handle_type}",
                    "handle": json.dumps({"fd": fd, "raw": params.get("os_handle_raw")}),
                    "exported_pid": match.get("pid") if match else "",
                    "exported_physical_id": linked_id,
                    "imported_pid": pid,
                    "imported_wall_ns": ts_enter,
                    "state": "imported",
                    "linked_physical_id": linked_id,
                    "identity_confidence": "A_matched_export_handle" if match else "U_unmatched_external_handle",
                    "uncertainty": "low" if match else "high_cross_process_identity_unconfirmed",
                    "notes": json.dumps({"api": api, "import_handle": new_handle, "params": params}),
                }
            )

        elif api == "cuMemRelease":
            handle = params.get("handle")
            link = imported_handle_links.get((pid, handle))
            if link and link.get("row") is not None and link["row"].get("ledger_type") == "imported_handle":
                link["row"]["freed_wall_ns"] = ts
                link["row"]["state"] = "import_handle_released"
            phys = physical_by_handle.get((pid, handle))
            if phys is not None:
                phys["_handle_released_wall_ns"] = ts
                notes = {}
                try:
                    notes = json.loads(phys.get("notes") or "{}")
                except Exception:
                    notes = {}
                notes["handle_release_wall_ns"] = ts
                phys["notes"] = json.dumps(notes)
                if phys.get("active_mapping_count", 0) == 0:
                    phys["freed_wall_ns"] = ts
                    phys["state"] = "released"
                else:
                    phys["state"] = "handle_released_mappings_active"
            elif link and link.get("row") is not None:
                link["row"]["freed_wall_ns"] = ts
                link["row"]["state"] = "import_handle_released"

        elif api in ("cuIpcGetMemHandle", "cudaIpcGetMemHandle"):
            ipc_hex = params.get("ipc_handle_hex") or ""
            dptr = _hex(params.get("dptr") if _is_cu_ipc(api) else params.get("devPtr"))
            dedupe_key = (pid, "export", ipc_hex, dptr)
            if dedupe_key in seen_ipc_export_keys:
                continue
            seen_ipc_export_keys.add(dedupe_key)
            # find allocation by exact base or containing range
            matched = None
            for a in allocations:
                if a["pid"] != pid:
                    continue
                base = a.get("allocation_address_u64") or 0
                if dptr == base:
                    matched = a
                    break
                if base and base <= dptr < base + int(a.get("allocation_size") or 0):
                    matched = a
                    break
            # find physical ledger row for this allocation later (link by address)
            row = {
                **{k: "" for k in IPC_FIELDS},
                "ipc_kind": "cuda_ipc_export",
                "handle_kind": "cudaIpcMemHandle",
                "handle": ipc_hex,
                "exported_pid": pid,
                "exported_va": params.get("dptr") if _is_cu_ipc(api) else params.get("devPtr"),
                "exported_address": hex(dptr) if dptr else "",
                "exported_allocation_id": matched.get("allocation_id") if matched else "",
                "exported_wall_ns": ts_enter,
                "state": "exported",
                "identity_confidence": "B_direct_ipc_handle",
                "uncertainty": "low",
                "notes": json.dumps({"api": api, "matched_allocation": bool(matched)}),
            }
            ipc_rows.append(row)
            ipc_exports.append({"pid": pid, "handle": ipc_hex, "row": row, "allocation": matched, "wall_ns": ts_enter})

        elif api in ("cuIpcOpenMemHandle", "cuIpcOpenMemHandle_v2", "cudaIpcOpenMemHandle"):
            ipc_hex = params.get("ipc_handle_hex") or ""
            dptr = _hex(params.get("pdptr") if _is_cu_ipc(api) else params.get("devPtr"))
            dedupe_key = (pid, "open", ipc_hex, dptr)
            if dedupe_key in seen_ipc_open_keys:
                continue
            seen_ipc_open_keys.add(dedupe_key)
            export = None
            for exp in reversed(ipc_exports):
                if exp.get("handle") == ipc_hex and ipc_hex:
                    export = exp
                    break
            linked_id = ""
            exported_pid = ""
            exported_alloc = None
            if export:
                exported_pid = export["pid"]
                exported_alloc = export.get("allocation")
                linked_id = export["row"].get("exported_physical_id", "")
                if not linked_id and exported_alloc:
                    linked_id = f"alloc-{exported_alloc.get('allocation_id')}"
                export["row"]["imported_pid"] = pid
                export["row"]["imported_va"] = params.get("pdptr") if _is_cu_ipc(api) else params.get("devPtr")
                export["row"]["state"] = "imported_open"
            row = {
                **{k: "" for k in IPC_FIELDS},
                "ipc_kind": "cuda_ipc_import",
                "handle_kind": "cudaIpcMemHandle",
                "handle": ipc_hex,
                "exported_pid": exported_pid,
                "exported_physical_id": linked_id,
                "exported_allocation_id": exported_alloc.get("allocation_id") if exported_alloc else "",
                "imported_pid": pid,
                "imported_va": params.get("pdptr") if _is_cu_ipc(api) else params.get("devPtr"),
                "imported_address": hex(dptr) if dptr else "",
                "imported_wall_ns": ts_enter,
                "state": "imported_open",
                "linked_physical_id": linked_id,
                "identity_confidence": "A_matched_ipc_handle" if export else "U_unmatched_external_ipc_handle",
                "uncertainty": "low" if export else "high_cross_process_identity_unconfirmed",
                "notes": json.dumps({"api": api, "matched_export": bool(export)}),
            }
            ipc_rows.append(row)
            ipc_imports_active.append(row)

        elif api in ("cuIpcCloseMemHandle", "cudaIpcCloseMemHandle"):
            dptr = _hex(params.get("dptr") if _is_cu_ipc(api) else params.get("devPtr"))
            for row in reversed(ipc_imports_active):
                if row.get("imported_pid") == pid and row.get("state") == "imported_open":
                    iva = _hex(row.get("imported_va"))
                    if not dptr or dptr == iva:
                        row["closed_wall_ns"] = ts
                        row["state"] = "closed"
                        if row.get("exported_pid") is not None and row.get("exported_pid") != "":
                            for exp in reversed(ipc_exports):
                                if exp["row"] is row or (
                                    exp.get("pid") == row.get("exported_pid")
                                    and exp.get("handle") == row.get("handle")
                                ):
                                    exp["row"]["closed_wall_ns"] = ts
                                    exp["row"]["state"] = "closed"
                                    break
                        break

    # finalize VMM physical rows lifetime fields, clean internal keys later
    for p in physical_rows:
        if p.get("ledger_type") in ("physical_allocation", "imported_handle_identity_unconfirmed"):
            if p.get("freed_wall_ns") is None:
                p["state"] = p.get("state") or "active"
        # ensure active mapping count computed
        if "_mappings" in p:
            p["active_mapping_count"] = sum(1 for m in p["_mappings"] if m.get("state") in ("mapped", "mapped_accessible"))
            p["mapped_va_ranges"] = json.dumps(
                [{"pid": m["pid"], "va": m["address"], "size": m["size"], "state": m["state"],
                  "start": m["allocated_wall_ns"], "end": m["freed_wall_ns"]} for m in p["_mappings"]]
            )

    # ---------------------------------------------------------------
    # Memory pools (MEMORY_POOL activity records) -> reserved pool rows
    # ---------------------------------------------------------------
    api_by_corr = {}
    for aev in api_events:
        api_by_corr[(int(aev.get("pid") or 0), aev.get("correlation_id"))] = aev
    pool_groups: dict[tuple, dict] = {}
    for ev in sorted(memory_pools, key=lambda r: int(r.get("timestamp_ns") or 0)):
        pid = int(ev.get("pid") or 0)
        # Enrich MEMORY_POOL record with matching API callback stack/scope.
        aev = api_by_corr.get((pid, ev.get("correlation_id"))) or {}
        if aev:
            ev = dict(ev)
            ev["api"] = aev.get("api")
            ev["caller_scope"] = aev.get("scope") or ""
            ev["caller_stack"] = aev.get("stack") or []
            ev["caller_modules"] = [
                str(x).split("+0x")[0] for x in (aev.get("stack") or [])
            ]
            ev["caller_stack_modules"] = [os.path.basename(x) for x in ev["caller_modules"]]
        key = (pid, ev.get("address") or "", ev.get("pool_type") or "")
        g = pool_groups.setdefault(
            key,
            {
                "pid": pid,
                "address": ev.get("address") or "",
                "pool_type": ev.get("pool_type"),
                "events": [],
                "max_size": 0,
                "created_ns": None,
                "destroyed_ns": None,
                "trim_zero_ns": None,
                "row": None,
            },
        )
        op = ev.get("operation")
        ts = int(ev.get("timestamp_ns") or 0)
        g["events"].append(ev)
        size = int(ev.get("size") or 0)
        g["max_size"] = max(g["max_size"], size)
        if op == "created":
            g["created_ns"] = ts if g["created_ns"] is None else min(g["created_ns"], ts)
        elif op == "destroyed":
            g["destroyed_ns"] = ts
        elif op == "trimmed" and size == 0:
            g["trim_zero_ns"] = ts
    pool_rows_by_key: dict[tuple, dict] = {}
    for key, g in pool_groups.items():
        pid = g["pid"]
        row = add_ledger(
            {
                "ledger_type": "memory_pool_configuration",
                "physical_id": "",
                "counts_as_physical": False,
                "kind": "cudaMemPool",
                "origin_pid": pid,
                "pid": pid,
                "handle": "",
                "address": g["address"],
                "size": g["max_size"],
                "allocated_wall_ns": g["created_ns"] or 0,
                "freed_wall_ns": g["destroyed_ns"] or g["trim_zero_ns"],
                "state": "destroyed" if g["destroyed_ns"] else ("trimmed_zero" if g["trim_zero_ns"] else "active"),
                "active_mapping_count": 0,
                "mapped_va_ranges": "[]",
                "is_shared": g["pool_type"] == "imported",
                "is_imported": g["pool_type"] == "imported",
                "uncertainty": "medium",
                "potential_duplicate": False,
                "evidence_grade": "A" if g["pool_type"] == "local" else "B",
                "api": "MEMORY_POOL",
                "source_library": "libcudart/libcuda",
                "notes": json.dumps({
                    "pool_type": g["pool_type"],
                    "events": g["events"],
                    "physical_count_note": "MEMORY_POOL activity records pool configuration/utilization; NVML validation shows cudaMemPoolCreate alone does not reserve GPU memory, so this row is not counted as physical. Active cudaMallocAsync MEMORY2 allocations are counted separately.",
                }),
            }
        )
        pool_rows_by_key[key] = row
        g["row"] = row
        physical_rows.append(row)

    def find_pool_row(pid: int, pool_addr: str, pool_type: str):
        for key, row in pool_rows_by_key.items():
            if key[0] != pid:
                continue
            if pool_addr and key[1] == pool_addr:
                return row
            if pool_type and key[2] == pool_type:
                return row
        for key, row in pool_rows_by_key.items():
            if key[0] == pid:
                return row
        return None

    # ---------------------------------------------------------------
    # Ordinary MEMORY2 allocations -> physical rows or non-physical links
    # ---------------------------------------------------------------
    # Build active VMM mapping lookup by pid/address from mapping rows
    vmm_mapping_by_pid = defaultdict(list)
    for (pid, ptr, size), row in mapping_rows.items():
        vmm_mapping_by_pid[pid].append(row)

    allocation_links: dict[str, dict] = {}
    for a in allocations:
        aid = a["allocation_id"]
        pid = a["pid"]
        base = int(a.get("allocation_address_u64") or 0)
        size = int(a.get("allocation_size") or 0)
        t0 = a.get("allocation_epoch_ns") or a.get("allocation_timestamp_ns")
        t1 = a.get("free_epoch_ns") or a.get("free_timestamp_ns")
        if not a.get("is_gpu_memory", True):
            # Pinned/pageable host memory is tracked in native_allocations.jsonl
            # but is NOT device physical memory; exclude from GPU ledger.
            allocation_links[aid] = {"counts_as_physical": False, "physical_id": "", "ledger_type": "host_memory_excluded"}
            a["counts_as_physical"] = False
            a["physical_id"] = ""
            continue
        # 1) VMM mapping?
        vmm_match = None
        for m in vmm_mapping_by_pid.get(pid, []):
            mva = _hex(m.get("address"))
            msz = int(m.get("size") or 0)
            if msz and mva <= base < mva + msz:
                # must be current at allocation time
                mstart = int(m.get("allocated_wall_ns") or 0)
                mend = m.get("freed_wall_ns")
                if (not t0 or mstart <= int(t0)) and (not mend or not t0 or int(t0) <= int(mend)):
                    vmm_match = m
                    break
        if vmm_match is not None:
            row = add_ledger(
                {
                    "ledger_type": "vmm_mapping_active",
                    "physical_id": vmm_match.get("linked_physical_id") or vmm_match.get("physical_id") or "",
                    "counts_as_physical": False,
                    "kind": "MEMORY2_vmm_mapping",
                    "origin_pid": pid,
                    "pid": pid,
                    "handle": vmm_match.get("handle") or "",
                    "address": a.get("allocation_address"),
                    "size": size,
                    "allocated_wall_ns": t0,
                    "freed_wall_ns": t1,
                    "state": "mapped_active" if t1 is None else "mapped_released",
                    "active_mapping_count": 1,
                    "mapped_va_ranges": json.dumps([{"pid": pid, "va": a.get("allocation_address"), "size": size}]),
                    "linked_physical_id": vmm_match.get("linked_physical_id") or vmm_match.get("physical_id") or "",
                    "is_shared": bool(vmm_match.get("is_shared")),
                    "is_imported": bool(vmm_match.get("is_imported")),
                    "uncertainty": "low",
                    "potential_duplicate": False,
                    "evidence_grade": "A",
                    "api": "MEMORY2",
                    "source_library": a.get("source_library") or "",
                    "allocation_id": aid,
                    "allocation_api": a.get("allocation_api"),
                    "semantic_scope": a.get("semantic_scope"),
                    "notes": "VMM mapped VA active allocation; physical memory counted once on physical_allocation row",
                }
            )
            allocation_links[aid] = {"counts_as_physical": False, "physical_id": row["physical_id"], "ledger_type": row["ledger_type"]}
            a["physical_id"] = row["physical_id"]
            a["counts_as_physical"] = False
            continue

        # 2) IPC import mapping?  Match only if the imported mapping was
        # active around the allocation timestamp; never reuse a stale import
        # whose VA was later recycled by cudaMalloc after close.
        ipc_match = None
        t0i = _int(t0)
        for irow in ipc_imports_active:
            if irow.get("imported_pid") != pid:
                continue
            iva = _hex(irow.get("imported_va"))
            if not iva or base != iva:
                continue
            imp_t = _int(irow.get("imported_wall_ns"))
            close_t = _int(irow.get("closed_wall_ns")) if irow.get("closed_wall_ns") not in (None, "") else None
            if t0i and imp_t:
                if abs(t0i - imp_t) > 200_000_000:  # allocation from IPC open is near open timestamp
                    continue
            if close_t is not None and t0i and t0i >= close_t:
                continue
            ipc_match = irow
            break
        if ipc_match is not None:
            linked_id = ipc_match.get("linked_physical_id") or ""
            row = add_ledger(
                {
                    "ledger_type": "ipc_mapped_active",
                    "physical_id": linked_id,
                    "counts_as_physical": False,
                    "kind": "MEMORY2_ipc_mapping",
                    "origin_pid": ipc_match.get("exported_pid"),
                    "pid": pid,
                    "handle": ipc_match.get("handle") or "",
                    "address": a.get("allocation_address"),
                    "size": size,
                    "allocated_wall_ns": t0,
                    "freed_wall_ns": t1,
                    "state": "ipc_mapped_active" if t1 is None else "ipc_mapped_closed",
                    "active_mapping_count": 1,
                    "mapped_va_ranges": json.dumps([{"pid": pid, "va": a.get("allocation_address"), "size": size}]),
                    "linked_physical_id": linked_id,
                    "is_shared": True,
                    "is_imported": True,
                    "uncertainty": "low" if ipc_match.get("identity_confidence", "").startswith("A") else "high_cross_process_identity_unconfirmed",
                    "potential_duplicate": not ipc_match.get("identity_confidence", "").startswith("A"),
                    "evidence_grade": "A" if ipc_match.get("identity_confidence", "").startswith("A") else "U",
                    "api": "MEMORY2",
                    "source_library": a.get("source_library") or "",
                    "allocation_id": aid,
                    "allocation_api": a.get("allocation_api"),
                    "semantic_scope": a.get("semantic_scope"),
                    "notes": "CUDA IPC imported mapping; physical memory counted on exporter row",
                }
            )
            allocation_links[aid] = {"counts_as_physical": False, "physical_id": linked_id, "ledger_type": row["ledger_type"]}
            a["physical_id"] = linked_id
            a["counts_as_physical"] = False
            continue

        # 3) Async memory-pool allocation: MEMORY2 allocation is the active
        # physical allocation. Pool configuration rows are not counted as
        # physical (validated with NVML: cudaMemPoolCreate alone adds 0 bytes).
        if a.get("is_async"):
            async_row = add_ledger(
                {
                    "ledger_type": "physical_allocation",
                    "physical_id": f"alloc-{aid}",
                    "counts_as_physical": True,
                    "kind": a.get("allocation_api") or "cudaMallocAsync",
                    "origin_pid": pid,
                    "pid": pid,
                    "handle": "",
                    "address": a.get("allocation_address"),
                    "size": size,
                    "allocated_wall_ns": t0,
                    "freed_wall_ns": t1,
                    "state": "active" if t1 is None else "released",
                    "active_mapping_count": 0,
                    "mapped_va_ranges": "[]",
                    "is_shared": False,
                    "is_imported": False,
                    "uncertainty": "medium",
                    "potential_duplicate": False,
                    "evidence_grade": "B" if (a.get("source_library") or a.get("stack_modules")) else "U",
                    "api": "MEMORY2",
                    "source_library": a.get("source_library") or "",
                    "allocation_id": aid,
                    "allocation_api": a.get("allocation_api"),
                    "semantic_scope": a.get("semantic_scope"),
                    "notes": json.dumps({
                        "is_async": True,
                        "pool_type": a.get("pool_type"),
                        "pool_address": a.get("pool_address"),
                        "pool_size_or_pid": a.get("pool_size_or_pid"),
                        "pool_utilized_size": a.get("pool_utilized_size"),
                        "note": "active MEMORY2 allocation counted as physical; pool configuration event not counted as physical",
                    }),
                }
            )
            allocation_links[aid] = {"counts_as_physical": True, "physical_id": async_row["physical_id"], "ledger_type": async_row["ledger_type"]}
            a["physical_id"] = async_row["physical_id"]
            a["counts_as_physical"] = True
            physical_rows.append(async_row)
            continue

        # 4) ordinary allocation: physical row
        src = a.get("source_library") or ""
        stack_mods = a.get("stack_modules") or []
        if src or stack_mods:
            grade = "B"
            uncertainty = "low"
        else:
            grade = "U"
            uncertainty = "high"
        is_dev_static = bool(a.get("is_device_static"))
        row = add_ledger(
            {
                "ledger_type": "device_static_allocation" if is_dev_static else "physical_allocation",
                "physical_id": f"alloc-{aid}",
                "counts_as_physical": True,
                "kind": "DEVICE_STATIC" if is_dev_static else (a.get("allocation_api") or "cudaMalloc"),
                "origin_pid": pid,
                "pid": pid,
                "handle": "",
                "address": a.get("allocation_address"),
                "size": size,
                "allocated_wall_ns": t0,
                "freed_wall_ns": t1,
                "state": "active" if t1 is None else "released",
                "active_mapping_count": 0,
                "mapped_va_ranges": "[]",
                "is_shared": False,
                "is_imported": False,
                "uncertainty": uncertainty,
                "potential_duplicate": False,
                "evidence_grade": grade,
                "api": "MEMORY2",
                "source_library": src,
                "allocation_id": aid,
                "allocation_api": "DEVICE_STATIC" if is_dev_static else a.get("allocation_api"),
                "semantic_scope": a.get("semantic_scope"),
                "notes": json.dumps(
                    {
                        "is_async": a.get("is_async"),
                        "paired": a.get("paired"),
                        "pool_type": a.get("pool_type"),
                        "memory_kind": a.get("memory_kind_name"),
                        "memory_name": a.get("memory_name"),
                        "stack_modules": stack_mods[:4],
                    }
                ),
            }
        )
        allocation_links[aid] = {"counts_as_physical": True, "physical_id": row["physical_id"], "ledger_type": row["ledger_type"]}
        a["physical_id"] = row["physical_id"]
        a["counts_as_physical"] = True
        physical_rows.append(row)

    # Link cudaIpc exports to physical ledger row via allocation_id
    alloc_by_id = {a["allocation_id"]: a for a in allocations}
    for exp in ipc_exports:
        row = exp["row"]
        alloc = exp.get("allocation")
        if alloc:
            row["exported_allocation_id"] = alloc["allocation_id"]
            row["exported_physical_id"] = alloc.get("physical_id") or f"alloc-{alloc['allocation_id']}"
            row["linked_physical_id"] = row["exported_physical_id"]
    for row in ipc_rows:
        if row.get("ipc_kind") == "cuda_ipc_import":
            exp_alloc_id = row.get("exported_allocation_id")
            if exp_alloc_id and exp_alloc_id in alloc_by_id:
                row["linked_physical_id"] = alloc_by_id[exp_alloc_id].get("physical_id") or f"alloc-{exp_alloc_id}"
                row["exported_physical_id"] = row["linked_physical_id"]

    # Cleanup/public conversion: remove internal keys
    public_ledger = []
    for r in ledger_rows:
        out = {k: r.get(k) for k in LEDGER_FIELDS}
        # normalize booleans/strings
        for k in ("counts_as_physical", "is_shared", "is_imported", "potential_duplicate"):
            out[k] = str(bool(r.get(k))).lower()
        public_ledger.append(out)
    public_ipc = [{k: r.get(k, "") for k in IPC_FIELDS} for r in ipc_rows]
    return {
        "ledger_rows": public_ledger,
        "ipc_rows": public_ipc,
        "allocation_links": allocation_links,
        "summary": {
            "physical_allocation_rows": sum(1 for r in public_ledger if r["ledger_type"] == "physical_allocation"),
            "va_reservation_rows": sum(1 for r in public_ledger if r["ledger_type"] == "va_reservation"),
            "mapping_rows": sum(1 for r in public_ledger if r["ledger_type"] == "mapping"),
            "imported_rows": sum(1 for r in public_ledger if r.get("is_imported") == "true"),
            "memory_pool_rows": sum(1 for r in public_ledger if r["ledger_type"] in ("memory_pool_configuration", "memory_pool_reserved")),
            "ipc_rows": len(public_ipc),
        },
    }
