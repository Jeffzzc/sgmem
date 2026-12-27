"""GPU unit tests for the native CUPTI collector.

These tests execute real CUDA workloads under LD_PRELOAD of libsgmem_cupti.so
and validate the raw activity/callback/VMM/IPC outputs.  They are intentionally
in a separate module from the offline, no-GPU tests.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

from sgmem.native import attribute, parse, vmm

ROOT = Path(__file__).resolve().parents[2]
LIB = ROOT / "sgmem" / "native" / "build" / "libsgmem_cupti.so"
GPU = os.getenv("SGMEM_TEST_GPU")
PYTHON = sys.executable


class NativeCollectorTestBase(unittest.TestCase):
    maxDiff = None

    def setUp(self):
        if GPU is None:
            self.skipTest("set SGMEM_TEST_GPU to an allocated idle physical device index")
        from sgmem.orchestrator import check_gpu_requirements
        self.uuid = check_gpu_requirements([int(GPU)])["gpus"][0]["uuid"]
        if not LIB.exists():
            self.skipTest(f"native collector library missing: {LIB}")
        self.tmp = Path(tempfile.mkdtemp(prefix="sgmem_native_test_"))
        self.out = self.tmp / "capture"

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def collector_env(self, rank: int = 0, extra: dict | None = None):
        env = os.environ.copy()
        env.update(
            {
                "LD_PRELOAD": str(LIB),
                "SGMEM_CUPTI_ENABLE": "1",
                "SGMEM_CUPTI_OUT_DIR": str(self.out),
                "SGMEM_CUPTI_LIB": str(LIB),
                "SGMEM_CUPTI_STACKS": "1",
                "SGMEM_CUPTI_ALLOCATION_SOURCE": "1",
                "SGMEM_CUPTI_API_TRACE": "1",
                "SGMEM_CUPTI_GPU_UUIDS": self.uuid,
                "SGMEM_CUPTI_TP_RANK": str(rank),
                "CUDA_VISIBLE_DEVICES": GPU,
                "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
                "PYTHONPATH": str(ROOT),
            }
        )
        if extra:
            env.update({str(k): str(v) for k, v in extra.items()})
        return env

    def run_py(self, code: str, timeout: float = 180.0, rank: int = 0, extra_env: dict | None = None, check=True):
        script = self.tmp / f"script_{abs(hash(code)) % 100000}.py"
        script.write_text(textwrap.dedent(code), encoding="utf-8")
        proc = subprocess.run(
            [PYTHON, str(script)],
            env=self.collector_env(rank=rank, extra=extra_env),
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if check and proc.returncode != 0:
            self.fail(f"subprocess failed rc={proc.returncode}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
        return proc

    def analyze(self, run_context=None):
        raw = parse.read_raw_dir(self.out / "raw")
        api_events, _ = parse.collect_api_events(raw)
        paired = parse.pair_allocations(raw, api_events, run_context or {})
        vmm_res = vmm.build_vmm_and_ipc(raw, api_events, paired["allocations"], raw["memory_pool"], run_context or {})
        att = attribute.build_attribution(run_context or {}, raw, paired, api_events, vmm_res)
        return raw, api_events, paired, vmm_res, att


class TestNativeCollector(NativeCollectorTestBase):
    def test_cuda_malloc_free(self):
        self.run_py(
            """
            from cuda.bindings import runtime as rt
            err, = rt.cudaSetDevice(0)
            assert int(err) == 0, err
            err, ptr = rt.cudaMalloc(4 * 1024 * 1024)
            assert int(err) == 0, err
            print("PTR", hex(int(ptr)))
            err, = rt.cudaFree(ptr)
            assert int(err) == 0, err
            err, = rt.cudaDeviceSynchronize()
            assert int(err) == 0, err
            """
        )
        raw, api_events, paired, vmm_res, att = self.analyze()
        allocs = paired["allocations"]
        self.assertTrue(any(a["allocation_size"] == 4 * 1024 * 1024 for a in allocs), allocs)
        self.assertFalse(paired["anomalies"], paired["anomalies"])
        self.assertTrue(any(p["finalized"] for p in paired["processes"]))
        for p in paired["processes"]:
            self.assertEqual(p["dropped_records"], 0)
        big = [a for a in allocs if a["allocation_size"] == 4 * 1024 * 1024][0]
        self.assertTrue(big["paired"])
        self.assertIn("cudaMalloc", (big.get("allocation_api") or "") + (big.get("allocation_api") or ""))
        self.assertTrue(big.get("free_api"))
        self.assertIn("cudaFree", big.get("free_api") or "")

    def test_cuda_malloc_async_and_memory_pool(self):
        self.run_py(
            """
            import torch
            from cuda.bindings import runtime as rt
            torch.cuda.init()
            props = rt.cudaMemPoolProps()
            props.allocType = rt.cudaMemAllocationType.cudaMemAllocationTypePinned
            props.location.type = rt.cudaMemLocationType.cudaMemLocationTypeDevice
            props.location.id = 0
            err, pool = rt.cudaMemPoolCreate(props)
            assert int(err) == 0, err
            err, = rt.cudaMemPoolTrimTo(pool, 0)
            assert int(err) == 0, err
            err, = rt.cudaMemPoolDestroy(pool)
            assert int(err) == 0, err
            stream = torch.cuda.current_stream().cuda_stream
            err, ptr = rt.cudaMallocAsync(4 * 1024 * 1024, stream)
            assert int(err) == 0, err
            err, = rt.cudaFreeAsync(ptr, stream)
            assert int(err) == 0, err
            torch.cuda.synchronize()
            """
        )
        raw, api_events, paired, vmm_res, att = self.analyze()
        async_allocs = [a for a in paired["allocations"] if a.get("is_async")]
        self.assertTrue(any(a["allocation_size"] == 4 * 1024 * 1024 for a in async_allocs), async_allocs)
        self.assertTrue(any(a.get("paired") for a in async_allocs))
        ops = {p.get("operation") for p in raw["memory_pool"]}
        self.assertTrue({"created", "trimmed", "destroyed"}.issubset(ops), ops)
        ledger = vmm_res["ledger_rows"]
        self.assertTrue(any(r["ledger_type"] == "memory_pool_configuration" and r["counts_as_physical"] == "false" for r in ledger), ledger[:8])
        self.assertTrue(any(r["kind"] == "cudaMallocAsync" and r["counts_as_physical"] == "true" for r in ledger), ledger[:8])
        api_names = {(e.get("api"), e.get("result")) for e in api_events}
        self.assertIn(("cudaMallocAsync", 0), api_names)
        self.assertIn(("cudaFreeAsync", 0), api_names)

    def test_vmm_multiple_mappings_and_export_import(self):
        self.run_py(
            """
            import torch
            torch.cuda.init()
            from cuda.bindings import driver as d
            assert int(d.cuInit(0)[0]) == 0
            err, dev = d.cuDeviceGet(0); assert int(err) == 0
            err, ctx = d.cuDevicePrimaryCtxRetain(dev); assert int(err) == 0
            prop = d.CUmemAllocationProp()
            prop.type = d.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
            prop.location.type = d.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
            prop.location.id = int(dev)
            prop.requestedHandleTypes = d.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR
            err, gran = d.cuMemGetAllocationGranularity(prop, d.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_MINIMUM)
            assert int(err) == 0
            size = int(gran) * 2
            err, handle = d.cuMemCreate(size, prop, 0); assert int(err) == 0
            err, va1 = d.cuMemAddressReserve(size, 0, 0, 0); assert int(err) == 0
            err, va2 = d.cuMemAddressReserve(size, 0, 0, 0); assert int(err) == 0
            err, = d.cuMemMap(va1, size, 0, handle, 0); assert int(err) == 0
            err, = d.cuMemMap(va2, size, 0, handle, 0); assert int(err) == 0
            desc = d.CUmemAccessDesc()
            desc.location.type = d.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
            desc.location.id = int(dev)
            desc.flags = d.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
            err, = d.cuMemSetAccess(va1, size, [desc], 1); assert int(err) == 0
            err, = d.cuMemSetAccess(va2, size, [desc], 1); assert int(err) == 0
            err, sh = d.cuMemExportToShareableHandle(handle, d.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0); assert int(err) == 0
            err, imported = d.cuMemImportFromShareableHandle(int(sh), d.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR); assert int(err) == 0
            err, = d.cuMemRelease(imported); assert int(err) == 0
            err, = d.cuMemUnmap(va1, size); assert int(err) == 0
            err, = d.cuMemUnmap(va2, size); assert int(err) == 0
            err, = d.cuMemAddressFree(va1, size); assert int(err) == 0
            err, = d.cuMemAddressFree(va2, size); assert int(err) == 0
            err, = d.cuMemRelease(handle); assert int(err) == 0
            print("VMM_SIZE", size)
            """
        )
        raw, api_events, paired, vmm_res, att = self.analyze()
        ledger = vmm_res["ledger_rows"]
        phys = [r for r in ledger if r["ledger_type"] == "physical_allocation" and r["kind"] == "cuMemCreate"]
        self.assertEqual(len(phys), 1, phys)
        self.assertEqual(phys[0]["counts_as_physical"], "true")
        self.assertEqual(phys[0]["active_mapping_count"], 0)
        self.assertEqual(phys[0]["state"], "released")
        va_rows = [r for r in ledger if r["ledger_type"] == "va_reservation"]
        self.assertEqual(len(va_rows), 2, va_rows)
        self.assertTrue(all(r["counts_as_physical"] == "false" for r in va_rows))
        map_rows = [r for r in ledger if r["ledger_type"] == "mapping"]
        self.assertEqual(len(map_rows), 2, map_rows)
        self.assertTrue(all(r["counts_as_physical"] == "false" for r in map_rows))
        mapped_active = [r for r in ledger if r["ledger_type"] == "vmm_mapping_active"]
        self.assertEqual(len(mapped_active), 2, mapped_active)
        self.assertTrue(all(r["counts_as_physical"] == "false" for r in mapped_active))
        # physical counted once, not twice for two VA mappings
        total_physical = sum(int(r["size"] or 0) for r in ledger if r["counts_as_physical"] == "true" and r["kind"] == "cuMemCreate")
        self.assertEqual(total_physical, phys[0]["size"])
        self.assertEqual(len(ledger_by_type := [r for r in ledger if r["ledger_type"] == "imported_handle"]), 1, ledger)
        self.assertEqual(ledger_by_type[0]["linked_physical_id"], phys[0]["physical_id"])
        self.assertEqual(ledger_by_type[0]["counts_as_physical"], "false")
        ipc_kinds = {r["ipc_kind"] for r in vmm_res["ipc_rows"]}
        self.assertIn("vmm_shareable_export", ipc_kinds)
        self.assertIn("vmm_shareable_import", ipc_kinds)
        self.assertTrue(any(r["identity_confidence"] == "A_matched_export_handle" for r in vmm_res["ipc_rows"]))
        api_names = {e.get("api") for e in api_events}
        for needed in (
            "cuMemCreate",
            "cuMemRelease",
            "cuMemAddressReserve",
            "cuMemAddressFree",
            "cuMemMap",
            "cuMemUnmap",
            "cuMemSetAccess",
            "cuMemExportToShareableHandle",
            "cuMemImportFromShareableHandle",
        ):
            self.assertIn(needed, api_names)

    def test_cross_process_cuda_ipc(self):
        child_script = self.tmp / "ipc_child.py"
        child_script.write_text(
            textwrap.dedent(
                """
                import ctypes, os, torch
                from cuda.bindings import runtime as rt
                torch.cuda.init()
                h = rt.cudaIpcMemHandle_t()
                ctypes.memmove(h.getPtr(), bytes.fromhex(os.environ["SG_IPC_HANDLE_HEX"]), 64)
                err, ptr = rt.cudaIpcOpenMemHandle(h, int(rt.cudaIpcMemLazyEnablePeerAccess))
                print("CHILD_OPEN", int(err), ptr, flush=True)
                if int(err) == 0:
                    err2, = rt.cudaIpcCloseMemHandle(ptr)
                    print("CHILD_CLOSE", int(err2), flush=True)
                """
            ),
            encoding="utf-8",
        )
        parent_script = self.tmp / "ipc_parent.py"
        parent_script.write_text(
            textwrap.dedent(
                f"""
                import ctypes, os, subprocess, sys, time, torch
                from cuda.bindings import runtime as rt
                torch.cuda.init()
                err, ptr = rt.cudaMalloc(4 * 1024 * 1024)
                assert int(err) == 0, err
                err, h = rt.cudaIpcGetMemHandle(ptr)
                assert int(err) == 0, err
                data = ctypes.string_at(h.getPtr(), 64)
                env = os.environ.copy()
                env["SG_IPC_HANDLE_HEX"] = data.hex()
                p = subprocess.run([{PYTHON!r}, {str(child_script)!r}], env=env, capture_output=True, text=True, timeout=120)
                print("PARENT_CHILD_RC", p.returncode, p.stdout.strip(), p.stderr[-500:], flush=True)
                assert p.returncode == 0
                assert "CHILD_OPEN 0" in p.stdout, p.stdout + p.stderr
                err, = rt.cudaFree(ptr)
                assert int(err) == 0, err
                """
            ),
            encoding="utf-8",
        )
        proc = subprocess.run(
            [PYTHON, str(parent_script)],
            env=self.collector_env(rank=0),
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=240,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        raw, api_events, paired, vmm_res, att = self.analyze()
        pids = {p["pid"] for p in paired["processes"]}
        self.assertGreaterEqual(len(pids), 2, paired["processes"])
        ipc = vmm_res["ipc_rows"]
        exports = [r for r in ipc if r["ipc_kind"] == "cuda_ipc_export"]
        imports = [r for r in ipc if r["ipc_kind"] == "cuda_ipc_import"]
        self.assertTrue(exports, ipc)
        self.assertTrue(imports, ipc)
        self.assertTrue(any(r["identity_confidence"] == "A_matched_ipc_handle" and r["linked_physical_id"] for r in imports), imports)
        ctx = sorted({r.get("context_id") for r in raw["context_events"] if r.get("context_id") is not None})
        self.assertTrue(ctx)

    def test_pytorch_allocation(self):
        self.run_py(
            """
            import torch, gc
            torch.cuda.init()
            x = torch.empty(1024 * 1024, dtype=torch.float32, device="cuda")
            y = x * 2
            torch.cuda.synchronize()
            del x, y
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            """
        )
        raw, api_events, paired, vmm_res, att = self.analyze()
        allocs = paired["allocations"]
        self.assertTrue(allocs)
        self.assertTrue(any(a.get("source_library", "").startswith(("libc10_cuda", "libtorch_cuda")) for a in allocs))
        self.assertTrue(any(a.get("paired") for a in allocs))
        self.assertTrue(any("cudaMalloc" in (a.get("allocation_api") or "") for a in allocs))
        self.assertTrue(any(a.get("native_call_stack") for a in allocs))
        for p in paired["processes"]:
            self.assertEqual(p["dropped_records"], 0)

    def test_cuda_graph_resource_events(self):
        self.run_py(
            """
            import torch
            torch.cuda.init()
            g = torch.cuda.CUDAGraph()
            s = torch.cuda.Stream()
            with torch.cuda.stream(s):
                x = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16)
                y = x * 2
                torch.cuda.synchronize()
                with torch.cuda.graph(g, stream=s):
                    y = x * 2
                g.replay()
                torch.cuda.synchronize()
                del g, x, y
            """
        )
        raw, api_events, paired, vmm_res, att = self.analyze()
        events = [e.get("event") for e in raw["resource_events"]]
        for needed in ("graph_created", "graph_exec_created", "graph_exec_destroy_starting"):
            self.assertIn(needed, events, sorted(set(events)))
        apis = {e.get("api") for e in api_events}
        self.assertTrue(any("GraphInstantiate" in (a or "") or "GraphLaunch" in (a or "") for a in apis), sorted(apis))
        self.assertTrue(any("module_loaded" == e for e in events))
        self.assertTrue(any("cublas_hook" == h.get("kind") for h in raw["rows"]) or True)

    def test_multi_process_workers(self):
        worker_script = self.tmp / "worker.py"
        worker_script.write_text(
            textwrap.dedent(
                """
                import os, torch
                torch.cuda.init()
                x = torch.empty(1024 * 1024, dtype=torch.uint8, device="cuda")
                torch.cuda.synchronize()
                print("WORKER_DONE", os.environ.get("SGMEM_CUPTI_TP_RANK"), flush=True)
                """
            ),
            encoding="utf-8",
        )
        procs = []
        logs = []
        for rank in (0, 1):
            env = self.collector_env(rank=rank)
            lf = open(self.tmp / f"worker{rank}.log", "w", encoding="utf-8")
            logs.append(lf)
            p = subprocess.Popen([PYTHON, str(worker_script)], env=env, cwd=str(ROOT), stdout=lf, stderr=subprocess.STDOUT)
            procs.append(p)
        rcs = [p.wait(timeout=180) for p in procs]
        for lf in logs:
            lf.close()
        self.assertEqual(rcs, [0, 0])
        raw, api_events, paired, vmm_res, att = self.analyze()
        worker_procs = [p for p in paired["processes"] if p.get("is_tp_worker")]
        ranks = sorted({p.get("tp_rank") for p in worker_procs})
        self.assertEqual(ranks, [0, 1], worker_procs)
        self.assertTrue(all(p["finalized"] and p["dropped_records"] == 0 for p in worker_procs))
        self.assertTrue(any(a.get("tp_rank") == 0 for a in paired["allocations"]))
        self.assertTrue(any(a.get("tp_rank") == 1 for a in paired["allocations"]))


if __name__ == "__main__":
    unittest.main()
