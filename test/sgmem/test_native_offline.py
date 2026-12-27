"""Offline (no-GPU) tests for native attribution logic."""

from __future__ import annotations

import unittest

from sgmem.native import attribute, parse, vmm


def _cb(pid, domain, corr, api, site, params=None, result=None, wall_ns=1000, stack=None):
    return {
        "kind": "api_callback",
        "pid": pid,
        "domain": domain,
        "correlation_id": corr,
        "api": api,
        "site": site,
        "params": params or {},
        "result": result,
        "wall_ns": wall_ns,
        "native_call_stack": stack or [],
        "semantic_scope": "test",
        "tid": 1,
    }


class TestNativeOffline(unittest.TestCase):
    def test_vmm_multiple_mappings_counted_once(self):
        callbacks = [
            _cb(10, "driver", 1, "cuMemCreate", "enter", {"size": 4096}, wall_ns=100),
            _cb(10, "driver", 1, "cuMemCreate", "exit", {"size": 4096, "handle": "0xaa"}, result=0, wall_ns=110),
            _cb(10, "driver", 2, "cuMemAddressReserve", "exit", {"size": 4096, "ptr": "0x1000"}, result=0, wall_ns=120),
            _cb(10, "driver", 3, "cuMemAddressReserve", "exit", {"size": 4096, "ptr": "0x2000"}, result=0, wall_ns=130),
            _cb(10, "driver", 4, "cuMemMap", "exit", {"ptr": "0x1000", "size": 4096, "offset": 0, "handle": "0xaa"}, result=0, wall_ns=140),
            _cb(10, "driver", 5, "cuMemMap", "exit", {"ptr": "0x2000", "size": 4096, "offset": 0, "handle": "0xaa"}, result=0, wall_ns=150),
            _cb(10, "driver", 6, "cuMemExportToShareableHandle", "exit", {"handle": "0xaa", "handle_type": 1, "shareable_fd": 9}, result=0, wall_ns=160),
            _cb(10, "driver", 7, "cuMemImportFromShareableHandle", "exit", {"handle_type": 1, "os_handle_fd": 9, "handle": "0xbb"}, result=0, wall_ns=170),
            _cb(10, "driver", 8, "cuMemUnmap", "exit", {"ptr": "0x1000", "size": 4096}, result=0, wall_ns=180),
            _cb(10, "driver", 9, "cuMemUnmap", "exit", {"ptr": "0x2000", "size": 4096}, result=0, wall_ns=190),
            _cb(10, "driver", 10, "cuMemRelease", "exit", {"handle": "0xaa"}, result=0, wall_ns=200),
        ]
        raw = {"memory2": [], "memory_pool": [], "api_activity": [], "api_callback": callbacks, "scopes": {}, "meta": {}, "enable": {}, "stop": {}}
        api_events, _ = parse.collect_api_events(raw)
        res = vmm.build_vmm_and_ipc(raw, api_events, [], [], {})
        ledger = res["ledger_rows"]
        phys = [r for r in ledger if r["ledger_type"] == "physical_allocation" and r["kind"] == "cuMemCreate"]
        self.assertEqual(len(phys), 1)
        self.assertEqual(phys[0]["counts_as_physical"], "true")
        self.assertEqual(phys[0]["active_mapping_count"], 0)
        self.assertEqual(phys[0]["state"], "released")
        self.assertEqual(sum(int(r["size"]) for r in ledger if r["counts_as_physical"] == "true"), 4096)
        va = [r for r in ledger if r["ledger_type"] == "va_reservation"]
        self.assertEqual(len(va), 2)
        self.assertTrue(all(r["counts_as_physical"] == "false" for r in va))
        mappings = [r for r in ledger if r["ledger_type"] == "mapping"]
        self.assertEqual(len(mappings), 2)
        imp = [r for r in ledger if r["ledger_type"] == "imported_handle"]
        self.assertEqual(len(imp), 1)
        self.assertEqual(imp[0]["counts_as_physical"], "false")
        self.assertEqual(imp[0]["linked_physical_id"], phys[0]["physical_id"])

    def test_cross_process_unmatched_vmm_import_not_counted_physical(self):
        callbacks = [
            _cb(10, "driver", 1, "cuMemExportToShareableHandle", "exit", {"handle": "0xaa", "handle_type": 1, "shareable_fd": 9}, result=0, wall_ns=100),
            _cb(20, "driver", 2, "cuMemImportFromShareableHandle", "exit", {"handle_type": 1, "os_handle_fd": 9, "handle": "0xcc"}, result=0, wall_ns=110),
        ]
        raw = {"memory2": [], "memory_pool": [], "api_activity": [], "api_callback": callbacks, "scopes": {}, "meta": {}, "enable": {}, "stop": {}}
        api_events, _ = parse.collect_api_events(raw)
        res = vmm.build_vmm_and_ipc(raw, api_events, [], [], {})
        imp = [r for r in res["ledger_rows"] if r["ledger_type"] == "imported_handle_identity_unconfirmed"]
        self.assertEqual(len(imp), 1)
        self.assertEqual(imp[0]["counts_as_physical"], "false")
        self.assertEqual(imp[0]["potential_duplicate"], "true")
        self.assertIn("unconfirmed", imp[0]["uncertainty"])
        self.assertEqual(sum(int(r["size"]) for r in res["ledger_rows"] if r["counts_as_physical"] == "true"), 0)

    def test_ipc_close_release_not_unmatched_anomaly(self):
        raw = {
            "rows": [],
            "files": [],
            "by_pid": {},
            "meta": {},
            "enable": {},
            "stop": {},
            "scopes": {},
            "memory2": [
                {
                    "kind": "activity", "activity": "memory2", "operation": "release",
                    "pid": 1, "context_id": 1, "address": "0x1000", "address_u64": 0x1000,
                    "bytes": 4096, "timestamp_ns": 100, "epoch_est_ns": 100,
                    "allocation_api": "cudaIpcCloseMemHandle", "source": "",
                    "correlation_id": 5, "device_id": 0, "stream_id": 0,
                }
            ],
            "memory_pool": [], "api_activity": [], "api_callback": [],
            "resource_events": [], "cublas_hooks": [], "context_events": [], "external_correlation": [],
        }
        paired = parse.pair_allocations(raw, [], {})
        self.assertEqual(len(paired["anomalies"]), 0)
        self.assertEqual(len(paired["ipc_release_events"]), 1)
        self.assertIn("IpcCloseMemHandle", paired["ipc_release_events"][0]["api"])

    def test_component_classification_rules(self):
        ctx = {"module_intervals": [], "graph_intervals": [], "context_intervals": []}
        base = {
            "source_library": "", "source_library_path": "", "stack_modules": [],
            "native_call_stack": [], "allocation_api": "cudaMalloc", "semantic_scope": "comm_init",
            "allocation_epoch_ns": 1000, "allocation_timestamp_ns": 1000, "pid": 1, "tid": 1,
            "allocation_address_u64": 0x1000, "allocation_size": 1024,
        }
        nccl = dict(base, source_library="libnccl.so.2", source_library_path="/x/libnccl.so.2")
        self.assertEqual(attribute._classify_core(nccl, ctx)["component"], "nccl")
        cublas = dict(base, source_library="libcublas.so.13", source_library_path="/x/libcublas.so.13")
        self.assertEqual(attribute._classify_core(cublas, ctx)["component"], "cublas_cublaslt")
        custom = dict(base, stack_modules=["libsgmem_cupti.so", "sgl_kernel_jit_communicator.so"])
        self.assertEqual(attribute._classify_core(custom, ctx)["component"], "sglang_custom_allreduce")
        fixture = dict(base, source_library="libflashinfer.so")
        self.assertEqual(attribute._classify_core(fixture, ctx)["component"], "flashinfer")
        driver = dict(base, source_library="libcuda.so.1")
        self.assertEqual(attribute._classify_core(driver, ctx)["component"], "cuda_driver_internal")
        unknown = dict(base)
        self.assertEqual(attribute._classify_core(unknown, ctx)["component"], "remaining_unknown")
        self.assertEqual(attribute._classify_core(unknown, ctx)["evidence_grade"], "U")


if __name__ == "__main__":
    unittest.main()
