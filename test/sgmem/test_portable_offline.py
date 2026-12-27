"""Synthetic CPU checks for the portable collector and offline workflow."""

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from sgmem.native import attribute, parse, report, vmm, workflow
from sgmem import orchestrator, visuals


class PortableTests(unittest.TestCase):
    def test_scope_needs_live_pointer(self):
        ctx = dict(
            module_intervals=[],
            graph_intervals=[],
            context_intervals=[],
            custom_buffers={(1, 4096): [(5, "_symm_tensor")]},
        )
        alloc = dict(
            source_library="libcudart.so.13",
            allocation_api="cudaMalloc",
            semantic_scope="custom_allreduce_init",
            pid=1,
            allocation_address_u64=4096,
            allocation_epoch_ns=1,
        )
        self.assertEqual(attribute._classify_core(alloc, ctx)["evidence_grade"], "A")
        for change in (dict(free_epoch_ns=5), dict(pid=2), dict(allocation_epoch_ns=6)):
            result = attribute._classify_core(dict(alloc, **change), ctx)
            self.assertEqual(result["component"], "sglang_custom_allreduce")
            self.assertEqual(result["evidence_grade"], "C")
        self.assertEqual(
            attribute._classify_core(dict(alloc, pid=2, semantic_scope=""), ctx)[
                "evidence_grade"
            ],
            "D",
        )

    def test_vmm_snapshot_match_and_signed_residual(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "rank7.proc.json").write_text(json.dumps({"rank": 7, "pid": 18}))
            (root / "rank7_snapshot_ready.json").write_text(
                json.dumps(
                    {
                        "wall_ns": 10,
                        "segments": [],
                        "communication": {
                            "groups": [
                                {
                                    "visible_tensors": [
                                        {"attr": "_symm_tensor", "storage_ptr": 4096}
                                    ]
                                }
                            ]
                        },
                    }
                )
            )
            ctx = parse.load_run_context(root)
            ctx["reconciliation"] = [
                dict(
                    rank=7,
                    checkpoint="ready",
                    T_bytes=4096,
                    F_median_bytes=0,
                    D_bytes=0,
                    R_bytes=0,
                    E_bytes=4096,
                )
            ]
            raw = {
                "memory2": [],
                "cublas_hooks": [],
                "resource_events": [],
                "memory_pool": [],
            }
            events = [
                dict(
                    pid=18,
                    api="cuMemCreate",
                    wall_ns=3,
                    result=0,
                    params=dict(handle="h", size=4096, location_type=1),
                ),
                dict(
                    pid=18,
                    api="cuMemMap",
                    wall_ns=4,
                    result=0,
                    params=dict(handle="h", ptr="0x1000", size=4096),
                ),
            ]
            ledger = vmm.build_vmm_and_ipc(raw, events, [], [], ctx)
            spec = {"by_rank": {"7": {"ready": workflow.calibration_entry(10, 12)}}}
            result = attribute.build_attribution(
                ctx, raw, {"allocations": [], "processes": []}, events, ledger, spec
            )
            row = result["reconciliation"][0]
            self.assertEqual(row["ext_sglang_custom_allreduce_bytes"], 4096)
            self.assertEqual(row["E_new_bytes"], -12)
            self.assertTrue(row["negative_residual"])
            self.assertFalse(
                visuals.capacity(root, "negative", {"unknown": -12}, 4096, "test")
            )

    def test_fabric_and_host(self):
        for n in (16, 128):
            handle = "a" * n
            events = [
                dict(
                    pid=1,
                    api="cuMemCreate",
                    params=dict(size=1024, handle="a", location_type=3),
                ),
                dict(
                    pid=1,
                    api="cuMemExportToShareableHandle",
                    params=dict(handle="a", handle_type=8, shareable_handle_hex=handle),
                ),
                dict(
                    pid=2,
                    api="cuMemImportFromShareableHandle",
                    params=dict(handle="b", handle_type=8, fabric_handle_hex=handle),
                ),
            ]
            for i, event in enumerate(events):
                event.update(wall_ns=i + 1, result=0)
            ledger = vmm.build_vmm_and_ipc({}, events, [], [], {})["ledger_rows"]
            self.assertTrue(all(r["counts_as_physical"] == "false" for r in ledger))
            self.assertEqual(ledger[-1]["ledger_type"] == "imported_handle", n == 128)

    def test_graph_bytes_exclusive(self):
        rows = [
            dict(rank=0, snapshot="ready", pool=pool, purpose=purpose, bytes=size)
            for pool, purpose, size in [
                ("graph_private", "workspace", 4),
                ("graph_private", "inactive_free", 8),
                ("default", "workspace", 7),
                ("default", "weights", 100),
                ("default", "activation", 5),
            ]
        ]
        self.assertEqual(
            visuals.split(rows, 0, "ready"),
            dict(graph=12, workspace=7, weights=100, activation=5),
        )

    def test_capacity_must_conserve_bytes(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertFalse(
                visuals.capacity(Path(d), "test", {"weights": 10}, 9, "test")
            )
            self.assertTrue(
                visuals.capacity(
                    Path(d), "test", {"weights": 10, "graph": 5}, 15, "test"
                )
            )
            self.assertIn("Torch Graph Pool", (Path(d) / "test.svg").read_text())

    def test_pools(self):
        segments = [
            {"address": 100 * i, "total_size": 90, "segment_pool_id": p}
            for i, p in enumerate(([0, 0], [0, 2], [7, 0]))
        ]
        context = {
            "rank_info": {0: {}},
            "snapshots": {(0, "ready"): {"segments": segments}},
        }
        pools = attribute.build_torch_snapshot_info(context)[0, "ready"]["segments"]
        self.assertEqual(
            [s["pool"] for s in pools], ["default", "graph_private", "graph_private"]
        )

    def test_workspace(self):
        ctx = dict(module_intervals=[], graph_intervals=[], context_intervals=[])
        alloc = {"source_library": "libcublas.so.13"}
        self.assertEqual(
            attribute._classify_core(alloc, ctx)["purpose"], "cublas_internal"
        )
        alloc["cublas_workspace_hook_match"] = {"workspace_size": 4096}
        self.assertEqual(
            attribute._classify_core(alloc, ctx)["purpose"], "cublas_native_workspace"
        )

    def test_injection(self):
        env = {"LD_PRELOAD": "previous.so", "CUDA_VISIBLE_DEVICES": "2,1"}
        workflow.inject(
            env, {"library": "collector.so"}, Path("/tmp/profile"), ["a", "b"]
        )
        self.assertEqual(env["LD_PRELOAD"], "collector.so:previous.so")
        self.assertEqual(env["SGMEM_CUPTI_GPU_UUIDS"], "a,b")
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "2,1")

    def test_incomplete_worker(self):
        rows = report._coverage_rows(
            {},
            {"processes": []},
            {"manifest": {"params": {"tp": 2}}},
            {"allocations": [], "reconciliation": []},
        )
        self.assertEqual(
            [r["status"] for r in rows if "worker_captured" in r["check"]],
            ["FAIL", "FAIL"],
        )

    def test_calibration(self):
        for off, on in ((-1, 5), (5, 4), (0, 0)):
            with self.assertRaises(ValueError):
                workflow.calibration_entry(off, on)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "manifest.json").write_text('{"params":{"tp":1}}')
            (root / "rank0.proc.json").write_text('{"uuid":"A"}')
            entry = workflow.calibration_entry(100, 105)
            spec = {
                "by_rank": {"0": dict.fromkeys(("ready", "request_end"), entry)},
                "uuids": {"0": "B"},
            }
            path = root / "diff.json"
            path.write_text(json.dumps(spec))
            with self.assertRaisesRegex(ValueError, "device mismatch"):
                workflow.rebuild(root, root, path)
            entry["bytes"] += 1
            path.write_text(json.dumps(spec))
            with self.assertRaisesRegex(ValueError, "invalid differential"):
                workflow.rebuild(root, root, path)

    def test_isolation(self):
        with patch.object(
            orchestrator.common,
            "nvml_driver_and_gpus",
            return_value={"gpus": [{"index": 0, "uuid": "GPU-A"}]},
        ):
            for visible in ("", "GPU-B", "-1", "1"):
                with (
                    patch.dict(os.environ, CUDA_VISIBLE_DEVICES=visible),
                    self.assertRaises(RuntimeError),
                ):
                    orchestrator.check_gpu_requirements([0])

    def test_phase_deltas(self):
        names = ["graph_instantiated", "exec_destroyed"]
        gpu = {
            "post_exit_delta_vs_baseline_bytes": 0,
            "phases": {
                name: {"delta_vs_baseline_bytes": v, "samples": 8}
                for name, v in zip(names, [120, 100])
            },
        }
        nat = {
            "processes": [{"finalized": True, "enable_ok": True}],
            "phases": {name: {"active_total_bytes": 10} for name in names},
        }
        res = dict(
            returncode=0,
            native=nat,
            nvml={"gpus": {3: gpu}},
            markers=[{"phase": name} for name in names],
        )
        self.assertEqual(
            [row["opaque_step_bytes"] for row in workflow.phase_deltas(res, 3)],
            [110, -20],
        )
