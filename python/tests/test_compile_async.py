# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

"""Checks for asynchronous compilation and per-link compile timings, on one GPU.

Run with: python -m unittest discover -s python/tests -v
"""

from concurrent.futures import ThreadPoolExecutor
import gc
from pathlib import Path
import tempfile
import unittest

import cupy
import dbcompiler as dbc
import pyarrow as pa
import pyarrow.parquet as pq

input_values = [4, 1, 5, 2, 3]


class CompileAsyncTest(unittest.TestCase):
    def setUp(self):
        self.previous_device = cupy.cuda.runtime.getDevice()
        self.directory = tempfile.TemporaryDirectory(prefix="dbcompiler-compile-async-")
        self.path = Path(self.directory.name) / "input.parquet"
        self.schema = [("value", dbc.int32())]
        pq.write_table(pa.table({"value": pa.array(input_values, type=pa.int32())}), self.path)

    def tearDown(self):
        gc.collect()
        cupy.cuda.runtime.setDevice(self.previous_device)
        self.directory.cleanup()

    def session(self, **options):
        session = dbc.Session(pool_percent_of_total_memory=1, device_cache_percent_of_pool=0,
                              **options)
        session.load_parquet("input", [self.path], schema=self.schema)
        return session

    def plan(self, threshold):
        """Returns the input values greater than ``threshold``, in ascending order."""
        scan = dbc.TableScanNode("input", self.schema)
        filtered = dbc.FilterNode(scan, scan.column("value") > dbc.lit(threshold))
        return dbc.SortNode(dbc.MaterializeNode(filtered, columns=["value"]), ["value"])

    def expected(self, threshold):
        return sorted(value for value in input_values if value > threshold)

    def values(self, query):
        result = query.execute()
        with cupy.cuda.Device(result.device):
            return result.to_cudf(["value"])["value"].to_arrow().to_pylist()

    def test_result_executes_like_compile(self):
        session = self.session()
        pending = session.compile_async(self.plan(2))
        self.assertIsInstance(pending, dbc.PendingQuery)
        compiled = pending.result()
        self.assertTrue(pending.done())
        self.assertIsInstance(compiled, dbc.CompiledQuery)
        self.assertEqual(self.values(compiled), self.values(session.compile(self.plan(2))))
        self.assertEqual(self.values(compiled), self.expected(2))

    def test_malformed_plan_raises_from_compile_async(self):
        session = self.session()
        scan = dbc.TableScanNode("input", [("missing", dbc.int32())])
        plan = dbc.SortNode(dbc.MaterializeNode(scan, columns=["missing"]), ["missing"])
        with self.assertRaises(RuntimeError):
            session.compile_async(plan)
        self.assertEqual(self.values(session.compile(self.plan(3))), self.expected(3))

    def test_concurrent_result_calls_retrieve_once(self):
        session = self.session()
        pending = session.compile_async(self.plan(1))

        def retrieve(_):
            try:
                return pending.result()
            except RuntimeError as error:
                return error

        with ThreadPoolExecutor(max_workers=2) as workers:
            outcomes = list(workers.map(retrieve, range(2)))
        compiled = [outcome for outcome in outcomes if isinstance(outcome, dbc.CompiledQuery)]
        errors = [outcome for outcome in outcomes if isinstance(outcome, RuntimeError)]
        self.assertEqual((len(compiled), len(errors)), (1, 1))
        self.assertEqual(self.values(compiled[0]), self.expected(1))

    def test_link_timings_cover_each_container_unit_once(self):
        session = self.session()
        scan = dbc.TableScanNode("input", self.schema)
        grouped = dbc.AggregationNode(input=scan, keys=[scan.column("value")],
                                      aggregates=[dbc.count()])
        link_timings = session.compile(dbc.SortNode(grouped, [0])).link_timings
        units_by_container = {}
        origin_by_container = {}
        for link_unit in link_timings:
            container_idx = link_unit["container_idx"]
            units_by_container.setdefault(container_idx, []).append(link_unit["unit_idx"])
            origin = (link_unit["pipeline_idx"], link_unit["operator_idx"])
            self.assertEqual(origin_by_container.setdefault(container_idx, origin), origin)
            self.assertTrue(link_unit["kernel_names"])
            self.assertGreater(link_unit["jitlink_ms"], 0)
            self.assertGreater(link_unit["cubin_size"], 0)
        # Entries come grouped by container, and containers count up from zero.
        self.assertEqual(list(units_by_container), list(range(len(units_by_container))))
        for unit_indices in units_by_container.values():
            self.assertEqual(unit_indices, list(range(len(unit_indices))))
        # A groupby container links its init, accumulate, and extract kernels separately.
        self.assertGreater(max(map(len, units_by_container.values())), 1)
        origins = list(origin_by_container.values())
        self.assertEqual(origins, sorted(set(origins)))

    def test_one_compile_thread_compiles_several_plans_and_invalid_counts_raise(self):
        session = self.session(compile_threads=1)
        pending = [session.compile_async(self.plan(threshold)) for threshold in (0, 3)]
        self.assertEqual([self.values(query.result()) for query in pending],
                         [self.expected(0), self.expected(3)])
        for compile_threads, error in ((0, ValueError), (-1, ValueError),
                                       (True, TypeError), (1.5, TypeError)):
            with self.assertRaises(error):
                dbc.Session(compile_threads=compile_threads)

    def test_standard_pool_kinds_execute_and_other_values_raise(self):
        # RMM_FABRIC requires IMEX authorization and is covered by GPU pool tests.
        for pool_kind in (dbc.DevicePoolKind.AUTOMATIC, dbc.DevicePoolKind.RMM,
                          dbc.DevicePoolKind.CUDA_ASYNC):
            with self.subTest(pool_kind=pool_kind):
                session = self.session(pool_kind=pool_kind)
                self.assertEqual(self.values(session.compile(self.plan(2))), self.expected(2))
                del session
                gc.collect()
        for pool_kind in (True, False, 1, None):
            with self.subTest(pool_kind=pool_kind), self.assertRaises(TypeError):
                dbc.Session(pool_kind=pool_kind)


if __name__ == "__main__":
    unittest.main()
