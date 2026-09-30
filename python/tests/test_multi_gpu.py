# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

"""Integration checks requiring the native extension and two identical, peer-accessible GPUs.

Run with: python -m unittest discover -s python/tests -v
"""

import gc
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile
import unittest

import cupy
import dbcompiler as dbc
import pyarrow as pa
import pyarrow.parquet as pq


class MultiGPUTest(unittest.TestCase):
    def setUp(self):
        if cupy.cuda.runtime.getDeviceCount() < 2:
            self.skipTest("Requires two GPUs")
        if not (
            cupy.cuda.runtime.deviceCanAccessPeer(0, 1)
            and cupy.cuda.runtime.deviceCanAccessPeer(1, 0)
        ):
            self.skipTest("Requires two mutually peer-accessible GPUs")
        self.previous_device = cupy.cuda.runtime.getDevice()
        self.directory = tempfile.TemporaryDirectory(prefix="dbcompiler-multi-gpu-")
        self.path = Path(self.directory.name) / "input.parquet"
        self.schema = [("value", dbc.int32()), ("label", dbc.string())]
        pq.write_table(
            pa.table({
                "value": pa.array([1, 2, 3, 4], type=pa.int32()),
                "label": ["a", "long string from an input partition", "c", "another long string"],
            }),
            self.path,
        )

    def tearDown(self):
        cupy.cuda.runtime.setDevice(self.previous_device)
        self.directory.cleanup()
        gc.collect()

    def plan(self, table_name, cached=False):
        scan = dbc.TableScanNode(
            table_name, self.schema, cached_columns=["value", "label"] if cached else ()
        )
        filtered = dbc.FilterNode(scan, scan.column("value") > dbc.lit(1))
        materialized = dbc.MaterializeNode(
            filtered, columns=["value", "label"], relocate_columns=["value", "label"]
        )
        return dbc.SortNode(materialized, ["value"])

    def records(self, frame, gpu):
        with cupy.cuda.Device(gpu):
            return list(zip(frame["value"].to_arrow().to_pylist(),
                            frame["label"].to_arrow().to_pylist()))

    def test_concurrent_queries_use_selected_gpu_and_restore_caller(self):
        cupy.cuda.runtime.setDevice(1)
        session = dbc.Session(gpus=[0, 1], pool_percent_of_total_memory=1,
                              device_cache_percent_of_pool=0)
        self.assertEqual(session.gpus, (0, 1))
        self.assertEqual(cupy.cuda.runtime.getDevice(), 1)
        queries = []
        for gpu in (0, 1):
            name = f"input{gpu}"
            session.load_parquet(name, [self.path], schema=self.schema, gpu=gpu)
            queries.append(session.compile(self.plan(name)))
            self.assertEqual(cupy.cuda.runtime.getDevice(), 1)

        def execute(gpu):
            cupy.cuda.runtime.setDevice(1 - gpu)
            result = queries[gpu].execute(num_threads=3, gpu=gpu)
            self.assertEqual(result.device, gpu)
            self.assertEqual(cupy.cuda.runtime.getDevice(), 1 - gpu)
            frame = result.to_cudf(["value", "label"])
            self.assertEqual(cupy.cuda.runtime.getDevice(), 1 - gpu)
            return self.records(frame, gpu)

        with ThreadPoolExecutor(max_workers=2) as workers:
            results = list(workers.map(execute, (0, 1)))
        for records in results:
            self.assertEqual(records, [(2, "long string from an input partition"),
                                       (3, "c"), (4, "another long string")])
        with self.assertRaises(NotImplementedError):
            queries[0].execute(gpu=1, num_threads=3)
        self.assertEqual(cupy.cuda.runtime.getDevice(), 1)
        with self.assertRaises(RuntimeError):
            queries[0].execute(gpu=2)

    def test_run_settings_preserve_single_gpu_results_and_reject_missing_exchanges(self):
        session = dbc.Session(gpus=[1, 0], pool_percent_of_total_memory=1,
                              device_cache_percent_of_pool=0)
        session.load_parquet("input", [self.path], schema=self.schema, gpu=1)
        query = session.compile(self.plan("input"))
        cupy.cuda.runtime.setDevice(0)
        for options in ({}, {"gpus": [1], "num_instances": 1,
                             "num_threads": 2, "num_hash_partitions": 17}):
            result = query.execute(**options)
            self.assertEqual(result.device, 1)
            self.assertEqual(cupy.cuda.runtime.getDevice(), 0)
            self.assertEqual(len(self.records(result.to_cudf(["value", "label"]), 1)), 3)
        for options in ({"gpus": [1, 0]}, {"gpus": [1], "num_instances": 3}):
            with self.assertRaises(NotImplementedError):
                query.execute(**options)
        for options in ({"gpus": []}, {"gpus": [1, 1]}, {"gpus": [2]},
                        {"gpu": 1, "gpus": [1]}, {"num_threads": 0},
                        {"num_instances": 0}, {"num_hash_partitions": 0},
                        {"gpus": [1, 0], "num_threads": 1}):
            with self.assertRaises(RuntimeError):
                query.execute(**options)
        self.assertEqual(cupy.cuda.runtime.getDevice(), 0)
        session.unregister_table("input")

    def test_export_retains_resources_after_session_release(self):
        cupy.cuda.runtime.setDevice(0)
        session = dbc.Session(gpus=[1], pool_percent_of_total_memory=1,
                              device_cache_percent_of_pool=0)
        session.load_parquet("input", [self.path], schema=self.schema)
        query = session.compile(self.plan("input"))
        result = query.execute(num_threads=3)
        self.assertEqual(result.device, 1)
        frame = result.to_cudf(["value", "label"], row_limit=2)
        self.assertFalse(result.is_valid)
        del result, query, session
        gc.collect()
        self.assertEqual(cupy.cuda.runtime.getDevice(), 0)
        self.assertEqual(self.records(frame, 1),
                         [(2, "long string from an input partition"), (3, "c")])
        del frame
        gc.collect()
        self.assertEqual(cupy.cuda.runtime.getDevice(), 0)

    def test_default_gpu_host_cache_and_unregistration(self):
        os.environ.setdefault("DBCOMPILER_HOST_POOL_BYTES", "1073741824")
        cupy.cuda.runtime.setDevice(1)
        session = dbc.Session(pool_percent_of_total_memory=1, device_cache_percent_of_pool=10)
        self.assertEqual(session.gpus, (1,))
        session.load_parquet("input", [self.path], schema=self.schema, residency="host")
        query = session.compile(self.plan("input", cached=True))
        cupy.cuda.runtime.setDevice(0)
        for _ in range(2):
            result = query.execute(num_threads=3)
            frame = result.to_cudf(["value", "label"])
            self.assertEqual(len(self.records(frame, 1)), 3)
            del result, frame
            gc.collect()
        self.assertGreater(session.cache_stats(gpu=1)["hits"], 0)
        session.unregister_table("input")
        self.assertEqual(session.cache_stats(gpu=1)["num_entries"], 0)
        self.assertEqual(cupy.cuda.runtime.getDevice(), 0)


    def test_host_loading_rotates_over_gpu_group_and_continues_on_append(self):
        os.environ.setdefault("DBCOMPILER_HOST_POOL_BYTES", "1073741824")
        session = dbc.Session(gpus=[0, 1], pool_percent_of_total_memory=1,
                              device_cache_percent_of_pool=0)
        homes = []
        for gpu in (0, 1):
            name = f"local{gpu}"
            session.load_parquet(name, [self.path], schema=self.schema,
                                 residency="host", gpus=[gpu])
            placement = session.table_partition_locations(name)[0]
            self.assertIsNotNone(placement["numa_node"])
            self.assertIsNone(placement["gpu"])
            self.assertFalse(placement["unknown_host"])
            homes.append(placement["numa_node"])

        session.load_parquet("spread", [self.path] * 3, schema=self.schema,
                             residency="host", soft_row_limit=4, gpus=[0, 1])
        session.load_parquet("spread", [self.path] * 2, residency="host", soft_row_limit=4,
                             gpus=[0, 1])
        self.assertEqual([p["numa_node"] for p in session.table_partition_locations("spread")],
                         [homes[0], homes[1], homes[0], homes[1], homes[0]])
        session.load_parquet("reversed", [self.path] * 3, schema=self.schema,
                             residency="host", soft_row_limit=4, gpus=[1, 0])
        self.assertEqual([p["numa_node"] for p in session.table_partition_locations("reversed")],
                         [homes[1], homes[0], homes[1]])
        if homes[0] != homes[1]:
            query = session.compile(self.plan("spread"))
            for gpu in (0, 1):
                with self.assertRaisesRegex(NotImplementedError, "does not cover CPU NUMA"):
                    query.execute(gpu=gpu, num_threads=3)

    def test_local_host_queries_keep_device_and_cpu_affinity(self):
        os.environ.setdefault("DBCOMPILER_HOST_POOL_BYTES", "1073741824")
        session = dbc.Session(gpus=[0, 1], pool_percent_of_total_memory=1,
                              device_cache_percent_of_pool=10)
        queries = []
        for gpu in (0, 1):
            name = f"host{gpu}"
            session.load_parquet(name, [self.path] * 3, schema=self.schema,
                                 residency="host", soft_row_limit=4, gpus=[gpu])
            queries.append(session.compile(self.plan(name, cached=True)))

        def execute(gpu):
            cupy.cuda.runtime.setDevice(1 - gpu)
            affinity = os.sched_getaffinity(0)
            for _ in range(2):
                result = queries[gpu].execute(gpu=gpu, num_threads=3)
                frame = result.to_cudf(["value", "label"])
                self.assertEqual(len(self.records(frame, gpu)), 9)
                self.assertEqual(os.sched_getaffinity(0), affinity)
                self.assertEqual(cupy.cuda.runtime.getDevice(), 1 - gpu)
                del frame, result
            self.assertGreater(session.cache_stats(gpu=gpu)["hits"], 0)

        with ThreadPoolExecutor(max_workers=2) as workers:
            list(workers.map(execute, (0, 1)))

    def test_host_encoded_strings_and_positions_keep_local_home(self):
        os.environ.setdefault("DBCOMPILER_HOST_POOL_BYTES", "1073741824")
        session = dbc.Session(gpus=[0, 1], pool_percent_of_total_memory=1,
                              device_cache_percent_of_pool=10)
        schema = [("value", dbc.int32(), dbc.ColumnEncoding(values="for_bitpack")),
                  ("label", dbc.string(), dbc.ColumnEncoding(has_pos_list=True, codes="for_bitpack"))]
        for gpu in (0, 1):
            name = f"encoded{gpu}"
            session.load_parquet(name, [self.path], schema=schema, residency="host", gpus=[gpu])
            placement = session.table_partition_locations(name)[0]
            self.assertIsNotNone(placement["numa_node"])
            self.assertFalse(placement["unknown_host"])
            scan = dbc.TableScanNode(name, self.schema, cached_columns=["value", "label"])
            materialized = dbc.MaterializeNode(scan, columns=["value", "label"],
                                              relocate_columns=["value", "label"])
            query = session.compile(dbc.SortNode(materialized, ["value"]))
            frame = query.execute(gpu=gpu, num_threads=3).to_cudf(["value", "label"])
            self.assertEqual(len(self.records(frame, gpu)), 4)
            self.assertEqual(self.records(frame, gpu)[1][1], "long string from an input partition")

    def test_invalid_loading_groups_are_rejected(self):
        session = dbc.Session(gpus=[0, 1], pool_percent_of_total_memory=1)
        for group in ([], [0, 0]):
            with self.assertRaises(ValueError):
                session.load_parquet("input", [self.path], schema=self.schema, gpus=group)
        with self.assertRaises(ValueError):
            session.load_parquet("input", [self.path], schema=self.schema, gpu=0, gpus=[0])
        session.register_table("input", self.schema)
        with self.assertRaises(RuntimeError):
            session.load_parquet("input", [self.path], gpus=[2])


if __name__ == "__main__":
    unittest.main()
