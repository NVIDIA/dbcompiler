# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-input broadcast join and gather integration checks on one and two GPUs."""

from collections import Counter
import gc
import os
from pathlib import Path
import tempfile
import unittest

import cupy
import dbcompiler as dbc
import pyarrow as pa
import pyarrow.parquet as pq


class ExchangeFixture:
    """Broadcast join inputs and plans shared by the exchange tests."""

    required_gpus = 2

    def setUp(self):
        if cupy.cuda.runtime.getDeviceCount() < self.required_gpus:
            self.skipTest(f"Requires {self.required_gpus} GPUs")
        os.environ.setdefault("DBCOMPILER_HOST_POOL_BYTES", "1073741824")
        self.previous_device = cupy.cuda.runtime.getDevice()
        self.directory = tempfile.TemporaryDirectory(prefix="dbcompiler-exchange-")
        self.probe_schema = [("probe_key", dbc.int32()), ("probe_label", dbc.string())]
        self.build_schema = [("build_key", dbc.int32()), ("build_label", dbc.string()),
                             ("enabled", dbc.int32())]
        self.probe_parts = [
            [(1, "probe one long label"), (2, "probe two"), (2, "probe duplicate two")],
            [(3, "probe three"), (4, "probe four long label"), (5, "probe five")],
            [(1, "another probe one"), (9, "probe nine"), (99, "unmatched probe")],
        ]
        self.build_parts = [
            [(1, "build one long label", 1), (2, "build two first long label", 1),
             (2, "build two second long label", 1)],
            [(3, "disabled three", 0), (4, "build four long label", 1),
             (2, "disabled duplicate two", 0)],
            [(5, "build five", 1), (1, "disabled one", 0), (9, "build nine", 1)],
        ]

    def tearDown(self):
        gc.collect()
        cupy.cuda.runtime.setDevice(self.previous_device)
        self.directory.cleanup()

    def session(self, cached=False):
        return dbc.Session(gpus=[0, 1], pool_percent_of_total_memory=1,
                           device_cache_percent_of_pool=10 if cached else 0)

    def load(self, session, prefix, *, encoded=False, gpus=(0, 1),
             build_gpus=None, probe_parts=None, build_parts=None):
        for side, parts, schema in (
            ("probe", self.probe_parts if probe_parts is None else probe_parts, self.probe_schema),
            ("build", self.build_parts if build_parts is None else build_parts, self.build_schema),
        ):
            name = prefix + side
            registered = schema
            if encoded:
                registered = [(column, dtype,
                               dbc.ColumnEncoding(has_pos_list=True, codes="for_bitpack")
                               if "label" in column else dbc.ColumnEncoding(values="for_bitpack"))
                              for column, dtype in schema]
            session.register_table(name, registered)
            if not parts:
                continue
            paths = []
            for partition, rows in enumerate(parts):
                path = Path(self.directory.name) / f"{name}-{partition}.parquet"
                arrays = {
                    column: pa.array([row[column_idx] for row in rows],
                                     type=pa.string() if "label" in column else pa.int32())
                    for column_idx, (column, _) in enumerate(schema)
                }
                pq.write_table(pa.table(arrays), path)
                paths.append(path)
            session.load_parquet(name, paths, residency="host", soft_row_limit=3,
                                 gpus=build_gpus if side == "build" and build_gpus else gpus)

    def plan(self, prefix, *, broadcast=True, cached=False, relocate=False, threshold=0):
        probe = dbc.TableScanNode(prefix + "probe", self.probe_schema,
                                  cached_columns=[name for name, _ in self.probe_schema]
                                  if cached else ())
        build = dbc.TableScanNode(prefix + "build", self.build_schema,
                                  cached_columns=[name for name, _ in self.build_schema]
                                  if cached else ())
        build = dbc.FilterNode(build, build.column("enabled") > dbc.lit(threshold))
        if broadcast:
            build = dbc.BroadcastNode(build)
        if relocate:
            build = dbc.MaterializeNode(build, columns=(),
                                        relocate_columns=[name for name, _ in self.build_schema])
        probe = dbc.FilterNode(probe, probe.column("probe_key") > dbc.lit(0))
        joined = dbc.InnerJoinNode(probe, build,
                                   left_keys=[probe.column("probe_key")],
                                   right_keys=[build.column("build_key")])
        return dbc.ConcatenateNode(dbc.GatherNode(dbc.ProjectNode(joined, [0, 1, 2, 3])))

    def records(self, result):
        gpu = result.device
        with cupy.cuda.Device(gpu):
            frame = result.to_cudf(["probe_key", "probe_label", "build_key", "build_label"])
            return Counter(zip(*(frame[column].to_arrow().to_pylist() for column in frame.columns)))

    def expected(self):
        return Counter((probe_key, probe_label, build_key, build_label)
                       for probe in self.probe_parts for probe_key, probe_label in probe
                       for build in self.build_parts for build_key, build_label, enabled in build
                       if probe_key == build_key and enabled > 0)


class ExchangeTest(ExchangeFixture, unittest.TestCase):
    def test_broadcast_join_matches_single_gpu_across_widths_and_gpu_orders(self):
        for encoded, cached in ((False, False), (True, True)):
            with self.subTest(encoded=encoded, cached=cached):
                session = self.session(cached)
                self.load(session, "spread_", encoded=encoded)
                self.load(session, "single_", encoded=encoded, gpus=[0])
                baseline = session.compile(self.plan("single_", broadcast=False, cached=cached))
                expected = self.records(baseline.execute(gpu=0, num_threads=3))
                self.assertEqual(expected, self.expected())
                plan = self.plan("spread_", cached=cached, relocate=encoded)
                self.assertEqual(plan.column_names,
                                 ("probe_key", "probe_label", "build_key", "build_label"))
                query = session.compile(plan)
                affinity = os.sched_getaffinity(0)
                cupy.cuda.runtime.setDevice(1)
                for gpus, instances, threads in (([0, 1], 2, 4), ([0, 1], 5, 2),
                                                 ([1, 0], 3, 5)):
                    result = query.execute(gpus=gpus, num_instances=instances, num_threads=threads)
                    self.assertEqual(result.device, gpus[0])
                    self.assertEqual(self.records(result), expected)
                    self.assertEqual(cupy.cuda.runtime.getDevice(), 1)
                    self.assertEqual(os.sched_getaffinity(0), affinity)
                local = session.compile(self.plan("single_", cached=cached))
                for instances in (1, 3):
                    self.assertEqual(self.records(local.execute(gpus=[0], num_instances=instances,
                                                                 num_threads=2)), expected)
                if cached:
                    self.assertGreater(session.cache_stats(gpu=0)["hits"], 0)
                    self.assertGreater(session.cache_stats(gpu=1)["hits"], 0)
                del query, baseline, local, session
                gc.collect()

    def test_single_build_producer_feeds_every_receiving_instance(self):
        session = self.session()
        self.load(session, "local_build_", build_gpus=[0])
        query = session.compile(self.plan("local_build_"))
        self.assertEqual(self.records(query.execute(gpus=[1, 0], num_instances=4, num_threads=3)),
                         self.expected())

    def test_empty_inputs_and_filtered_empty_build_preserve_result_schema(self):
        session = self.session()
        for prefix, probe_parts, build_parts, threshold in (
            ("empty_build_", None, [], 0),
            ("empty_probe_", [], None, 0),
            ("filtered_empty_", None, None, 100),
            ("both_empty_", [], [], 0),
        ):
            self.load(session, prefix, probe_parts=probe_parts, build_parts=build_parts)
            query = session.compile(self.plan(prefix, threshold=threshold))
            result = query.execute(gpus=[0, 1], num_instances=4, num_threads=2)
            self.assertEqual(result.num_rows, 0)
            self.assertEqual(result.num_columns, 4)
            self.assertEqual(self.records(result), Counter())

    def test_gather_result_owns_strings_after_input_and_session_release(self):
        session = self.session(cached=True)
        self.load(session, "retained_", encoded=True)
        query = session.compile(self.plan("retained_", cached=True))
        result = query.execute(gpus=[1, 0], num_instances=3, num_threads=4)
        for name in ("retained_probe", "retained_build"):
            session.unregister_table(name)
        for gpu in (0, 1):
            self.assertEqual(session.cache_stats(gpu=gpu)["num_entries"], 0)
        frame = result.to_cudf(["probe_key", "probe_label", "build_key", "build_label"])
        del result, query, session
        gc.collect()
        with cupy.cuda.Device(1):
            actual = Counter(zip(*(frame[column].to_arrow().to_pylist() for column in frame.columns)))
        self.assertEqual(actual, self.expected())

    def test_gather_preserves_nullable_values_and_character_storage(self):
        session = self.session()
        schema = [("value", dbc.int32(nullable=True)), ("label", dbc.string(nullable=True))]
        paths = []
        for partition in range(2):
            path = Path(self.directory.name) / f"nullable-{partition}.parquet"
            pq.write_table(pa.table({"value": pa.array([1, None, partition], type=pa.int32()),
                                     "label": [None, "a long nullable string", "short"]}), path)
            paths.append(path)
        session.load_parquet("nullable", paths, schema=schema, residency="host", soft_row_limit=3)
        query = session.compile(
            dbc.ConcatenateNode(dbc.GatherNode(dbc.TableScanNode("nullable", schema))))
        result = query.execute(gpus=[1, 0], num_instances=3, num_threads=2)
        session.unregister_table("nullable")
        with cupy.cuda.Device(1):
            frame = result.to_cudf(["value", "label"])
            actual = Counter(zip(frame["value"].to_arrow().to_pylist(),
                                 frame["label"].to_arrow().to_pylist()))
        self.assertEqual(actual, Counter([(1, None), (1, None),
                                         (None, "a long nullable string"),
                                         (None, "a long nullable string"),
                                         (0, "short"), (1, "short")]))

    def test_terminal_gather_returns_duplicate_rows_from_encoded_positions(self):
        session = self.session(cached=True)
        self.load(session, "gather_", encoded=True)
        scan = dbc.TableScanNode("gather_probe", self.probe_schema,
                                 cached_columns=["probe_key", "probe_label"])
        query = session.compile(dbc.ConcatenateNode(dbc.GatherNode(scan)))
        for gpus in ([0, 1], [1, 0]):
            result = query.execute(gpus=gpus, num_instances=5, num_threads=2)
            with cupy.cuda.Device(result.device):
                frame = result.to_cudf(["key", "label"])
                actual = Counter(zip(frame["key"].to_arrow().to_pylist(),
                                     frame["label"].to_arrow().to_pylist()))
            self.assertEqual(actual, Counter(row for part in self.probe_parts for row in part))


class ExchangeDeliveryTest(ExchangeFixture, unittest.TestCase):
    """Delivery classes on one GPU, where forcing copy exercises the copying receivers."""

    required_gpus = 1

    def session(self, cached=False):
        return dbc.Session(gpus=[0], pool_percent_of_total_memory=1,
                           device_cache_percent_of_pool=10 if cached else 0)

    def test_delivery_classes_return_the_same_join_rows(self):
        for encoded in (False, True):
            with self.subTest(encoded=encoded):
                session = self.session()
                self.load(session, "local_", encoded=encoded, gpus=[0])
                plan = self.plan("local_", relocate=encoded)
                query = session.compile(plan)
                for delivery in (None, "borrow", "copy"):
                    for instances in (2, 3):
                        result = query.execute(gpus=[0], num_instances=instances,
                                               num_threads=3, exchange_delivery=delivery)
                        self.assertEqual(self.records(result), self.expected())
                with self.assertRaises(RuntimeError):
                    query.execute(gpus=[0], num_instances=2, exchange_delivery="peer")
                del query, session
                gc.collect()

    def test_concatenate_returns_streamed_rows_on_one_instance_only(self):
        def rows(result):
            with cupy.cuda.Device(result.device):
                frame = result.to_cudf(["probe_key", "probe_label"])
                return Counter(zip(*(frame[column].to_arrow().to_pylist()
                                     for column in frame.columns)))

        expected = Counter(row for part in self.probe_parts for row in part if row[0] > 1)
        for encoded in (False, True):
            with self.subTest(encoded=encoded):
                session = self.session()
                self.load(session, "concatenate_", encoded=encoded, gpus=[0])
                scan = dbc.TableScanNode("concatenate_probe", self.probe_schema)
                filtered = dbc.FilterNode(scan, scan.column("probe_key") > dbc.lit(1))
                # A filter only streams chunks, so the plan needs the concatenation to return a
                # table.
                query = session.compile(dbc.ConcatenateNode(filtered))
                self.assertEqual(
                    rows(query.execute(gpus=[0], num_instances=1, num_threads=2)), expected)
                # Each instance would hold only its own rows, and only instance 0's table is
                # returned.
                with self.assertRaises(NotImplementedError):
                    query.execute(gpus=[0], num_instances=2, num_threads=2)
                # A gather sends the rows to instance 0 but still streams them, so it cannot end
                # the plan either.
                with self.assertRaisesRegex(RuntimeError, "ConcatenateNode"):
                    session.compile(dbc.GatherNode(filtered))
                gathered = session.compile(dbc.ConcatenateNode(dbc.GatherNode(filtered)))
                self.assertEqual(
                    rows(gathered.execute(gpus=[0], num_instances=2, num_threads=2)), expected)
                del query, gathered, session
                gc.collect()

if __name__ == "__main__":
    unittest.main()
