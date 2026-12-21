# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Global dictionary maintenance and explicit code conversion across GPUs."""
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


class GlobalDictionaryTest(unittest.TestCase):
    def setUp(self):
        os.environ.setdefault("DBCOMPILER_HOST_POOL_BYTES", "1073741824")
        self.directory = tempfile.TemporaryDirectory(prefix="global-dictionary-test-")
        self.parts = [["zebra long string", "abcdef", ""], ["abcdef", "zebra long string", "1234567"],
                      ["1234567", "abcdef", "zebra long string"]]
        self.paths = []
        for part_idx, labels in enumerate(self.parts):
            path = Path(self.directory.name) / f"part{part_idx}.parquet"
            pq.write_table(pa.table({"key": pa.array([1, 2, 3], type=pa.int32()),
                                     "label": pa.array(labels, type=pa.string())}), path)
            self.paths.append(path)
        self.schema = [("key", dbc.int32()), ("label", dbc.string())]

    def tearDown(self):
        gc.collect()
        self.directory.cleanup()

    def load(self, session, name="input", residency="host", codes="for_bitpack"):
        session.load_parquet(name, self.paths, schema=[
            ("key", dbc.int32()),
            ("label", dbc.string(), dbc.ColumnEncoding(has_pos_list=True, codes=codes)),
        ], residency=residency, soft_row_limit=3, gpus=list(session.gpus))

    def records(self, query, gpus):
        result = query.execute(gpus=gpus, num_instances=len(gpus), num_threads=len(gpus))
        with cupy.cuda.Device(result.device):
            return list(result.to_cudf(["label", "count"]).to_pandas().itertuples(index=False, name=None))

    def test_automatic_selection(self):
        session = dbc.Session(gpus=[0], pool_percent_of_total_memory=1,
                              device_cache_percent_of_pool=0)
        self.load(session, name="wide")
        path = Path(self.directory.name) / "small.parquet"
        pq.write_table(pa.table({"label": ["a", "b", "a"] * 4096}), path)
        session.load_parquet("small", [path], schema=[("label", dbc.string(),
            dbc.ColumnEncoding(has_pos_list=True, codes="for_bitpack"))], residency="host")
        session.load_parquet("plain", [path], schema=[("label", dbc.string())], residency="host")
        session.register_table("empty", [("label", dbc.string(),
            dbc.ColumnEncoding(has_pos_list=True, codes="for_bitpack"))])
        self.assertIsNone(session.maintain_dictionaries(max_cardinality=3))
        self.assertEqual(session._core.dictionary_info("empty", "label")["scope"], "local")
        self.assertEqual(session._core.dictionary_info("plain", "label")["scope"], "none")
        self.assertEqual(session._core.dictionary_info("small", "label"),
                         {"scope": "global", "cardinality": 2})
        self.assertEqual(session._core.dictionary_info("wide", "label")["scope"], "local")
        storage = session.table_storage_stats("small")
        self.assertLess(storage["columns"][0]["position_list_bytes"], storage["num_rows"] * 4)
        self.assertEqual(session.table_schema("small")[0][2].codes, "for_bitpack")
        session.maintain_dictionaries(max_cardinality=4)
        self.assertEqual(session._core.dictionary_info("small", "label"),
                         {"scope": "global", "cardinality": 2})
        self.assertEqual(session._core.dictionary_info("wide", "label"),
                         {"scope": "global", "cardinality": 4})
        for limit in [0, -1]:
            with self.assertRaises(ValueError):
                session.maintain_dictionaries(max_cardinality=limit)
        for limit in [True, 1.5]:
            with self.assertRaises(TypeError):
                session.maintain_dictionaries(max_cardinality=limit)

    def test_roundtrip_filter_shuffle_groupby(self):
        gpus = [0, 1] if cupy.cuda.runtime.getDeviceCount() >= 2 else [0]
        for residency, codes in [("host", "for_bitpack"), ("device", "plain")]:
            with self.subTest(residency=residency, codes=codes):
                session = dbc.Session(gpus=gpus, pool_percent_of_total_memory=1,
                                      device_cache_percent_of_pool=20)
                self.load(session, residency=residency, codes=codes)
                self.assertEqual(session._core.dictionary_info("input", "label")["scope"], "local")
                scan = dbc.TableScanNode("input", self.schema, cached_columns=["label"])
                filtered = dbc.FilterNode(scan, scan.column("key") > dbc.lit(1))
                encoded = dbc.StringToIdNode(filtered, "input", ["label"])
                for limit in [2, 3]:
                    session.maintain_dictionaries(max_cardinality=limit)
                    self.assertEqual(session._core.dictionary_info("input", "label")["scope"], "local")
                self.assertEqual(session._core.dictionary_info("input", "label")["scope"], "local")
                session.maintain_dictionaries()
                session.maintain_dictionaries()
                self.assertEqual(session._core.dictionary_info("input", "label"),
                                 {"scope": "global", "cardinality": 4})
                shuffled = dbc.ShuffleNode(encoded, dbc.HashPartitioner([encoded.column("label")]))
                grouped = dbc.AggregationNode(shuffled, keys=[shuffled.column("label")],
                    aggregates=[dbc.count().alias("count")], strategy=dbc.GroupbyStrategy.GLOBAL_ONLY)
                gathered = dbc.GatherNode(grouped)
                decoded = dbc.IdToStringNode(gathered, "input", ["label"])
                query = session.compile(dbc.SortNode(decoded, ["label"]))
                expected = sorted(Counter(label for part in self.parts for label in part[1:]).items())
                for placement in [gpus, list(reversed(gpus))]:
                    self.assertEqual(self.records(query, placement), expected)
                del query
                # Maintenance must also preserve ordinary string readers, without encode/decode.
                ordinary = dbc.AggregationNode(scan, keys=[scan.column("label")],
                    aggregates=[dbc.count().alias("count")], strategy=dbc.GroupbyStrategy.GLOBAL_ONLY)
                gathered = dbc.GatherNode(ordinary)
                merged = dbc.AggregationNode(gathered, keys=[gathered.column("label")],
                    aggregates=[dbc.sum(gathered.column("count")).alias("count")],
                    strategy=dbc.GroupbyStrategy.GLOBAL_ONLY)
                expected_all = sorted(Counter(label for part in self.parts for label in part).items())
                self.assertEqual(self.records(session.compile(dbc.SortNode(merged, ["label"])), gpus), expected_all)
                session.load_parquet("input", self.paths, residency=residency, soft_row_limit=3)
                self.assertEqual(session._core.dictionary_info("input", "label")["scope"], "local")
                self.assertEqual(self.records(session.compile(dbc.SortNode(merged, ["label"])), gpus),
                                 [(label, count * 2) for label, count in expected_all])
                del session
                gc.collect()

    def test_append_invalidates_global_dictionary(self):
        session = dbc.Session(gpus=[0], pool_percent_of_total_memory=1,
                              device_cache_percent_of_pool=0)
        self.load(session)
        session.maintain_dictionaries()
        path = Path(self.directory.name) / "extra.parquet"
        pq.write_table(pa.table({"key": pa.array([1], type=pa.int32()),
                                 "label": ["new value"]}), path)
        session.load_parquet("input", [path], residency="host")
        self.assertEqual(session._core.dictionary_info("input", "label")["scope"], "local")
        session.maintain_dictionaries()
        self.assertEqual(session._core.dictionary_info("input", "label"),
                         {"scope": "global", "cardinality": 5})
        scan = dbc.TableScanNode("input", self.schema)
        encoded = dbc.StringToIdNode(scan, "input", ["label"])
        decoded = dbc.IdToStringNode(encoded, "input", ["label"])
        compiled = session.compile(dbc.ConcatenateNode(dbc.GatherNode(decoded)))
        result = compiled.execute()
        self.assertEqual(result.num_rows, 10)
        del result
        session.load_parquet("input", [path], residency="host")
        with self.assertRaisesRegex(RuntimeError, "dictionary changed"):
            compiled.execute()

    def test_maintenance_phase(self):
        for asynchronous in [False, True]:
            with self.subTest(asynchronous=asynchronous):
                session = dbc.Session(gpus=[0], pool_percent_of_total_memory=1,
                                      device_cache_percent_of_pool=0)
                self.load(session)
                session.maintain_dictionaries()
                scan = dbc.ConcatenateNode(
                    dbc.GatherNode(dbc.TableScanNode("input", self.schema)))
                compiled = session.compile_async(scan) if asynchronous else session.compile(scan)
                with self.assertRaisesRegex(RuntimeError, "before the first query compilation"):
                    session.maintain_dictionaries()
                if asynchronous:
                    compiled = compiled.result()
                self.assertEqual(compiled.execute().num_rows, 9)
        session = dbc.Session(gpus=[0], pool_percent_of_total_memory=1,
                              device_cache_percent_of_pool=0)
        self.load(session)
        scan = dbc.TableScanNode("input", self.schema)
        with self.assertRaisesRegex(RuntimeError, "maintenance"):
            session.compile(dbc.ConcatenateNode(
                dbc.GatherNode(dbc.StringToIdNode(scan, "input", ["label"]))))
        with self.assertRaisesRegex(RuntimeError, "before the first query compilation"):
            session.maintain_dictionaries()

    def test_replaced_dictionary_rejects_compiled_plan(self):
        session = dbc.Session(gpus=[0], pool_percent_of_total_memory=1,
                              device_cache_percent_of_pool=20)
        self.load(session)
        scan = dbc.TableScanNode("input", self.schema, cached_columns=["label"])
        session.maintain_dictionaries()
        encoded = dbc.StringToIdNode(scan, "input", ["label"])
        decoded = dbc.IdToStringNode(encoded, "input", ["label"])
        compiled = session.compile(dbc.ConcatenateNode(dbc.GatherNode(decoded)))
        result = compiled.execute()
        self.assertEqual(result.num_rows, 9)
        del result
        gc.collect()
        session.unregister_table("input")
        self.load(session)
        with self.assertRaisesRegex(RuntimeError, "before the first query compilation"):
            session.maintain_dictionaries()
        with self.assertRaisesRegex(RuntimeError, "dictionary changed"):
            compiled.execute()

    def test_empty_and_invalid_decode(self):
        session = dbc.Session(gpus=[0], pool_percent_of_total_memory=1, device_cache_percent_of_pool=0)
        self.load(session)
        session.maintain_dictionaries()
        session.register_table("empty", [("label", dbc.string(),
            dbc.ColumnEncoding(has_pos_list=True, codes="for_bitpack"))])
        session.maintain_dictionaries()
        self.assertEqual(session._core.dictionary_info("empty", "label")["scope"], "local")
        self.load(session, name="other")
        one_path = Path(self.directory.name) / "one.parquet"
        pq.write_table(pa.table({"label": ["only"]}), one_path)
        session.load_parquet("one", [one_path], schema=[("label", dbc.string(),
            dbc.ColumnEncoding(has_pos_list=True, codes="for_bitpack"))], residency="host")
        session.maintain_dictionaries()
        scan = dbc.TableScanNode("input", self.schema)
        filtered = dbc.FilterNode(scan, scan.column("key") > dbc.lit(100))
        encoded = dbc.StringToIdNode(filtered, "input", ["label"])
        decoded = dbc.IdToStringNode(encoded, "input", ["label"])
        result = session.compile(dbc.ConcatenateNode(dbc.GatherNode(decoded))).execute()
        self.assertEqual(result.num_rows, 0)
        with self.assertRaisesRegex(RuntimeError, "wrong catalog dictionary"):
            session.compile(dbc.ConcatenateNode(
                dbc.GatherNode(dbc.StringToIdNode(scan, "other", ["label"]))))
        bad = dbc.ProjectNode(scan, [scan.column("key").alias("label")])
        with self.assertRaisesRegex(RuntimeError, "out of range"):
            session.compile(dbc.ConcatenateNode(
                dbc.GatherNode(dbc.IdToStringNode(bad, "one", ["label"])))).execute()


if __name__ == "__main__":
    unittest.main()
