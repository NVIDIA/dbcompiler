# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Hash and even-split shuffle integration checks on two GPUs."""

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


class ShuffleTest(unittest.TestCase):
    def setUp(self):
        if cupy.cuda.runtime.getDeviceCount() < 2:
            self.skipTest("Requires two GPUs")
        os.environ.setdefault("DBCOMPILER_HOST_POOL_BYTES", "1073741824")
        self.previous_device = cupy.cuda.runtime.getDevice()
        self.directory = tempfile.TemporaryDirectory(prefix="dbcompiler-shuffle-")
        self.schema = [("key", dbc.int32()), ("label", dbc.string())]
        self.parts = [
            [(1, "one long label"), (2, "two"), (2, "two duplicate")],
            [(3, "three"), (4, "four long label"), (5, "five")],
            [(1, "another one"), (9, "nine"), (99, "unmatched")],
        ]

    def tearDown(self):
        gc.collect()
        cupy.cuda.runtime.setDevice(self.previous_device)
        self.directory.cleanup()

    def load(self, session, name, parts, *, encoded=False):
        registered_schema = self.schema
        if encoded:
            registered_schema = [
                (
                    column,
                    data_type,
                    dbc.ColumnEncoding(has_pos_list=True, codes="for_bitpack")
                    if column == "label"
                    else dbc.ColumnEncoding(values="for_bitpack"),
                )
                for column, data_type in self.schema
            ]
        session.register_table(name, registered_schema)
        paths = []
        for partition, rows in enumerate(parts):
            path = Path(self.directory.name) / f"{name}-{partition}.parquet"
            pq.write_table(
                pa.table(
                    {
                        "key": pa.array([row[0] for row in rows], type=pa.int32()),
                        "label": pa.array([row[1] for row in rows], type=pa.string()),
                    }
                ),
                path,
            )
            paths.append(path)
        session.load_parquet(
            name, paths, residency="host", soft_row_limit=3, gpus=[0, 1]
        )

    @staticmethod
    def records(result, names):
        with cupy.cuda.Device(result.device):
            frame = result.to_cudf(names)
            return Counter(
                zip(
                    *(
                        frame[column].to_arrow().to_pylist()
                        for column in frame.columns
                    )
                )
            )

    def test_hash_shuffle_join_matches_reference_across_run_placements(self):
        session = dbc.Session(
            gpus=[0, 1],
            pool_percent_of_total_memory=1,
            device_cache_percent_of_pool=0,
        )
        self.load(session, "probe", self.parts, encoded=True)
        build_parts = [
            [(1, "build one"), (2, "build two first"), (2, "build two second")],
            [(4, "build four"), (9, "build nine")],
        ]
        self.load(session, "build", build_parts, encoded=True)

        probe = dbc.TableScanNode("probe", self.schema)
        build = dbc.TableScanNode("build", self.schema)
        probe = dbc.ShuffleNode(
            probe, dbc.HashPartitioner([probe.column("key")])
        )
        build = dbc.ShuffleNode(
            build, dbc.HashPartitioner([build.column("key")])
        )
        joined = dbc.InnerJoinNode(
            probe,
            build,
            left_keys=[probe.column("key")],
            right_keys=[build.column("key")],
        )
        query = session.compile(dbc.ConcatenateNode(dbc.GatherNode(joined)))
        expected = Counter(
            (probe_key, probe_label, build_key, build_label)
            for probe_part in self.parts
            for probe_key, probe_label in probe_part
            for build_part in build_parts
            for build_key, build_label in build_part
            if probe_key == build_key
        )
        for gpus, instances, partitions, threads in (
            ([0, 1], 2, 2, 4),
            ([0, 1], 5, 11, 3),
            ([1, 0], 3, 7, 4),
        ):
            result = query.execute(
                gpus=gpus,
                num_instances=instances,
                num_hash_partitions=partitions,
                num_threads=threads,
            )
            self.assertEqual(
                self.records(
                    result, ["probe_key", "probe_label", "build_key", "build_label"]
                ),
                expected,
            )

        string_build_parts = [
            [(10, "one long label"), (11, "two")],
            [(12, "four long label"), (13, "missing")],
        ]
        self.load(session, "string_build", string_build_parts, encoded=True)
        string_probe = dbc.TableScanNode("probe", self.schema)
        string_build = dbc.TableScanNode("string_build", self.schema)
        string_probe = dbc.ShuffleNode(
            string_probe,
            dbc.HashPartitioner([string_probe.column("label")]),
        )
        string_build = dbc.ShuffleNode(
            string_build,
            dbc.HashPartitioner([string_build.column("label")]),
        )
        string_join = dbc.InnerJoinNode(
            string_probe,
            string_build,
            left_keys=[string_probe.column("label")],
            right_keys=[string_build.column("label")],
        )
        string_query = session.compile(
            dbc.ConcatenateNode(dbc.GatherNode(string_join))
        )
        string_expected = Counter(
            (probe_key, probe_label, build_key, build_label)
            for probe_part in self.parts
            for probe_key, probe_label in probe_part
            for build_part in string_build_parts
            for build_key, build_label in build_part
            if probe_label == build_label
        )
        self.assertEqual(
            self.records(
                string_query.execute(
                    gpus=[1, 0],
                    num_instances=3,
                    num_hash_partitions=5,
                    num_threads=3,
                ),
                ["probe_key", "probe_label", "build_key", "build_label"],
            ),
            string_expected,
        )

    def test_split_shuffle_preserves_rows_and_strings(self):
        session = dbc.Session(
            gpus=[0, 1],
            pool_percent_of_total_memory=1,
            device_cache_percent_of_pool=0,
        )
        self.load(session, "split_input", self.parts, encoded=True)
        scan = dbc.TableScanNode("split_input", self.schema)
        query = session.compile(
            dbc.ConcatenateNode(
                dbc.GatherNode(dbc.ShuffleNode(scan, dbc.SplitPartitioner()))
            )
        )
        expected = Counter(row for part in self.parts for row in part)
        result = query.execute(
            gpus=[1, 0], num_instances=5, num_threads=3
        )
        self.assertEqual(self.records(result, ["key", "label"]), expected)

        session.register_table("empty_split_input", self.schema)
        empty_scan = dbc.TableScanNode("empty_split_input", self.schema)
        empty_query = session.compile(
            dbc.ConcatenateNode(
                dbc.GatherNode(
                    dbc.ShuffleNode(empty_scan, dbc.SplitPartitioner())
                )
            )
        )
        empty_result = empty_query.execute(
            gpus=[0, 1], num_instances=3, num_threads=2
        )
        self.assertEqual(
            self.records(empty_result, ["key", "label"]), Counter()
        )


if __name__ == "__main__":
    unittest.main()
