# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Replicated anti joins and Q21, including compressed probes and cross-GPU matches."""

from collections import Counter
import datetime
import gc
from pathlib import Path
import tempfile
import unittest

import cupy
import dbcompiler as dbc
import pyarrow as pa
import pyarrow.parquet as pq

from queries import tpch
from queries.python.single_gpu import tpch_q21 as single_q21
from queries.python.multi_gpu import tpch_q21 as multi_q21


class ReplicatedAntiJoinTest(unittest.TestCase):
    def setUp(self):
        if cupy.cuda.runtime.getDeviceCount() < 2:
            self.skipTest("Requires two GPUs")
        if not all(cupy.cuda.runtime.deviceCanAccessPeer(src, dst)
                   for src, dst in ((0, 1), (1, 0))):
            self.skipTest("Requires mutual peer access")
        self.previous_device = cupy.cuda.runtime.getDevice()
        self.directory = tempfile.TemporaryDirectory(prefix="dbcompiler-anti-")
        self.root = Path(self.directory.name)

    def tearDown(self):
        gc.collect()
        cupy.cuda.runtime.setDevice(self.previous_device)
        self.directory.cleanup()

    def session(self, gpus=(0, 1)):
        return dbc.Session(gpus=list(gpus), pool_percent_of_total_memory=1)

    def test_residual_predicate_with_plain_and_rle_probes(self):
        # Both replicas see the same candidates, but only GPU 1 has the excluding match for key 1.
        for encoded in (False, True):
            with self.subTest(encoded=encoded):
                session = self.session()
                schema = [("key", dbc.int64()), ("supplier", dbc.int64())]
                probe_schema = [("key", dbc.int64(), dbc.ColumnEncoding(
                    values="rle(linear,plain)" if encoded else "plain")),
                    ("supplier", dbc.int64())]
                session.register_table("left", schema)
                session.register_table("right", probe_schema)
                for name, gpu, keys, suppliers in (
                    ("left", 0, [1, 1, 2, 3], [10, 10, 20, 30]),
                    ("right", 0, [1, 2], [10, 20]),
                    ("right", 1, [1, 3], [11, 30]),
                ):
                    if name == "right":
                        keys = [key for key in keys for _ in range(16)]
                        suppliers = [supplier for supplier in suppliers for _ in range(16)]
                    path = self.root / f"{name}-{gpu}.parquet"
                    pq.write_table(pa.table({"key": pa.array(keys, type=pa.int64()),
                                             "supplier": pa.array(suppliers, type=pa.int64())}), path)
                    session.load_parquet(name, [path], gpus=[gpu], residency="device")
                left = dbc.BroadcastNode(dbc.TableScanNode("left", schema))
                right = dbc.TableScanNode("right", schema)
                join = dbc.AntiJoinNode(
                    left, right, [left.column("key")], [right.column("key")],
                    residual_predicate=left.column("supplier") != right.column("supplier"),
                    build_strategy=dbc.JoinBuildStrategy.BUILD_LEFT, replicated_build=True,
                )
                compiled = session.compile(dbc.ConcatenateNode(dbc.GatherNode(join)))
                for instances in (2, 5):
                    result = compiled.execute(gpus=[0, 1], num_instances=instances, num_threads=3)
                    with cupy.cuda.Device(result.device):
                        actual = result.to_cudf(["key", "supplier"]).to_pandas()
                    self.assertEqual(sorted(actual.itertuples(index=False, name=None)),
                                     [(2, 20), (3, 30)])
                del compiled, result, session
                gc.collect()

    def test_replicated_build_rejects_unsupported_inputs(self):
        session = self.session()
        schema = [("key", dbc.int64())]
        session.register_table("input", schema)
        scan = dbc.TableScanNode("input", schema)
        right = dbc.TableScanNode("input", schema)
        for broadcast, strategy, message in (
            (True, dbc.JoinBuildStrategy.BUILD_RIGHT, "requires build-left"),
            (False, dbc.JoinBuildStrategy.BUILD_LEFT, "immediate broadcast"),
        ):
            with self.subTest(broadcast=broadcast, strategy=strategy):
                left = dbc.BroadcastNode(scan) if broadcast else scan
                join = dbc.AntiJoinNode(left, right, [left.column("key")], [right.column("key")],
                                       build_strategy=strategy, replicated_build=True)
                with self.assertRaisesRegex(NotImplementedError, message):
                    session.compile(dbc.ProjectNode(join, ["key"]))

    def test_q21_plain_and_compressed_match_reference_and_single_gpu(self):
        # More than 100 groups exercise global ordering and the runner's final limit.
        suppliers = [(key, f"Supplier name {key:04d}", 1) for key in range(1, 111)]
        # Name grouping must still combine distinct supplier keys after the delayed lookup.
        suppliers[108] = (109, "Supplier name 0108", 1)
        suppliers.append((999, "Other nation supplier", 2))
        orders = [(key, "F") for key in range(1, 111)]
        # Each qualifying supplier has another supplier that did not deliver late.
        lines = [(key, supplier, late) for key in range(1, 111)
                 for supplier, late in ((key, True), (999, False))]
        orders.extend([(201, "F"), (202, "F"), (203, "F"), (204, "O"), (205, "F")])
        lines.extend([
            (201, 1, True), (201, 999, True),  # Another late supplier excludes this row.
            (202, 2, True), (202, 2, False),  # Same supplier does not satisfy EXISTS.
            (203, 3, True), (203, 3, True), (203, 999, False),  # Count both left rows.
            (204, 4, True), (204, 999, False),  # Order is not finalized.
            (205, 5, False), (205, 999, False),  # Candidate itself must be late.
        ])
        # Repeated rows keep each small partition large enough for the RLE inflation guard.
        lines = [row for row in lines for _ in range(8)]
        lines.sort()
        day = datetime.date(1995, 1, 1)
        datasets = {
            "nation": pa.table({"n_nationkey": pa.array([1, 2], type=pa.int64()),
                                "n_name": ["SAUDI ARABIA", "OTHER"]}),
            "supplier": pa.table({"s_suppkey": pa.array([row[0] for row in suppliers], type=pa.int64()),
                                  "s_name": [row[1] for row in suppliers],
                                  "s_nationkey": pa.array([row[2] for row in suppliers], type=pa.int64())}),
            "orders": pa.table({"o_orderkey": pa.array([row[0] for row in orders], type=pa.int64()),
                                "o_orderstatus": [row[1] for row in orders]}),
            "lineitem": pa.table({"l_orderkey": pa.array([row[0] for row in lines], type=pa.int64()),
                                  "l_suppkey": pa.array([row[1] for row in lines], type=pa.int64()),
                                  "l_commitdate": pa.array([day] * len(lines), type=pa.date32()),
                                  "l_receiptdate": pa.array([day + datetime.timedelta(days=int(row[2]))
                                                             for row in lines], type=pa.date32())}),
        }
        for table_name, table in datasets.items():
            pq.write_table(table, self.root / f"{table_name}.parquet", row_group_size=16)
        names = {key: name for key, name, nation in suppliers if nation == 1}
        statuses = dict(orders)
        counts = Counter()
        for order, supplier, late in lines:
            others = [row for row in lines if row[0] == order and row[1] != supplier]
            if (supplier in names and late and statuses[order] == "F" and others
                    and not any(row[2] for row in others)):
                counts[names[supplier]] += 1
        expected = sorted(counts.items(), key=lambda row: (-row[1], row[0]))[:100]
        self.assertEqual(expected[0], ("Supplier name 0003", 24))
        for compression in ("plain", "compressed"):
            for module, gpus, widths in ((single_q21, [0], [1]),
                                         (multi_q21, [0], [1, 3]),
                                         (multi_q21, [0, 1], [2, 5])):
                with self.subTest(compression=compression, module=module.__name__, gpus=gpus):
                    session = self.session(gpus)
                    query = module.build_query(tpch.QueryBuilder(compression=compression))
                    tpch.prepare_inputs(
                        session, query.inputs, self.root, "device", compression, 16
                    )
                    compiled = session.compile(query.plan)
                    for instances in widths:
                        result = compiled.execute(gpus=gpus, num_instances=instances, num_threads=3)
                        with cupy.cuda.Device(result.device):
                            frame = result.to_cudf(query.output_columns, row_limit=query.limit).to_pandas()
                        self.assertEqual(list(frame.itertuples(index=False, name=None)), expected)
                    del compiled, result, session
                    gc.collect()


if __name__ == "__main__":
    unittest.main()
