# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Multi-node sessions: the Cluster object, and queries that two processes on one GPU run together.

The two-process cases need the native extension built with DBCOMPILER_ENABLE_NIXL=ON. Each case
starts this file twice as a rank, and the ranks read each other's memory through NIXL over UCX.

Run with: python -m unittest discover -s python/tests -v
"""

from __future__ import annotations

from collections import Counter
import json
import os
from pathlib import Path
import random
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

import cupy
import dbcompiler as dbc
import dbcompiler._native
import pyarrow as pa
import pyarrow.parquet as pq

launcher_variables = ("RANK", "WORLD_SIZE", "LOCAL_RANK", "MASTER_ADDR", "MASTER_PORT",
                      "DBCOMPILER_JOB_TOKEN")


class ClusterTest(unittest.TestCase):
    def test_reads_the_launcher_variables(self):
        saved = {name: os.environ.get(name) for name in launcher_variables}
        try:
            os.environ.update({"RANK": "1", "WORLD_SIZE": "3", "LOCAL_RANK": "1",
                               "MASTER_ADDR": "node-a", "MASTER_PORT": "29500",
                               "DBCOMPILER_JOB_TOKEN": "token"})
            cluster = dbc.Cluster.from_environment(nixl_backends=["LIBFABRIC", "UCX"])
            self.assertEqual((cluster.rank, cluster.world_size, cluster.local_rank), (1, 3, 1))
            self.assertEqual(cluster.transport, "vmm")
            self.assertEqual(cluster.nixl_backends, ["LIBFABRIC", "UCX"])
            del os.environ["MASTER_PORT"]
            with self.assertRaises(RuntimeError):
                dbc.Cluster.from_environment()
        finally:
            for name, value in saved.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value

    def test_ranks_sharing_a_host_split_its_gpus_by_local_rank(self):
        def cluster(local_rank):
            return dbc.Cluster(local_rank, 4, "localhost", 29500, "token", local_rank=local_rank)

        self.assertEqual(cluster(0).select_gpus([0, 1]), [0, 1])
        self.assertEqual([cluster(rank).select_gpus([0, 1], 1) for rank in range(2)], [[0], [1]])
        self.assertEqual(cluster(1).select_gpus([0], 1), [0])
        self.assertEqual(cluster(3).select_gpus([4, 5, 6, 7], 2), [6, 7])
        with self.assertRaises(ValueError):
            cluster(0).select_gpus([0, 1], 3)
        with self.assertRaises(ValueError):
            cluster(0).select_gpus([0, 0], 1)
        with self.assertRaises(ValueError):
            dbc.Cluster(0, 2, "localhost", 29500, "token", transport="nixl", nixl_backends=[])

    def test_join_request_forwards_transport(self):
        for options, backends, expected in (
            ({}, [], "vmm"),
            ({"transport": "nixl"}, ["UCX"], "nixl"),
        ):
            with self.subTest(transport=expected):
                cluster = dbc.Cluster(0, 2, "localhost", 29500, "token",
                                      nixl_backends=backends, **options)
                self.assertEqual(cluster.transport, expected)
                with mock.patch.object(dbcompiler._native, "ClusterJoinRequest",
                                       wraps=dbcompiler._native.ClusterJoinRequest) as constructor:
                    cluster._join_request()
                constructor.assert_called_once_with(mock.ANY, backends, None, expected)

    def test_rejects_unknown_transport(self):
        with self.assertRaises(ValueError):
            dbc.Cluster(0, 2, "localhost", 29500, "token", transport="unknown")

    def test_a_cluster_of_one_runs_like_a_plain_session(self):
        session = dbc.Session(5, 0, pool_kind=dbc.DevicePoolKind.RMM,
                              cluster=dbc.Cluster(0, 1, "localhost", 29500, "token"))
        session.barrier()
        schema = [("value", dbc.int32())]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "values.parquet"
            pq.write_table(pa.table({"value": pa.array([3, 1, 2], type=pa.int32())}), path)
            session.load_parquet("values", [path], schema=schema)
        query = session.compile(dbc.SortNode(dbc.TableScanNode("values", schema), ["value"]))
        result = query.execute(gpus=[0])
        with cupy.cuda.Device(result.device):
            values = result.to_cudf(["value"])["value"].to_arrow().to_pylist()
        self.assertEqual(values, [1, 2, 3])

    def test_barrier_without_a_cluster_returns(self):
        session = dbc.Session(5, 0, pool_kind=dbc.DevicePoolKind.RMM)
        session.barrier()


# --------------------------------------------------------------------------------------------
# Two ranks in separate processes.

def unused_port():
    for _ in range(100):
        port = random.randint(20000, 29999)
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            try:
                probe.bind(("", port))
            except OSError:
                continue
            return port
    raise RuntimeError("no unused port")


mixed_schema = [("key", dbc.int64()), ("flag", dbc.int32()), ("name", dbc.string())]


def mixed_rows(rank):
    return [(rank * 100_000 + row_idx * 7, row_idx % 5,
             f"row-{rank}-{row_idx}-with-a-long-suffix") for row_idx in range(400)]


def gathered_result(input_plan):
    """End a plan by sending its rows to instance 0 and returning them as one table."""
    return dbc.ConcatenateNode(dbc.GatherNode(input_plan))


def plan_for(scenario):
    if scenario == "gather":
        return gathered_result(dbc.TableScanNode("mixed", mixed_schema))
    if scenario == "shuffle":
        scan = dbc.TableScanNode("mixed", mixed_schema)
        return gathered_result(dbc.ShuffleNode(scan, dbc.HashPartitioner([scan.column("key")])))
    if scenario == "broadcast":
        return gathered_result(dbc.BroadcastNode(dbc.TableScanNode("mixed", mixed_schema)))
    raise ValueError(scenario)


def run_compile_failure(cluster, session, directory):
    """Rank 1 fails to compile and stays alive, and rank 0 must learn why instead of waiting."""
    done = Path(directory) / "done"
    plan = plan_for("gather")
    if cluster.rank == 1:
        try:
            session.compile(dbc.TableScanNode("missing", mixed_schema))
        except RuntimeError:
            pass
        deadline = time.monotonic() + 120
        while not done.exists() and time.monotonic() < deadline:
            time.sleep(0.1)
        return
    query = session.compile(plan)
    started = time.monotonic()
    report = {}
    try:
        query.execute()
    except RuntimeError as error:
        report["error"] = str(error)
    report["seconds"] = time.monotonic() - started
    (Path(directory) / "report.json").write_text(json.dumps(report))
    done.touch()


def check_session_barrier(cluster, session, directory):
    """Keep rank 0 waiting while a Python thread releases rank 1 to join the barrier."""
    ready = Path(directory) / "rank0_ready"
    finished = Path(directory) / "rank0_finished"
    if cluster.rank == 0:
        def release_peer():
            time.sleep(0.25)
            ready.touch()

        # The thread must still be able to acquire the GIL while the main thread waits.
        release_thread = threading.Thread(target=release_peer, daemon=True)
        release_thread.start()
        session.barrier()
        finished.touch()
        release_thread.join(timeout=10)
        assert not release_thread.is_alive(), "barrier did not release the GIL"
    else:
        deadline = time.monotonic() + 10
        while not ready.exists():
            assert time.monotonic() < deadline, "rank 0 did not release the waiting Python thread"
            time.sleep(0.01)
        assert not finished.exists(), "barrier returned before rank 1 entered it"
        session.barrier()
    session.barrier()
    assert finished.exists(), "rank 0 did not finish the first barrier"


def run_rank(scenario, directory):
    """One rank of a two-process case. Rank 0 writes what it checked into ``directory``."""
    cluster = dbc.Cluster.from_environment(transport="nixl", barrier_timeout=60)
    session = dbc.Session(20, 0, pool_kind=dbc.DevicePoolKind.RMM, gpus=[0], num_threads=4,
                          cluster=cluster)
    if scenario == "barrier":
        check_session_barrier(cluster, session, directory)
        scenario = "gather"
    path = Path(directory) / f"rank{cluster.rank}.parquet"
    rows = mixed_rows(cluster.rank)
    pq.write_table(pa.table({
        "key": pa.array([row[0] for row in rows], type=pa.int64()),
        "flag": pa.array([row[1] for row in rows], type=pa.int32()),
        "name": pa.array([row[2] for row in rows], type=pa.string()),
    }), path, row_group_size=100)
    session.load_parquet("mixed", [path], schema=mixed_schema, soft_row_limit=100)
    if scenario == "compile_failure":
        run_compile_failure(cluster, session, directory)
        return
    query = session.compile(plan_for(scenario))
    report = {}
    instances = 4
    for _ in range(2):
        result = query.execute(num_instances=instances)
        if cluster.rank != 0:
            assert result is None, "only rank 0 receives a result"
            continue
        with cupy.cuda.Device(result.device):
            frame = result.to_cudf(["key", "flag", "name"]).to_pandas()
        report["rows"] = sorted(map(list, zip(frame["key"].tolist(), frame["flag"].tolist(),
                                              frame["name"].tolist())))
    # A rejected call fails the whole cluster, so it comes after the runs, and later runs on the
    # failed cluster raise instead of waiting.
    try:
        query.execute(gpus=[0])
    except RuntimeError as error:
        report["gpus_rejected"] = "gpu and gpus must be None" in str(error)
    try:
        query.execute()
    except RuntimeError as error:
        report["failed_cluster_rejected"] = "must be joined again" in str(error)
    if cluster.rank == 0:
        (Path(directory) / "report.json").write_text(json.dumps(report))


class TwoRankTest(unittest.TestCase):
    def setUp(self):
        if not dbcompiler._native.nixl_enabled:
            self.skipTest("Requires a build with DBCOMPILER_ENABLE_NIXL=ON")
        if cupy.cuda.runtime.getDeviceCount() < 1:
            self.skipTest("Requires a GPU")
        self.directory = tempfile.TemporaryDirectory(prefix="dbcompiler-cluster-")

    def tearDown(self):
        self.directory.cleanup()

    def run_ranks(self, scenario):
        port = str(unused_port())
        token = f"{random.getrandbits(64):x}"
        ranks = []
        for rank in (1, 0):
            environment = dict(os.environ, RANK=str(rank), WORLD_SIZE="2", LOCAL_RANK=str(rank),
                               MASTER_ADDR="localhost", MASTER_PORT=port,
                               DBCOMPILER_JOB_TOKEN=token,
                               DBCOMPILER_HOST_POOL_BYTES="1073741824")
            ranks.append(subprocess.Popen(
                [sys.executable, __file__, scenario, self.directory.name], env=environment))
        for process in ranks:
            self.assertEqual(process.wait(timeout=300), 0)
        return json.loads((Path(self.directory.name) / "report.json").read_text())

    def expected_rows(self, copies=1):
        rows = [list(row) for rank in (0, 1) for row in mixed_rows(rank)] * copies
        return sorted(rows)

    def test_gather_returns_every_ranks_rows_on_rank_zero(self):
        report = self.run_ranks("gather")
        self.assertTrue(report["gpus_rejected"])
        self.assertTrue(report["failed_cluster_rejected"])
        self.assertEqual(report["rows"], self.expected_rows())

    def test_barrier_waits_for_all_ranks_before_running_a_query(self):
        report = self.run_ranks("barrier")
        self.assertEqual(report["rows"], self.expected_rows())

    def test_hash_shuffle_moves_rows_and_strings_between_ranks(self):
        self.assertEqual(self.run_ranks("shuffle")["rows"], self.expected_rows())

    def test_a_rank_that_fails_to_compile_fails_the_others(self):
        report = self.run_ranks("compile_failure")
        self.assertIn("not registered", report["error"])
        self.assertLess(report["seconds"], 30, "rank 0 waited for its barrier timeout")

    def test_broadcast_reaches_every_instance_of_both_ranks(self):
        rows = self.run_ranks("broadcast")["rows"]
        self.assertEqual(Counter(map(tuple, rows)),
                         Counter(map(tuple, self.expected_rows(copies=4))))


if __name__ == "__main__":
    if len(sys.argv) == 3:
        run_rank(sys.argv[1], sys.argv[2])
    else:
        unittest.main()
