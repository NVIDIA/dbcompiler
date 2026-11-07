# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

"""Generate two fact tables and measure hash shuffle -> inner join -> count.

Report the median end-to-end query execution time after warmup. Input generation,
loading, compilation, and result validation are outside the timed region.

Run from the repository root in the dbcompiler environment:
    python benchmark/fact_fact_join_benchmark.py --gpus 0 1 --csv /tmp/fact_fact.csv

With --cluster, every rank that scripts/launch_cluster.py started runs the same command. Each rank
loads every world_size-th chunk of the generated tables, and rank 0 validates the result.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import statistics
import tempfile
import time

import cupy
import dbcompiler as dbc


def shuffled_scan(name, schema):
    scan = dbc.TableScanNode(name, schema)
    return dbc.ShuffleNode(scan, dbc.HashPartitioner([scan.column(schema[0][0])]))


def global_count(input_plan):
    local = dbc.AggregationNode(input_plan, aggregates=[dbc.count().alias("row_count")])
    gathered = dbc.GatherNode(local)
    return dbc.AggregationNode(
        gathered, aggregates=[dbc.sum(gathered.column("row_count")).alias("row_count")]
    )


def load_input(session, name, rows, distinct_keys, args, directory, rank, world_size):
    """Stage generated chunks through Parquet because the catalog exposes a Parquet loader.

    In a cluster, each rank loads every world_size-th chunk, so the ranks hold the table between
    them exactly once.
    """
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    schema = [(f"{name}_key", dbc.int64())] + [
        (f"{name}_payload_{column}", dbc.int64()) for column in range(1, args.columns)
    ]
    print(f"Loading {name}: {rows} rows, {args.columns} columns, GPUs {session.gpus}", flush=True)
    session.register_table(name, schema)
    random = np.random.default_rng(args.seed)
    matched_rows = rows * args.match_percent // 100
    for chunk_idx, begin in enumerate(range(0, rows, args.chunk_rows)):
        end = min(begin + args.chunk_rows, rows)
        row_ids = np.arange(begin, end, dtype=np.int64)
        if name == "build":
            keys = row_ids % distinct_keys
        else:
            keys = random.integers(0, distinct_keys, size=end - begin, dtype=np.int64)
            keys[row_ids >= matched_rows] += distinct_keys
        # Skip only after drawing the keys, so every rank draws the same random sequence.
        if chunk_idx % world_size != rank:
            continue
        data = {schema[0][0]: keys}
        data.update({column: row_ids + column_idx
                     for column_idx, (column, _) in enumerate(schema[1:], 1)})
        path = directory / f"{name}.parquet"
        pq.write_table(pa.table(data), path, compression=None, use_dictionary=False,
                       row_group_size=args.chunk_rows)
        session.load_parquet(name, [path], soft_row_limit=args.chunk_rows, gpus=session.gpus)
        path.unlink()
    return schema


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-rows", type=positive_int, default=10_000_000)
    parser.add_argument("--probe-rows", type=positive_int, default=10_000_000)
    parser.add_argument("--fanout", type=positive_int, default=4)
    parser.add_argument("--columns", type=positive_int, default=4, help="INT64 columns per side, including key")
    parser.add_argument("--chunk-rows", type=positive_int, default=5_000_000)
    parser.add_argument("--match-percent", type=int, choices=range(101), default=100, metavar="0..100")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gpus", type=int, nargs="+", default=[0],
                        help="GPUs of this host; a cluster rank takes --gpus-per-rank of them")
    parser.add_argument("--instances", type=positive_int,
                        help="parallel instances across all ranks (default: total GPU count)")
    parser.add_argument("--threads", type=positive_int,
                        help="worker threads of this rank (default: its GPU count)")
    parser.add_argument("--partitions", type=positive_int, nargs="+", default=[2, 4, 8, 16])
    parser.add_argument("--exchange-delivery", choices=("borrow", "copy"),
                        help="force borrow or copy for every GPU pair (default: by link)")
    parser.add_argument("--exchange-layout", choices=("preserve", "dense"),
                        help="compiled broadcast and gather shape (default: dense when copying)")
    parser.add_argument("--pool-percent", type=positive_int, default=90,
                        help="share of GPU memory for the pool; ranks sharing a GPU need less")
    parser.add_argument("--cluster", action="store_true",
                        help="run across the ranks that scripts/launch_cluster.py started")
    parser.add_argument("--nixl-backends", nargs="+", default=["UCX"],
                        help="NIXL backends every rank initializes (default: UCX)")
    parser.add_argument("--gpus-per-rank", type=positive_int,
                        help="GPUs each rank takes from --gpus (default: all)")
    parser.add_argument("--warmup", type=positive_int, default=3)
    parser.add_argument("--runs", type=positive_int, default=10)
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    if args.build_rows % args.fanout:
        parser.error("--build-rows must be divisible by --fanout")
    if max(args.partitions) > 65536:
        parser.error("packed shuffle metadata supports at most 65536 partitions")
    if len(set(args.gpus)) != len(args.gpus) or min(args.gpus) < 0:
        parser.error("--gpus must be distinct nonnegative device IDs")
    if args.gpus_per_rank is not None and not args.cluster:
        parser.error("--gpus-per-rank applies only with --cluster")

    cluster = None
    if args.cluster:
        cluster = dbc.Cluster.from_environment(nixl_backends=args.nixl_backends)
    rank = cluster.rank if cluster else 0
    world_size = cluster.world_size if cluster else 1
    gpus = cluster.select_gpus(args.gpus, args.gpus_per_rank) if cluster else args.gpus
    instances = args.instances or len(gpus) * world_size
    threads = args.threads or len(gpus)
    if instances < len(gpus) * world_size or threads < len(gpus):
        parser.error("instances and threads must be at least the GPU count")

    # A cluster registers each GPU's pool for network reads once, which needs an RMM pool.
    pool_kind = dbc.DevicePoolKind.RMM if cluster else dbc.DevicePoolKind.CUDA_ASYNC
    session = dbc.Session(args.pool_percent, device_cache_percent_of_pool=0, pool_kind=pool_kind,
                          gpus=gpus, cluster=cluster)
    with tempfile.TemporaryDirectory(prefix="fact-fact-") as directory:
        build_schema = load_input(session, "build", args.build_rows,
                                  args.build_rows // args.fanout, args, Path(directory),
                                  rank, world_size)
        probe_schema = load_input(session, "probe", args.probe_rows,
                                  args.build_rows // args.fanout, args, Path(directory),
                                  rank, world_size)
    expected_join_rows = (args.probe_rows * args.match_percent // 100) * args.fanout
    probe = shuffled_scan("probe", probe_schema)
    build = shuffled_scan("build", build_schema)
    joined = dbc.InnerJoinNode(probe, build, [probe.column("probe_key")],
                               [build.column("build_key")])
    exchange_layout = args.exchange_layout
    if exchange_layout is None and args.exchange_delivery == "copy":
        exchange_layout = "dense"
    plan = session.compile(global_count(joined), exchange_layout=exchange_layout)
    print(json.dumps({**vars(args), "rank": rank, "world_size": world_size, "rank_gpus": gpus,
                      "instances": instances, "threads": threads}, default=str), flush=True)
    records = []
    for partitions in args.partitions:
        options = dict(gpus=None if cluster else gpus, num_instances=instances,
                       num_threads=threads, num_hash_partitions=partitions,
                       exchange_delivery=args.exchange_delivery)
        for _ in range(args.warmup):
            result = plan.execute(**options)
        elapsed = []
        for _ in range(args.runs):
            started = time.perf_counter()
            result = plan.execute(**options)
            elapsed.append((time.perf_counter() - started) * 1000)
        record = dict(partitions=partitions, gpus=" ".join(map(str, gpus)), rank=rank,
                      world_size=world_size, instances=instances, threads=threads,
                      exchange_delivery=args.exchange_delivery or "default",
                      exchange_layout=plan.exchange_layout,
                      build_rows=args.build_rows,
                      probe_rows=args.probe_rows, columns=args.columns, fanout=args.fanout,
                      match_percent=args.match_percent, chunk_rows=args.chunk_rows,
                      seed=args.seed, warmup=args.warmup, runs=args.runs,
                      e2e_median_ms=statistics.median(elapsed))
        if rank == 0:
            with cupy.cuda.Device(result.device):
                actual_rows = int(result.to_cudf(["row_count"])["row_count"].iloc[0])
            if actual_rows != expected_join_rows:
                raise RuntimeError(f"expected {expected_join_rows} rows, got {actual_rows}")
            record.update(result_count=actual_rows, validation="passed")
        records.append(record)
        print(json.dumps(record), flush=True)
    if args.csv and rank == 0:
        with args.csv.open("w", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=records[0])
            writer.writeheader()
            writer.writerows(records)


if __name__ == "__main__":
    main()
