# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Benchmark repeated TPC-H rounds over host-resident compressed input or file-backed input.

The workload loads compressed input into host memory, maintains dictionaries, compiles each query
once, and runs four rounds of all 22 queries in numeric order by default. ``--queries 6 1`` selects
queries to run in the supplied order, once each per round, and loads only the tables and columns
they require. Scans read host memory directly through zero-copy on every round, or share one device
input cache with ``--input-location cache``. Timed results are released without conversion or
reference validation unless ``--reference-dir`` names a directory of ``q<NN>.parquet`` results.

``--input-location file`` instead leaves the data in files converted by ``parquet_writer`` and
streams them during execution. File-backed scans deliver dense columns, so this mode runs the plain
plans. All queries share one I/O cache per CPU NUMA node, which keeps the column chunks they read in
pinned host memory. Round 1 therefore reads each chunk from its file once, and later rounds read no
files as long as the cache budget, ``DBCOMPILER_IO_CACHE_BYTES`` per node, holds every chunk the
workload reads. Each query's line reports the I/O cache's hits, misses, and evictions, summed over
the nodes, and the summary warns when a later round read files again. The summary also reports each
node's cache when the selected GPUs are near several nodes.

Round 1 of a file-backed run also pays for growing the pinned pool behind the I/O cache. The run
creates the pool right after it registers the tables, so ``load_ms`` covers its initial size, but
every later growth step populates and pins new memory inside a timed query.
``--staging-pool-bytes`` sets the initial size of each node's pool. Give it at least the bytes the
node's cache will hold to keep that cost out of round 1. ``staging_pool_bytes`` in each query's
line is the pools' total size after the query, so an increase shows which queries paid for growth.

With ``--reference-dir``, every result of every round is converted to pandas and compared with its
reference right after it executes, in the NVTX range ``Verify TPC-H Q<n>``. ``exec_ms`` excludes
this work, but it runs between the timed executions and can skew their timings, so the run prints
a warning before the first round. Mismatches do not stop the run: the summary lists every failed
execution, and the script exits with status 1.

The single-gpu plans run on one GPU by default. ``--plan multi-gpu --gpus 0 1`` instead runs every
query cooperatively on both GPUs with the plans in ``multi_gpu/``. Loading rotates host partitions
over the selected GPUs' nearby CPU NUMA nodes, each GPU scans the partitions near it, and each
result is gathered on the first GPU. Cache counters are summed over the selected GPUs, and the
summary also reports each GPU's cache when more than one is selected.

The timed rounds are wrapped in the NVTX range ``TPC-H power run`` in the ``DBCompiler`` domain,
each round in ``TPC-H power run round``, and each execution in ``Run TPC-H Q<n>`` as in
``tpch.py``. Limit an Nsight Systems collection to the rounds with
``nsys profile --capture-range=nvtx --nvtx-capture='TPC-H power run@DBCompiler' ...``.

Usage:
    python queries/tpch_power_run.py <dataset_dir> --scale-factor <SF> [options]
    python queries/tpch_power_run.py <dataset_dir> --scale-factor <SF> --queries 6 1
    python queries/tpch_power_run.py <dataset_dir> --scale-factor <SF> --plan multi-gpu --gpus 0 1
    python queries/tpch_power_run.py <dataset_dir> --scale-factor <SF> --reference-dir <dir>
    python queries/tpch_power_run.py <converted_dir> --scale-factor <SF> --input-location file \\
        --num-threads 8
"""

from __future__ import annotations

import argparse
import os
import pathlib
import time
from collections.abc import Mapping, Sequence

import dbcompiler as dbc
import nvtx
import tpch


default_query_numbers = tuple(range(1, 23))
default_num_rounds = 4
supported_input_locations = ("host", "cache", "file")
default_input_location = "host"
cache_counter_names = ("hits", "misses", "evictions", "fallbacks")
cache_gauge_names = ("resident_bytes", "num_entries")
io_cache_counter_names = ("hits", "misses", "evictions")
io_cache_gauge_names = ("resident_bytes", "num_entries")
byte_count_suffix_shifts = {"k": 10, "m": 20, "g": 30}
nvtx_domain = "DBCompiler"
power_run_range_name = "TPC-H power run"
round_range_name = "TPC-H power run round"


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def _positive_float(text: str) -> float:
    value = float(text)
    if not value > 0:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def _cache_percent(text: str) -> int:
    value = int(text)
    if value < 1 or value > 100:
        raise argparse.ArgumentTypeError("must be between 1 and 100")
    return value


def _byte_count(text: str) -> int:
    """Parse a byte count with an optional binary K, M, or G suffix, such as ``96G``.

    This is the format of ``DBCOMPILER_IO_CACHE_BYTES``, so the pool size and the cache budget it
    has to hold can be written the same way.
    """
    shift = byte_count_suffix_shifts.get(text[-1:].lower(), 0)
    digits = text[:-1] if shift else text
    if not (digits.isascii() and digits.isdecimal()):
        raise argparse.ArgumentTypeError(
            "must be a byte count with an optional K, M, or G suffix, such as 96G"
        )
    value = int(digits) << shift
    if value < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def parse_cmd_arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "dataset_dir", type=pathlib.Path, help="Directory of standard TPC-H Parquet files"
    )
    parser.add_argument(
        "--queries",
        type=int,
        nargs="+",
        choices=default_query_numbers,
        default=default_query_numbers,
        metavar="QUERY",
        help=(
            "TPC-H queries to run in the supplied order (default: all 22); duplicates run once. "
            "Only their required tables and columns are loaded"
        ),
    )
    parser.add_argument(
        "--reference-dir",
        type=pathlib.Path,
        default=None,
        help=(
            "Directory of reference results named q<NN>.parquet. When given, every result is "
            "compared with its reference between timed executions, which can skew timings "
            "(default: no verification)"
        ),
    )
    parser.add_argument(
        "--num-rounds",
        type=_positive_int,
        default=default_num_rounds,
        help="Number of complete query-sequence executions (default: 4)",
    )
    tpch.add_execution_arguments(parser)
    tpch.add_cluster_arguments(parser)
    parser.add_argument(
        "--scan-chunk-rows",
        dest="soft_row_limit",
        type=_positive_int,
        default=tpch.default_soft_row_limit,
        help=(
            "Soft upper bound on rows per host-resident catalog partition "
            "(default: 200000000)"
        ),
    )
    parser.add_argument(
        "--scale-factor",
        type=_positive_float,
        required=True,
        help=(
            "TPC-H scale factor used for the Q11 FRACTION "
            "substitution parameter of 0.0001 / SF"
        ),
    )
    parser.add_argument(
        "--input-location",
        choices=supported_input_locations,
        default=default_input_location,
        help=(
            "Where scans read their input: 'host' reads loaded host memory through zero-copy "
            "without caching, 'cache' copies projected columns of the loaded input into the "
            "device input cache, and 'file' streams files converted by parquet_writer through "
            "the I/O cache (default: host)"
        ),
    )
    parser.add_argument(
        "--device-cache-percent-of-pool",
        type=_cache_percent,
        default=tpch.default_device_cache_percent_of_pool,
        help=(
            "Share of the device pool available to the input cache; only used with "
            "--input-location cache (default: 80)"
        ),
    )
    parser.add_argument("--exchange-layout", choices=("dense", "preserve"))
    parser.add_argument(
        "--staging-pool-bytes",
        type=_byte_count,
        default=None,
        metavar="BYTES",
        help=(
            "Initial size of the pinned pool behind the I/O cache on each CPU NUMA node, as a "
            "byte count with an optional binary K, M, or G suffix such as 96G. The pool is "
            "created during loading and grows inside timed queries when the cached chunks "
            "outgrow it; only used with --input-location file (default: the smaller of 8G and "
            "10%% of the node's RAM)"
        ),
    )
    return parser.parse_args(argv)


def _build_queries(
    plan: str,
    compression: str,
    enable_device_cache: bool,
    scale_factor: float,
    query_numbers: Sequence[int],
    multi_node: bool = False,
) -> dict[int, tpch.Query]:
    if not query_numbers:
        raise ValueError("at least one query must be selected")
    query_numbers = tuple(dict.fromkeys(query_numbers))
    factories = tpch.registered_query_factories(plan)
    missing_queries = [
        query_number
        for query_number in query_numbers
        if query_number not in factories
    ]
    if missing_queries:
        raise RuntimeError(
            f"TPC-H workload has no {plan} factories for queries {missing_queries}"
        )
    return {
        query_number: factories[query_number](
            tpch.make_query_builder(
                query_number,
                compression=compression,
                enable_device_cache=enable_device_cache,
                scale_factor=scale_factor,
                multi_node=multi_node,
            )
        )
        for query_number in query_numbers
    }


def _merge_query_inputs(queries: dict[int, tpch.Query]) -> tuple[tpch.QueryInput, ...]:
    """Merge the table inputs required by all queries."""
    merged_columns: dict[str, list[tuple[str, tpch.TableColumn]]] = {}
    column_lookups: dict[str, dict[str, tpch.TableColumn]] = {}
    for query in queries.values():
        for query_input in query.inputs:
            table_columns = merged_columns.setdefault(query_input.table_name, [])
            column_lookup = column_lookups.setdefault(query_input.table_name, {})
            for column_name, column in query_input.columns:
                existing = column_lookup.get(column_name)
                if existing is not None:
                    if existing != column:
                        raise ValueError(
                            f"TPC-H workload requests conflicting schemas for "
                            f"{query_input.table_name}.{column_name}"
                        )
                    continue
                column_lookup[column_name] = column
                table_columns.append((column_name, column))
    return tuple(
        tpch.QueryInput(table_name, tuple(columns))
        for table_name, columns in merged_columns.items()
    )


def _prepare_inputs(
    session: dbc.Session,
    inputs: tuple[tpch.QueryInput, ...],
    dataset_dir: pathlib.Path,
    input_location: str,
    compression: str,
    soft_row_limit: int,
) -> float:
    """Make every input table scannable and return how long that took, in milliseconds.

    Host and cache input load each table into host memory on every GPU of the session, because
    scans claim only host partitions near their GPU. File input registers each table's files
    instead and reads no data. It then creates the pinned I/O pools at their initial size, which
    the first timed query would otherwise pay for.
    """
    prepare_start = time.perf_counter()
    for query_input in inputs:
        table_start = time.perf_counter()
        if input_location != "file":
            print(
                f"loading table={query_input.table_name} columns={len(query_input.columns)}",
                flush=True,
            )
        tpch.prepare_inputs(
            session, (query_input,), dataset_dir, input_location, compression, soft_row_limit
        )
        if input_location == "file":
            register_ms = 1e3 * (time.perf_counter() - table_start)
            print(
                f"registered table={query_input.table_name} "
                f"columns={len(query_input.columns)} register_ms={register_ms:.3f}",
                flush=True,
            )
    if input_location == "file":
        pool_start = time.perf_counter()
        session.create_staging_pools()
        create_ms = 1e3 * (time.perf_counter() - pool_start)
        pool_bytes = _total_io_cache_stats(session)["staging_pool_bytes"]
        print(f"created staging_pool_bytes={pool_bytes} create_ms={create_ms:.3f}", flush=True)
    return 1e3 * (time.perf_counter() - prepare_start)


def _compile_queries(
    session: dbc.Session, queries: dict[int, tpch.Query], exchange_layout: str | None
) -> tuple[dict[int, dbc.CompiledQuery], dict[int, float]]:
    compiled_queries: dict[int, dbc.CompiledQuery] = {}
    jit_ms: dict[int, float] = {}
    for query_number, query in queries.items():
        compile_start = time.perf_counter()
        compiled = session.compile(query.plan, exchange_layout=exchange_layout)
        jit_ms[query_number] = 1e3 * (time.perf_counter() - compile_start)
        compiled_queries[query_number] = compiled
        print(
            f"compiled query={query_number:02d} jit_ms={jit_ms[query_number]:.3f} "
            f"exchange_layout={compiled.exchange_layout}",
            flush=True,
        )
    return compiled_queries, jit_ms


def _total_cache_stats(session: dbc.Session) -> dict[str, int]:
    """Sum the input-cache counters and occupancy of every GPU in the session."""
    totals: dict[str, int] = {}
    for gpu in session.gpus:
        for name, value in session.cache_stats(gpu=gpu).items():
            totals[name] = totals.get(name, 0) + value
    return totals


def _io_cache_is_disabled() -> bool:
    """Whether ``DBCOMPILER_IO_CACHE`` turns the I/O cache off, by the rule the runtime applies."""
    return os.environ.get("DBCOMPILER_IO_CACHE", "").startswith("0")


def _total_io_cache_stats(session: dbc.Session) -> dict[str, int]:
    """Sum the I/O cache counters, occupancy, and pinned pool size of every CPU NUMA node."""
    totals = dict.fromkeys(
        (*io_cache_counter_names, *io_cache_gauge_names, "staging_pool_bytes"), 0
    )
    for node_stats in session.io_cache_stats():
        for name in totals:
            totals[name] += node_stats[name]
    return totals


def _cache_fields(
    label: str,
    before: dict[str, int],
    after: dict[str, int],
    counter_names: Sequence[str],
    gauge_names: Sequence[str],
) -> str:
    """Format how a cache's counters changed over one query, then its occupancy afterwards."""
    fields = [f"{label}_{name}_delta={after[name] - before[name]}" for name in counter_names]
    fields += [f"{label}_{name}={after[name]}" for name in gauge_names]
    return " ".join(fields)


class _DeviceCacheReport:
    """Reports the device input cache, which the scans of host and cache input use."""

    label = "cache"

    def read(self, session: dbc.Session) -> dict[str, int]:
        return _total_cache_stats(session)

    def after_query(
        self, round_number: int, query_number: int, before: dict[str, int], after: dict[str, int]
    ) -> str:
        """Return the cache fields of one execution's line."""
        return _cache_fields(self.label, before, after, cache_counter_names, cache_gauge_names)

    def print_summary(self, session: dbc.Session) -> None:
        print(f"cache_stats={_total_cache_stats(session)}")
        if len(session.gpus) > 1:
            for gpu in session.gpus:
                print(f"gpu={gpu} cache_stats={session.cache_stats(gpu=gpu)}")


class _IOCacheReport:
    """Reports the I/O cache and the pinned pool behind it, which the scans of file input use.

    Every round runs the same queries, so a round after the first finds each chunk it needs in the
    cache unless the budget forced the chunk out in between. The report records the executions
    after round 1 that read files, and the summary names them.
    """

    label = "io_cache"

    def __init__(self):
        self.late_file_reads: list[tuple[int, int]] = []

    def read(self, session: dbc.Session) -> dict[str, int]:
        return _total_io_cache_stats(session)

    def after_query(
        self, round_number: int, query_number: int, before: dict[str, int], after: dict[str, int]
    ) -> str:
        """Record whether one execution read files and return the cache fields of its line."""
        if round_number > 1 and after["misses"] > before["misses"]:
            self.late_file_reads.append((round_number, query_number))
        cache_fields = _cache_fields(
            self.label, before, after, io_cache_counter_names, io_cache_gauge_names
        )
        return f"{cache_fields} staging_pool_bytes={after['staging_pool_bytes']}"

    def print_summary(self, session: dbc.Session) -> None:
        totals = _total_io_cache_stats(session)
        print(f"io_cache_stats={totals}")
        node_stats = session.io_cache_stats()
        if len(node_stats) > 1:
            for stats in node_stats:
                print(f"numa_node={stats['numa_node']} io_cache_stats={stats}")
        if _io_cache_is_disabled():
            print(
                "note: the I/O cache is disabled (DBCOMPILER_IO_CACHE=0), so every execution "
                "read its input from files"
            )
        elif totals["hits"] + totals["misses"] == 0:
            print("note: no execution requested a column chunk from the I/O cache")
        elif self.late_file_reads:
            late_executions = ",".join(
                f"round{round_number}:Q{query_number}"
                for round_number, query_number in self.late_file_reads
            )
            print(
                f"warning: {len(self.late_file_reads)} executions after round 1 read column "
                f"chunks from files again ({late_executions}). The I/O cache evicted those "
                "chunks to stay within its budget. Raise DBCOMPILER_IO_CACHE_BYTES to keep the "
                "whole workload in memory"
            )


class _ReferenceVerifier:
    """Compares each result with its query's reference and records the executions that differ.

    Construction checks that every reference exists, so a missing file fails before loading.
    ``tpch.compare_to_reference`` prints the first mismatching cells of a result as it finds them.
    """

    def __init__(
        self,
        queries: dict[int, tpch.Query],
        reference_dir: pathlib.Path,
    ):
        reference_paths = {
            query_number: tpch.reference_file(reference_dir, query_number)
            for query_number in queries
        }
        missing_names = [path.name for path in reference_paths.values() if not path.is_file()]
        if missing_names:
            raise FileNotFoundError(
                f"TPC-H reference results are missing from {reference_dir}: "
                + ", ".join(missing_names)
            )
        self._queries = queries
        self._reference_paths = reference_paths
        self.num_verified = 0
        self.failed_executions: list[tuple[int, int]] = []

    def verify(self, round_number: int, query_number: int, result: dbc.Table) -> int:
        """Compare one result with its reference and return the number of mismatches."""
        dataframe = tpch.result_to_pandas(result, self._queries[query_number])
        num_mismatches = tpch.compare_to_reference(
            dataframe,
            self._reference_paths[query_number],
            sort_key_indices=self._queries[query_number].sort_key_indices,
            limit=self._queries[query_number].limit,
        )
        self.num_verified += 1
        if num_mismatches:
            self.failed_executions.append((round_number, query_number))
        return num_mismatches


def _run_round(
    session: dbc.Session,
    compiled_queries: dict[int, dbc.CompiledQuery],
    round_number: int,
    execute_options: Mapping[str, object],
    query_samples: dict[int, list[float]],
    verifier: _ReferenceVerifier | None,
    cache_report: _DeviceCacheReport | _IOCacheReport,
) -> float:
    """Execute every workload query once, append the samples, and return the round's total.

    With a verifier, each result is compared with its reference after its time is recorded.
    """
    round_exec_ms = 0.0
    for query_number, compiled in compiled_queries.items():
        cache_before = cache_report.read(session)
        if session.cluster is not None:
            # Other ranks may still be verifying or releasing the previous query's result.
            session.barrier()
        execute_start = time.perf_counter()
        try:
            with nvtx.annotate(
                f"Run TPC-H Q{query_number}", domain=nvtx_domain, payload=round_number
            ):
                result = compiled.execute(**execute_options)
        except Exception:
            print(
                f"round={round_number} query={query_number:02d} failed "
                f"{cache_report.label}_stats={cache_report.read(session)}",
                flush=True,
            )
            raise
        exec_ms = 1e3 * (time.perf_counter() - execute_start)
        cache_after = cache_report.read(session)
        query_samples[query_number].append(exec_ms)
        round_exec_ms += exec_ms

        cache_fields = cache_report.after_query(
            round_number, query_number, cache_before, cache_after
        )
        print(
            f"round={round_number} query={query_number:02d} exec_ms={exec_ms:.3f} "
            f"{cache_fields}",
            flush=True,
        )
        if verifier is not None:
            with nvtx.annotate(
                f"Verify TPC-H Q{query_number}", domain=nvtx_domain, payload=round_number
            ):
                num_mismatches = verifier.verify(round_number, query_number, result)
            print(
                f"round={round_number} query={query_number:02d} "
                f"verification={'FAILED' if num_mismatches else 'passed'} "
                f"mismatches={num_mismatches}",
                flush=True,
            )
        del result
    return round_exec_ms


def _run_rounds(
    session: dbc.Session,
    compiled_queries: dict[int, dbc.CompiledQuery],
    num_rounds: int,
    execute_options: Mapping[str, object],
    verifier: _ReferenceVerifier | None,
    cache_report: _DeviceCacheReport | _IOCacheReport,
) -> tuple[dict[int, list[float]], list[float]]:
    query_samples = {query_number: [] for query_number in compiled_queries}
    round_samples: list[float] = []
    if verifier is not None:
        print(
            "warning: verification is in progress; each result is converted and compared with "
            "its reference between timed executions, so timings may be skewed",
            flush=True,
        )
    if session.cluster is not None:
        # Finish registration and compilation everywhere before the profiling range starts.
        session.barrier()
    with nvtx.annotate(power_run_range_name, domain=nvtx_domain):
        for round_number in range(1, num_rounds + 1):
            with nvtx.annotate(round_range_name, domain=nvtx_domain, payload=round_number):
                round_exec_ms = _run_round(
                    session,
                    compiled_queries,
                    round_number,
                    execute_options,
                    query_samples,
                    verifier,
                    cache_report,
                )
            round_samples.append(round_exec_ms)
            print(f"round={round_number} total_exec_ms={round_exec_ms:.3f}", flush=True)
    return query_samples, round_samples


def run_workload(
    dataset_dir: pathlib.Path,
    scale_factor: float,
    num_rounds: int = default_num_rounds,
    num_threads: int | None = None,
    soft_row_limit: int = tpch.default_soft_row_limit,
    device_cache_percent_of_pool: int = tpch.default_device_cache_percent_of_pool,
    input_location: str = default_input_location,
    plan: str = "single-gpu",
    gpus: Sequence[int] | None = None,
    num_instances: int | None = None,
    exchange_delivery: str | None = None,
    reference_dir: pathlib.Path | None = None,
    query_numbers: Sequence[int] = default_query_numbers,
    cluster: dbc.Cluster | None = None,
    gpus_per_rank: int | None = None,
    pool_kind: str = "automatic",
    pool_percent: int = 90,
    exchange_layout: str | None = None,
    staging_pool_bytes: int | None = None,
) -> int:
    if not scale_factor > 0:
        raise ValueError("scale_factor must be positive")
    if input_location not in supported_input_locations:
        raise ValueError(
            f"unsupported input location {input_location!r}; "
            f"choose one of {supported_input_locations}"
        )
    world_size = cluster.world_size if cluster else 1
    if cluster:
        if plan != "multi-gpu" or input_location != "host":
            raise ValueError("Cluster power runs require multi-gpu plans and host input")
        host_gpus = gpus if gpus is not None else [tpch.cupy.cuda.runtime.getDevice()]
        gpus = cluster.select_gpus(host_gpus, gpus_per_rank)
    elif gpus_per_rank is not None:
        raise ValueError("gpus_per_rank applies only to a cluster")
    tpch.validate_execution_options(
        plan, gpus, num_instances, num_threads, exchange_delivery, world_size=world_size
    )
    # Without a cache budget the scans read every host-resident buffer through zero-copy, and the
    # plans carry no cache hints so the counters stay at zero.
    device_cache_enabled = input_location == "cache"
    if not device_cache_enabled:
        device_cache_percent_of_pool = 0
    # File-backed scans deliver dense columns, so file input runs the plain plans.
    file_backed = input_location == "file"
    compression = "plain" if file_backed else "compressed"
    cache_report = _IOCacheReport() if file_backed else _DeviceCacheReport()
    queries = _build_queries(
        plan,
        compression=compression,
        enable_device_cache=device_cache_enabled,
        scale_factor=scale_factor,
        query_numbers=query_numbers,
        multi_node=world_size > 1,
    )
    session = dbc.Session(
        pool_percent,
        device_cache_percent_of_pool,
        gpus=gpus,
        cluster=cluster,
        pool_kind=getattr(dbc.DevicePoolKind, pool_kind.upper()),
        num_threads=num_threads,
        staging_pool_bytes=staging_pool_bytes,
    )
    try:
        verifier = None
        if reference_dir is not None:
            if cluster is None or cluster.rank == 0:
                verifier = _ReferenceVerifier(queries, reference_dir)
            if world_size > 1:
                session.barrier()
        inputs = _merge_query_inputs(queries)

        print("workload_queries=" + ",".join(str(query_number) for query_number in queries))
        print(f"workload_rounds={num_rounds}")
        if cluster:
            print(f"cluster rank={cluster.rank} world_size={world_size} transport={cluster.transport}")
        print(f"plan={plan}")
        print("gpus=" + ",".join(str(gpu) for gpu in session.gpus))
        print(f"num_instances={num_instances or len(session.gpus) * world_size}")
        print(f"num_threads={num_threads or len(session.gpus)}")
        print(f"exchange_delivery={exchange_delivery or 'default'}")
        print(f"scan_chunk_rows={soft_row_limit}")
        print(f"scale_factor={scale_factor:g}")
        print(f"device_cache_percent_of_pool={device_cache_percent_of_pool}")
        print(f"input_location={input_location}")
        print(f"compression={compression}")
        if file_backed:
            print(f"staging_pool_bytes={staging_pool_bytes or 'default'}")
        print(f"verification={'disabled' if verifier is None else 'enabled'}")
        if reference_dir is not None:
            print(f"reference_dir={reference_dir}")
        load_ms = _prepare_inputs(
            session, inputs, dataset_dir, input_location, compression, soft_row_limit
        )
        print(f"load_ms={load_ms:.3f}")

        if not file_backed:
            session.maintain_dictionaries()

        compiled_queries, jit_ms = _compile_queries(
            session, queries, exchange_layout or tpch.exchange_layout_for(exchange_delivery)
        )
        execute_options = {
            "gpus": None if world_size > 1 else session.gpus,
            "num_instances": num_instances,
            "num_threads": num_threads,
            "exchange_delivery": exchange_delivery,
        }
        if file_backed:
            print(
                "note: round 1 reads every column chunk from its file, and grows the pinned I/O "
                "pool inside timed queries whenever the cached chunks outgrow it. Later rounds "
                "read from the I/O cache. staging_pool_bytes shows the pool's size after each "
                "query, and --staging-pool-bytes sets its initial size",
                flush=True,
            )
        query_samples, round_samples = _run_rounds(
            session, compiled_queries, num_rounds, execute_options, verifier, cache_report
        )
    except Exception as error:
        session.abort_cluster(str(error))
        raise

    print("summary")
    if verifier is not None:
        print("warning: results were verified between timed executions, so timings may be skewed")
    for query_number in queries:
        print(
            f"query={query_number:02d} jit_ms={jit_ms[query_number]:.3f} exec_ms="
            + ",".join(f"{sample:.3f}" for sample in query_samples[query_number])
        )
    print("round_total_ms=" + ",".join(f"{sample:.3f}" for sample in round_samples))
    cache_report.print_summary(session)
    if verifier is None:
        return 0
    if verifier.failed_executions:
        failed_executions = ",".join(
            f"round{round_number}:Q{query_number}"
            for round_number, query_number in verifier.failed_executions
        )
        print(
            f"verification FAILED: {len(verifier.failed_executions)} of "
            f"{verifier.num_verified} executions differ from the reference ({failed_executions})"
        )
        return 1
    print(
        f"verification PASSED: all {verifier.num_verified} executions match the reference "
        "within tolerance"
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_cmd_arguments(argv)
    return run_workload(
        dataset_dir=args.dataset_dir,
        scale_factor=args.scale_factor,
        num_rounds=args.num_rounds,
        num_threads=args.num_threads,
        soft_row_limit=args.soft_row_limit,
        device_cache_percent_of_pool=args.device_cache_percent_of_pool,
        input_location=args.input_location,
        plan=args.plan,
        gpus=args.gpus,
        num_instances=args.num_instances,
        exchange_delivery=args.exchange_delivery,
        exchange_layout=args.exchange_layout,
        reference_dir=args.reference_dir,
        query_numbers=args.queries,
        cluster=(
            dbc.Cluster.from_environment(
                transport=args.cluster_transport, nixl_backends=args.nixl_backends
            )
            if args.cluster
            else None
        ),
        gpus_per_rank=args.gpus_per_rank,
        pool_kind=args.pool_kind,
        pool_percent=args.pool_percent,
        staging_pool_bytes=args.staging_pool_bytes,
    )


if __name__ == "__main__":
    raise SystemExit(main())
