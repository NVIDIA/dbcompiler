# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

"""Measure how long the Python TPC-H plans take to JIT-compile when no compiled code is cached.

Each plan compiles the way ``Session.compile`` compiles it in production: lowering to LLVM IR on
the calling thread, then compiling and linking on the session's compile threads. Compiling reads
table schemas and, for string/ID mapping, global dictionaries. The script registers schemas and
loads a one-row part fixture only for compressed Q16. Fixture loading and dictionary maintenance
finish before compilation is timed. This benchmark does not execute queries.

The CUDA driver caches linked code in the user's home directory, which turns a compile of a few
hundred milliseconds into one of about ten. The script measures cold compiles only, so it sets
``CUDA_CACHE_DISABLE=1`` before CUDA initializes, overriding any value already set. Every compile in
the process then stays cold, so each ``--repeat`` is an independent sample.

The modes differ only in how many plans may compile at once:

- ``sequential`` compiles one plan at a time, which measures each plan's compile latency.
- ``pipelined`` keeps ``--in-flight`` plans compiling and starts the next plan as soon as one
  finishes, like a scheduler that compiles queries ahead of executing them.
- ``batch`` starts every plan and then waits for all of them.

In pipelined and batch modes, a plan's compile time includes time spent waiting for compile threads
that other plans hold.

Usage:
    python benchmark/tpch_jit_time.py [--queries 1 4 6] [--mode batch] [--output-format csv]
"""

from __future__ import annotations

import argparse
import csv
import os
import pathlib
import resource
import statistics
import sys
import time
from collections.abc import Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass

# CUDA reads this once, when it initializes, so it must be set before dbcompiler or cupy loads.
previous_cache_setting = os.environ.get("CUDA_CACHE_DISABLE")
os.environ["CUDA_CACHE_DISABLE"] = "1"

import dbcompiler as dbc  # noqa: E402

# The query plans stay beside the query runner rather than being duplicated here.
queries_dir = pathlib.Path(__file__).resolve().parents[1] / "queries"
sys.path.insert(0, str(queries_dir))

import tpch  # noqa: E402

supported_modes = ("sequential", "pipelined", "batch")
supported_output_formats = ("table", "csv")
default_in_flight = 8
# Only a one-row dictionary fixture is loaded, so a small device pool is enough.
pool_percent_of_total_memory = 1


@dataclass(frozen=True)
class QueryCompile:
    """How one plan compiled in one run of one mode."""

    query_number: int
    lowering_ms: float
    """From calling ``compile_async`` until it returned."""
    compile_wall_ms: float
    """From ``compile_async`` returning until ``result`` returned, including any queueing."""
    link_timings: tuple[dbc.LinkUnitTimings, ...]

    @property
    def longest_link(self) -> dbc.LinkUnitTimings | None:
        return max(self.link_timings, key=lambda link_unit: link_unit["jitlink_ms"], default=None)

    @property
    def longest_link_ms(self) -> float:
        longest_link = self.longest_link
        return 0.0 if longest_link is None else longest_link["jitlink_ms"]

    @property
    def summed_link_ms(self) -> float:
        return sum(link_unit["jitlink_ms"] for link_unit in self.link_timings)

    @property
    def summed_fragment_ms(self) -> float:
        return sum(link_unit["compile_ms"] for link_unit in self.link_timings)

    @property
    def ltoir_size(self) -> int:
        return sum(link_unit["ltoir_size"] for link_unit in self.link_timings)

    @property
    def cubin_size(self) -> int:
        return sum(link_unit["cubin_size"] for link_unit in self.link_timings)


@dataclass(frozen=True)
class ModeRun:
    """One run of one mode over every selected plan."""

    mode: str
    in_flight: int
    repeat_idx: int
    wall_s: float
    cpu_s: float
    """Process CPU time used during the run, read from ``getrusage`` before and after it."""
    compiles: tuple[QueryCompile, ...]
    """One entry per plan, ordered by query number."""

    @property
    def cores_busy(self) -> float:
        return self.cpu_s / self.wall_s


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def parse_cmd_arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the JIT-time benchmark command line."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--queries",
        nargs="+",
        type=_positive_int,
        help="TPC-H query numbers to compile (default: every query the plan set defines)",
    )
    parser.add_argument(
        "--compression",
        choices=tpch.supported_compressions,
        default="compressed",
        help="Register plain or compressed column encodings (default: compressed)",
    )
    parser.add_argument(
        "--plan",
        choices=tpch.supported_plans,
        default="single-gpu",
        help="Plan set to compile (default: single-gpu)",
    )
    parser.add_argument(
        "--mode",
        dest="modes",
        nargs="+",
        choices=supported_modes,
        default=list(supported_modes),
        help="Scheduling modes to run, in this order (default: all three)",
    )
    parser.add_argument(
        "--in-flight",
        type=_positive_int,
        default=default_in_flight,
        help=f"Plans compiling at once in pipelined mode (default: {default_in_flight})",
    )
    parser.add_argument(
        "--compile-threads",
        type=_positive_int,
        help="Size of the session's compile thread pool (default: one per hardware thread)",
    )
    parser.add_argument(
        "--repeat",
        type=_positive_int,
        default=1,
        help="Runs of each mode; the table reports medians (default: 1)",
    )
    parser.add_argument(
        "--output-format",
        choices=supported_output_formats,
        default="table",
        help="Human-readable medians or one CSV row per plan and run (default: table)",
    )
    arguments = parser.parse_args(argv)
    arguments.modes = list(dict.fromkeys(arguments.modes))
    available_queries = sorted(tpch.registered_query_factories(arguments.plan))
    if arguments.queries is None:
        arguments.queries = available_queries
    missing_queries = sorted(set(arguments.queries) - set(available_queries))
    if missing_queries:
        parser.error(f"the {arguments.plan} plan set has no queries {missing_queries}")
    arguments.queries = sorted(set(arguments.queries))
    return arguments


def build_queries(
    query_numbers: Sequence[int], compression: str, plan_set: str
) -> dict[int, tpch.Query]:
    """Build the selected queries with the TPC-H runner's default settings."""
    factories = tpch.registered_query_factories(plan_set)
    return {
        query_number: factories[query_number](
            tpch.make_query_builder(query_number, compression=compression)
        )
        for query_number in query_numbers
    }


def register_schemas(
    session: dbc.Session, queries: dict[int, tpch.Query], compression: str
) -> None:
    """Register merged schemas and prepare the dictionaries needed to compile Q16."""
    table_columns: dict[str, dict[str, tpch.TableColumn]] = {}
    for query_number, query in queries.items():
        for query_input in query.inputs:
            columns = table_columns.setdefault(query_input.table_name, {})
            for column_name, column in query_input.columns:
                if columns.setdefault(column_name, column) != column:
                    raise ValueError(
                        f"Q{query_number} reads {query_input.table_name}.{column_name} with a "
                        f"schema that conflicts with another query"
                    )
    for table_name, columns in table_columns.items():
        merged_input = tpch.QueryInput(table_name, tuple(columns.items()))
        session.register_table(table_name, merged_input.schema(compression, residency="device"))
        if table_name == "part" and compression == "compressed" and 16 in queries:
            import tempfile

            import pyarrow as pa
            import pyarrow.parquet as pq

            # Q16 mapping needs a loaded dictionary. These placeholders are never queried.
            data = {name: ["sample" if column.data_type == dbc.string() else 1]
                    for name, column in columns.items()}
            with tempfile.TemporaryDirectory() as directory:
                path = pathlib.Path(directory) / "part.parquet"
                pq.write_table(pa.table(data), path)
                session.load_parquet("part", [str(path)])
    if compression == "compressed" and 16 in queries:
        session.maintain_dictionaries()

def _process_cpu_s() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return usage.ru_utime + usage.ru_stime


def _wait_for(pending: dbc.PendingQuery) -> tuple[dbc.CompiledQuery, float]:
    """Wait on a waiter thread, so the finish time is this plan's and not the main thread's."""
    compiled = pending.result()
    return compiled, time.perf_counter()


def run_mode(
    session: dbc.Session,
    plans: dict[int, dbc.PlanNode],
    mode: str,
    in_flight: int,
    repeat_idx: int,
) -> ModeRun:
    """Compile every plan, never letting more than ``in_flight`` compile at once.

    ``PendingQuery`` can only wait for one specific plan, so each wait runs on its own waiter
    thread, and the main thread starts the next plan as soon as any of them finishes. Waiters
    release the GIL inside ``result``, so they use no CPU while they wait.
    """
    plan_items = list(plans.items())
    # Compiled queries are destroyed after the timed region, so unloading their code is not timed.
    finished_compiles: list[tuple[int, float, float, dbc.CompiledQuery]] = []
    running: dict[Future, tuple[int, float, float]] = {}
    with ThreadPoolExecutor(max_workers=in_flight) as waiters:
        cpu_start = _process_cpu_s()
        wall_start = time.perf_counter()
        next_plan_idx = 0
        while next_plan_idx < len(plan_items) or running:
            while next_plan_idx < len(plan_items) and len(running) < in_flight:
                query_number, plan = plan_items[next_plan_idx]
                next_plan_idx += 1
                submit_start = time.perf_counter()
                pending = session.compile_async(plan)
                lowered = time.perf_counter()
                running[waiters.submit(_wait_for, pending)] = (query_number, submit_start, lowered)
            done_futures, _ = wait(running, return_when=FIRST_COMPLETED)
            for future in done_futures:
                query_number, submit_start, lowered = running.pop(future)
                compiled, finished = future.result()
                finished_compiles.append(
                    (query_number, 1e3 * (lowered - submit_start), 1e3 * (finished - lowered),
                     compiled)
                )
        wall_s = time.perf_counter() - wall_start
        cpu_s = _process_cpu_s() - cpu_start
    compiles = tuple(
        QueryCompile(query_number, lowering_ms, compile_wall_ms, tuple(compiled.link_timings))
        for query_number, lowering_ms, compile_wall_ms, compiled in sorted(
            finished_compiles, key=lambda finished_compile: finished_compile[0]
        )
    )
    return ModeRun(mode, in_flight, repeat_idx, wall_s, cpu_s, compiles)


def _describe_link(link_unit: dbc.LinkUnitTimings | None) -> str:
    if link_unit is None:
        return "-"
    return f"container {link_unit['container_idx']}: {'+'.join(link_unit['kernel_names'])}"


def _print_aligned(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> None:
    """Print right-aligned columns, except the last, which is left-aligned."""
    widths = [
        max(len(header), *(len(row[column_idx]) for row in rows))
        for column_idx, header in enumerate(headers)
    ]
    last_column_idx = len(headers) - 1

    def align(column_idx: int, value: str) -> str:
        if column_idx == last_column_idx:
            return value
        return value.rjust(widths[column_idx])

    print("  ".join(align(column_idx, header) for column_idx, header in enumerate(headers)))
    print("  ".join("-" * width for width in widths))
    for row in rows:
        print("  ".join(align(column_idx, value) for column_idx, value in enumerate(row)))


def print_table(runs: Sequence[ModeRun]) -> None:
    """Print, for each mode, its totals and per-plan medians over the repeated runs."""
    modes = list(dict.fromkeys(run.mode for run in runs))
    num_repeats = max(run.repeat_idx for run in runs) + 1
    for mode in modes:
        mode_runs = [run for run in runs if run.mode == mode]
        wall_s = statistics.median(run.wall_s for run in mode_runs)
        cpu_s = statistics.median(run.cpu_s for run in mode_runs)
        cores_busy = statistics.median(run.cores_busy for run in mode_runs)
        print(
            f"\n{mode}, {mode_runs[0].in_flight} in flight: {wall_s:.3f} s wall, "
            f"{cpu_s:.1f} CPU-s, {cores_busy:.1f} cores busy"
        )
        if num_repeats > 1:
            wall_times = [run.wall_s for run in mode_runs]
            print(f"wall time over {num_repeats} runs: {min(wall_times):.3f} to "
                  f"{max(wall_times):.3f} s")

        rows = []
        for compile_idx, first_compile in enumerate(mode_runs[0].compiles):
            compiles = [run.compiles[compile_idx] for run in mode_runs]

            def median_ms(field: str) -> str:
                values = (getattr(query_compile, field) for query_compile in compiles)
                return f"{statistics.median(values):.1f}"

            rows.append([
                f"Q{first_compile.query_number}",
                median_ms("lowering_ms"),
                median_ms("compile_wall_ms"),
                str(len(first_compile.link_timings)),
                median_ms("longest_link_ms"),
                median_ms("summed_link_ms"),
                median_ms("summed_fragment_ms"),
                f"{first_compile.ltoir_size / 1024:.0f}",
                f"{first_compile.cubin_size / 1024:.0f}",
                _describe_link(first_compile.longest_link),
            ])
        compile_header = "compile ms" if mode == "sequential" else "compile ms*"
        _print_aligned(
            ["query", "lower ms", compile_header, "links", "longest link ms", "link ms",
             "fragment ms", "LTO-IR KiB", "cubin KiB", "longest link"],
            rows,
        )

    print(
        "\nlower ms runs from calling compile_async until it returned, and compile ms from then "
        "until result() returned."
        "\n* Includes time spent waiting for compile threads that other plans hold."
        "\nlink ms and fragment ms are summed over link units, so they measure CPU time rather "
        "than elapsed time."
    )
    if num_repeats > 1:
        print("Times are medians over the runs. Sizes and the longest link are from the first run.")


def print_csv(runs: Sequence[ModeRun]) -> None:
    """Print one row per plan and run, with the run's totals repeated on each row."""
    writer = csv.writer(sys.stdout)
    writer.writerow([
        "mode",
        "in_flight",
        "repeat",
        "query",
        "lowering_ms",
        "compile_wall_ms",
        "link_count",
        "longest_link_ms",
        "summed_link_ms",
        "summed_fragment_ms",
        "ltoir_bytes",
        "cubin_bytes",
        "longest_link_container",
        "longest_link_kernels",
        "mode_wall_s",
        "mode_cpu_s",
        "mode_cores_busy",
    ])
    for run in runs:
        for query_compile in run.compiles:
            longest_link = query_compile.longest_link
            writer.writerow([
                run.mode,
                run.in_flight,
                run.repeat_idx + 1,
                query_compile.query_number,
                f"{query_compile.lowering_ms:.3f}",
                f"{query_compile.compile_wall_ms:.3f}",
                len(query_compile.link_timings),
                f"{query_compile.longest_link_ms:.3f}",
                f"{query_compile.summed_link_ms:.3f}",
                f"{query_compile.summed_fragment_ms:.3f}",
                query_compile.ltoir_size,
                query_compile.cubin_size,
                "" if longest_link is None else longest_link["container_idx"],
                "" if longest_link is None else "+".join(longest_link["kernel_names"]),
                f"{run.wall_s:.4f}",
                f"{run.cpu_s:.3f}",
                f"{run.cores_busy:.2f}",
            ])


def main(argv: Sequence[str] | None = None) -> int:
    arguments = parse_cmd_arguments(argv)
    print(
        f"CUDA_CACHE_DISABLE=1 for cold compiles "
        f"(was {'unset' if previous_cache_setting is None else repr(previous_cache_setting)})",
        file=sys.stderr,
    )
    queries = build_queries(arguments.queries, arguments.compression, arguments.plan)
    session = dbc.Session(
        pool_percent_of_total_memory=pool_percent_of_total_memory,
        device_cache_percent_of_pool=0,
        compile_threads=arguments.compile_threads,
    )
    register_schemas(session, queries, arguments.compression)
    plans = {query_number: query.plan for query_number, query in queries.items()}

    in_flight_by_mode = {"sequential": 1, "pipelined": arguments.in_flight, "batch": len(plans)}
    runs: list[ModeRun] = []
    # Interleaving the modes within each repeat spreads slow drift across all of them.
    for repeat_idx in range(arguments.repeat):
        for mode in arguments.modes:
            print(
                f"run {repeat_idx + 1}/{arguments.repeat}: {mode}, {len(plans)} plans",
                file=sys.stderr,
                flush=True,
            )
            runs.append(run_mode(session, plans, mode, in_flight_by_mode[mode], repeat_idx))

    if arguments.output_format == "csv":
        print_csv(runs)
    else:
        print_table(runs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
