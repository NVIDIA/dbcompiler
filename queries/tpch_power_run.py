# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

"""Benchmark repeated TPC-H rounds over host-resident compressed input.

The workload loads compressed input into host memory, maintains dictionaries, compiles each query
once, and runs four rounds of all 22 queries in numeric order by default. Scans read host memory directly through
zero-copy on every round, or share one device input cache with ``--input-location cache``. Timed
results are released without conversion or reference validation.

The timed rounds are wrapped in the NVTX range ``TPC-H power run`` in the ``DBCompiler`` domain,
each round in ``TPC-H power run round``, and each execution in ``Run TPC-H Q<n>`` as in
``tpch.py``. Limit an Nsight Systems collection to the rounds with
``nsys profile --capture-range=nvtx --nvtx-capture='TPC-H power run@DBCompiler' ...``.

Usage:
    python queries/tpch_power_run.py <dataset_dir> --scale-factor <SF> [options]
"""

from __future__ import annotations

import argparse
import pathlib
import time
from collections.abc import Sequence

import dbcompiler as dbc
import nvtx
import tpch


workload_query_numbers = tuple(range(1, 23))
default_num_rounds = 4
supported_input_locations = ("host", "cache")
default_input_location = "host"
cache_counter_names = ("hits", "misses", "evictions", "fallbacks")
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


def parse_cmd_arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "dataset_dir", type=pathlib.Path, help="Directory of standard TPC-H Parquet files"
    )
    parser.add_argument(
        "--num-rounds",
        type=_positive_int,
        default=default_num_rounds,
        help="Number of complete query-sequence executions (default: 4)",
    )
    parser.add_argument(
        "--num-threads",
        type=_positive_int,
        default=1,
        help="Worker threads driving each query pipeline (default: 1)",
    )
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
            "TPC-H scale factor of the dataset; only Q11 depends on it, through its FRACTION "
            "substitution parameter of 0.0001 / SF"
        ),
    )
    parser.add_argument(
        "--input-location",
        choices=supported_input_locations,
        default=default_input_location,
        help=(
            "Where scans read the loaded input: 'host' reads host memory through zero-copy "
            "without caching, 'cache' copies projected columns into the device input cache "
            "(default: host)"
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
    return parser.parse_args(argv)


def _build_queries(enable_device_cache: bool, scale_factor: float) -> dict[int, tpch.Query]:
    factories = tpch.registered_query_factories()
    missing_queries = [
        query_number
        for query_number in workload_query_numbers
        if query_number not in factories
    ]
    if missing_queries:
        raise RuntimeError(f"TPC-H workload has no factories for queries {missing_queries}")
    return {
        query_number: factories[query_number](
            tpch.make_query_builder(
                query_number,
                compression="compressed",
                enable_device_cache=enable_device_cache,
                scale_factor=scale_factor,
            )
        )
        for query_number in workload_query_numbers
    }


def _merge_query_inputs(queries: dict[int, tpch.Query]) -> tuple[tpch.QueryInput, ...]:
    """Merge the table inputs required by all queries."""
    merged_columns: dict[str, list[tuple[str, tpch.TableColumn]]] = {}
    column_lookups: dict[str, dict[str, tpch.TableColumn]] = {}
    for query_number in workload_query_numbers:
        for query_input in queries[query_number].inputs:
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


def _load_compressed_host_inputs(
    session: dbc.Session,
    inputs: tuple[tpch.QueryInput, ...],
    dataset_dir: pathlib.Path,
    soft_row_limit: int,
) -> float:
    load_start = time.perf_counter()
    for query_input in inputs:
        parquet_path = dataset_dir / f"{query_input.table_name}.parquet"
        if not parquet_path.is_file():
            raise FileNotFoundError(f"TPC-H input file does not exist: {parquet_path}")
        print(
            f"loading table={query_input.table_name} columns={len(query_input.columns)}",
            flush=True,
        )
        session.load_parquet(
            query_input.table_name,
            [str(parquet_path)],
            schema=query_input.schema("compressed", residency="host"),
            soft_row_limit=soft_row_limit,
            residency="host",
        )
    return 1e3 * (time.perf_counter() - load_start)


def _compile_queries(
    session: dbc.Session, queries: dict[int, tpch.Query]
) -> tuple[dict[int, dbc.CompiledQuery], dict[int, float]]:
    compiled_queries: dict[int, dbc.CompiledQuery] = {}
    jit_ms: dict[int, float] = {}
    for query_number in workload_query_numbers:
        compile_start = time.perf_counter()
        compiled_queries[query_number] = session.compile(queries[query_number].plan)
        jit_ms[query_number] = 1e3 * (time.perf_counter() - compile_start)
        print(f"compiled query={query_number:02d} jit_ms={jit_ms[query_number]:.3f}", flush=True)
    return compiled_queries, jit_ms


def _cache_delta(before: dict[str, int], after: dict[str, int], name: str) -> int:
    return after[name] - before[name]


def _run_round(
    session: dbc.Session,
    compiled_queries: dict[int, dbc.CompiledQuery],
    round_number: int,
    num_threads: int,
    query_samples: dict[int, list[float]],
) -> float:
    """Execute every workload query once, append the samples, and return the round's total."""
    round_exec_ms = 0.0
    for query_number in workload_query_numbers:
        cache_before = session.cache_stats()
        execute_start = time.perf_counter()
        try:
            with nvtx.annotate(
                f"Run TPC-H Q{query_number}", domain=nvtx_domain, payload=round_number
            ):
                result = compiled_queries[query_number].execute(num_threads=num_threads)
        except Exception:
            print(
                f"round={round_number} query={query_number:02d} failed "
                f"cache_stats={session.cache_stats()}",
                flush=True,
            )
            raise
        exec_ms = 1e3 * (time.perf_counter() - execute_start)
        cache_after = session.cache_stats()
        query_samples[query_number].append(exec_ms)
        round_exec_ms += exec_ms
        del result

        counter_fields = " ".join(
            f"cache_{name}_delta={_cache_delta(cache_before, cache_after, name)}"
            for name in cache_counter_names
        )
        print(
            f"round={round_number} query={query_number:02d} exec_ms={exec_ms:.3f} "
            f"{counter_fields} cache_resident_bytes={cache_after['resident_bytes']} "
            f"cache_num_entries={cache_after['num_entries']}",
            flush=True,
        )
    return round_exec_ms


def _run_rounds(
    session: dbc.Session,
    compiled_queries: dict[int, dbc.CompiledQuery],
    num_rounds: int,
    num_threads: int,
) -> tuple[dict[int, list[float]], list[float]]:
    query_samples = {query_number: [] for query_number in workload_query_numbers}
    round_samples: list[float] = []
    with nvtx.annotate(power_run_range_name, domain=nvtx_domain):
        for round_number in range(1, num_rounds + 1):
            with nvtx.annotate(round_range_name, domain=nvtx_domain, payload=round_number):
                round_exec_ms = _run_round(
                    session, compiled_queries, round_number, num_threads, query_samples
                )
            round_samples.append(round_exec_ms)
            print(f"round={round_number} total_exec_ms={round_exec_ms:.3f}", flush=True)
    return query_samples, round_samples


def run_workload(
    dataset_dir: pathlib.Path,
    scale_factor: float,
    num_rounds: int = default_num_rounds,
    num_threads: int = 1,
    soft_row_limit: int = tpch.default_soft_row_limit,
    device_cache_percent_of_pool: int = tpch.default_device_cache_percent_of_pool,
    input_location: str = default_input_location,
) -> int:
    if not scale_factor > 0:
        raise ValueError("scale_factor must be positive")
    if input_location not in supported_input_locations:
        raise ValueError(
            f"unsupported input location {input_location!r}; "
            f"choose one of {supported_input_locations}"
        )
    # Without a cache budget the scans read every host-resident buffer through zero-copy, and the
    # plans carry no cache hints so the counters stay at zero.
    device_cache_enabled = input_location == "cache"
    if not device_cache_enabled:
        device_cache_percent_of_pool = 0
    session = dbc.Session(device_cache_percent_of_pool=device_cache_percent_of_pool)
    queries = _build_queries(
        enable_device_cache=device_cache_enabled, scale_factor=scale_factor
    )
    inputs = _merge_query_inputs(queries)

    print(
        "workload_queries=" + ",".join(str(query_number) for query_number in workload_query_numbers)
    )
    print(f"workload_rounds={num_rounds}")
    print(f"num_threads={num_threads}")
    print(f"scan_chunk_rows={soft_row_limit}")
    print(f"scale_factor={scale_factor:g}")
    print(f"device_cache_percent_of_pool={device_cache_percent_of_pool}")
    print(f"input_location={input_location}")
    print("compression=compressed")
    load_ms = _load_compressed_host_inputs(session, inputs, dataset_dir, soft_row_limit)
    print(f"load_ms={load_ms:.3f}")

    session.maintain_dictionaries()

    compiled_queries, jit_ms = _compile_queries(session, queries)
    query_samples, round_samples = _run_rounds(
        session, compiled_queries, num_rounds, num_threads
    )

    print("summary")
    for query_number in workload_query_numbers:
        print(
            f"query={query_number:02d} jit_ms={jit_ms[query_number]:.3f} exec_ms="
            + ",".join(f"{sample:.3f}" for sample in query_samples[query_number])
        )
    print("round_total_ms=" + ",".join(f"{sample:.3f}" for sample in round_samples))
    print(f"cache_stats={session.cache_stats()}")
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
    )


if __name__ == "__main__":
    raise SystemExit(main())
