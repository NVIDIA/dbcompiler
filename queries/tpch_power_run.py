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
once, and runs four rounds of all 22 queries in numeric order by default. ``--queries 6 1`` selects
queries to run in the supplied order, once each per round, and loads only the tables and columns
they require. Scans read host memory directly through zero-copy on every round, or share one device
input cache with ``--input-location cache``. Timed results are released without conversion or
reference validation unless ``--reference-dir`` names a directory of ``q<NN>.parquet`` results.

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
"""

from __future__ import annotations

import argparse
import pathlib
import time
from collections.abc import Mapping, Sequence

import dbcompiler as dbc
import nvtx
import tpch


default_query_numbers = tuple(range(1, 23))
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


def _build_queries(
    plan: str, enable_device_cache: bool, scale_factor: float, query_numbers: Sequence[int]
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
                compression="compressed",
                enable_device_cache=enable_device_cache,
                scale_factor=scale_factor,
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
        # Scans claim only host partitions near their GPU, so loading must cover every GPU that
        # executes the queries.
        session.load_parquet(
            query_input.table_name,
            [str(parquet_path)],
            schema=query_input.schema("compressed", residency="host"),
            soft_row_limit=soft_row_limit,
            residency="host",
            gpus=session.gpus,
        )
    return 1e3 * (time.perf_counter() - load_start)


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


def _cache_delta(before: dict[str, int], after: dict[str, int], name: str) -> int:
    return after[name] - before[name]


class _ReferenceVerifier:
    """Compares each result with its query's reference and records the executions that differ.

    Construction checks that every reference exists, so a missing file fails before loading.
    ``tpch.compare_to_reference`` prints the first mismatching cells of a result as it finds them.
    """

    def __init__(
        self,
        queries: dict[int, tpch.Query],
        reference_dir: pathlib.Path,
        dataset_dir: pathlib.Path,
        input_location: str,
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
        # Q3 and Q18 read the dataset to accept alternative orders tied at their LIMIT boundary.
        self._dataset_dir = dataset_dir
        self._input_location = input_location
        self.num_verified = 0
        self.failed_executions: list[tuple[int, int]] = []

    def verify(self, round_number: int, query_number: int, result: dbc.Table) -> int:
        """Compare one result with its reference and return the number of mismatches."""
        dataframe = tpch.result_to_pandas(result, self._queries[query_number])
        num_mismatches = tpch.compare_to_reference(
            dataframe,
            self._reference_paths[query_number],
            dataset_dir=self._dataset_dir,
            input_location=self._input_location,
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
) -> float:
    """Execute every workload query once, append the samples, and return the round's total.

    With a verifier, each result is compared with its reference after its time is recorded.
    """
    round_exec_ms = 0.0
    for query_number, compiled in compiled_queries.items():
        cache_before = _total_cache_stats(session)
        execute_start = time.perf_counter()
        try:
            with nvtx.annotate(
                f"Run TPC-H Q{query_number}", domain=nvtx_domain, payload=round_number
            ):
                result = compiled.execute(**execute_options)
        except Exception:
            print(
                f"round={round_number} query={query_number:02d} failed "
                f"cache_stats={_total_cache_stats(session)}",
                flush=True,
            )
            raise
        exec_ms = 1e3 * (time.perf_counter() - execute_start)
        cache_after = _total_cache_stats(session)
        query_samples[query_number].append(exec_ms)
        round_exec_ms += exec_ms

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
) -> tuple[dict[int, list[float]], list[float]]:
    query_samples = {query_number: [] for query_number in compiled_queries}
    round_samples: list[float] = []
    if verifier is not None:
        print(
            "warning: verification is in progress; each result is converted and compared with "
            "its reference between timed executions, so timings may be skewed",
            flush=True,
        )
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
) -> int:
    if not scale_factor > 0:
        raise ValueError("scale_factor must be positive")
    if input_location not in supported_input_locations:
        raise ValueError(
            f"unsupported input location {input_location!r}; "
            f"choose one of {supported_input_locations}"
        )
    tpch.validate_execution_options(plan, gpus, num_instances, num_threads, exchange_delivery)
    # Without a cache budget the scans read every host-resident buffer through zero-copy, and the
    # plans carry no cache hints so the counters stay at zero.
    device_cache_enabled = input_location == "cache"
    if not device_cache_enabled:
        device_cache_percent_of_pool = 0
    queries = _build_queries(
        plan,
        enable_device_cache=device_cache_enabled,
        scale_factor=scale_factor,
        query_numbers=query_numbers,
    )
    verifier = (
        None
        if reference_dir is None
        else _ReferenceVerifier(queries, reference_dir, dataset_dir, input_location)
    )
    session = dbc.Session(device_cache_percent_of_pool=device_cache_percent_of_pool, gpus=gpus)
    inputs = _merge_query_inputs(queries)

    print("workload_queries=" + ",".join(str(query_number) for query_number in queries))
    print(f"workload_rounds={num_rounds}")
    print(f"plan={plan}")
    print("gpus=" + ",".join(str(gpu) for gpu in session.gpus))
    print(f"num_instances={num_instances or len(session.gpus)}")
    print(f"num_threads={num_threads or len(session.gpus)}")
    print(f"exchange_delivery={exchange_delivery or 'default'}")
    print(f"scan_chunk_rows={soft_row_limit}")
    print(f"scale_factor={scale_factor:g}")
    print(f"device_cache_percent_of_pool={device_cache_percent_of_pool}")
    print(f"input_location={input_location}")
    print("compression=compressed")
    print(f"verification={'disabled' if verifier is None else 'enabled'}")
    if reference_dir is not None:
        print(f"reference_dir={reference_dir}")
    load_ms = _load_compressed_host_inputs(session, inputs, dataset_dir, soft_row_limit)
    print(f"load_ms={load_ms:.3f}")

    session.maintain_dictionaries()

    compiled_queries, jit_ms = _compile_queries(
        session, queries, tpch.exchange_layout_for(exchange_delivery)
    )
    execute_options = {
        "gpus": session.gpus,
        "num_instances": num_instances,
        "num_threads": num_threads,
        "exchange_delivery": exchange_delivery,
    }
    query_samples, round_samples = _run_rounds(
        session, compiled_queries, num_rounds, execute_options, verifier
    )

    print("summary")
    if verifier is not None:
        print("warning: results were verified between timed executions, so timings may be skewed")
    for query_number in queries:
        print(
            f"query={query_number:02d} jit_ms={jit_ms[query_number]:.3f} exec_ms="
            + ",".join(f"{sample:.3f}" for sample in query_samples[query_number])
        )
    print("round_total_ms=" + ",".join(f"{sample:.3f}" for sample in round_samples))
    print(f"cache_stats={_total_cache_stats(session)}")
    if len(session.gpus) > 1:
        for gpu in session.gpus:
            print(f"gpu={gpu} cache_stats={session.cache_stats(gpu=gpu)}")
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
        reference_dir=args.reference_dir,
        query_numbers=args.queries,
    )


if __name__ == "__main__":
    raise SystemExit(main())
