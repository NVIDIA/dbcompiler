# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

"""Build, run, and verify the Python implementations of TPC-H queries.

Query modules contain only their query definition: projected scans, the DBCompiler plan, output
column names, and ordering. This module owns the shared command-line interface, TPC-H schemas,
table loading, compilation, repeated execution, timing, result conversion, and verification.

Usage:
    python queries/tpch.py <query_number> <dataset_dir> <reference_dir> [options]
"""

from __future__ import annotations

import argparse
import datetime
import math
import numbers
import pathlib
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from decimal import Decimal

import dbcompiler as dbc

default_soft_row_limit = 200_000_000
default_scan_chunk_rows = 200_000_000
reference_relative_tolerance = Decimal("0.01")
reference_absolute_tolerance = Decimal("0.01")
supported_input_locations = ("device", "file")


def _table_column_types(identifier: dbc.DataType) -> dict[str, dict[str, dbc.DataType]]:
    """Return the canonical column types for every TPC-H table."""
    return {
        "lineitem": {
            "l_orderkey": identifier,
            "l_partkey": identifier,
            "l_suppkey": identifier,
            "l_linenumber": dbc.int32(),
            "l_quantity": dbc.decimal64(2),
            "l_extendedprice": dbc.decimal64(2),
            "l_discount": dbc.decimal64(2),
            "l_tax": dbc.decimal64(2),
            "l_returnflag": dbc.string(),
            "l_linestatus": dbc.string(),
            "l_shipdate": dbc.date(),
            "l_commitdate": dbc.date(),
            "l_receiptdate": dbc.date(),
            "l_shipinstruct": dbc.string(),
            "l_shipmode": dbc.string(),
            "l_comment": dbc.string(),
        },
        "orders": {
            "o_orderkey": identifier,
            "o_custkey": identifier,
            "o_orderstatus": dbc.string(),
            "o_totalprice": dbc.decimal64(2),
            "o_orderdate": dbc.date(),
            "o_orderpriority": dbc.string(),
            "o_clerk": dbc.string(),
            "o_shippriority": dbc.int32(),
            "o_comment": dbc.string(),
        },
        "customer": {
            "c_custkey": identifier,
            "c_name": dbc.string(),
            "c_address": dbc.string(),
            "c_nationkey": identifier,
            "c_phone": dbc.string(),
            "c_acctbal": dbc.decimal64(2),
            "c_mktsegment": dbc.string(),
            "c_comment": dbc.string(),
        },
        "part": {
            "p_partkey": identifier,
            "p_name": dbc.string(),
            "p_mfgr": dbc.string(),
            "p_brand": dbc.string(),
            "p_type": dbc.string(),
            "p_size": dbc.int32(),
            "p_container": dbc.string(),
            "p_retailprice": dbc.decimal64(2),
            "p_comment": dbc.string(),
        },
        "partsupp": {
            "ps_partkey": identifier,
            "ps_suppkey": identifier,
            "ps_availqty": dbc.int32(),
            "ps_supplycost": dbc.decimal64(2),
            "ps_comment": dbc.string(),
        },
        "supplier": {
            "s_suppkey": identifier,
            "s_name": dbc.string(),
            "s_address": dbc.string(),
            "s_nationkey": identifier,
            "s_phone": dbc.string(),
            "s_acctbal": dbc.decimal64(2),
            "s_comment": dbc.string(),
        },
        "nation": {
            "n_nationkey": identifier,
            "n_name": dbc.string(),
            "n_regionkey": identifier,
            "n_comment": dbc.string(),
        },
        "region": {
            "r_regionkey": identifier,
            "r_name": dbc.string(),
            "r_comment": dbc.string(),
        },
    }


def schema(
    table_name: str,
    column_names: Sequence[str],
    identifier_type: dbc.DataType | None = None,
) -> list[tuple[str, dbc.DataType]]:
    """Return ``(column_name, DataType)`` pairs for a projection of a TPC-H table.

    ``identifier_type`` selects the width of identifier columns and defaults to INT64, matching
    the C++ queries.
    """
    identifier = identifier_type if identifier_type is not None else dbc.int64()
    tables = _table_column_types(identifier)
    if table_name not in tables:
        raise ValueError(f"unsupported TPC-H table {table_name!r}; one of {sorted(tables)}")
    column_types = tables[table_name]
    missing = [column_name for column_name in column_names if column_name not in column_types]
    if missing:
        raise ValueError(f"columns {missing} are not part of TPC-H table {table_name!r}")
    return [(column_name, column_types[column_name]) for column_name in column_names]


@dataclass(frozen=True)
class QueryInput:
    """One TPC-H table and the union of columns required by all of its scans."""

    table_name: str
    schema: tuple[tuple[str, dbc.DataType], ...]

    @property
    def column_names(self) -> tuple[str, ...]:
        return tuple(column_name for column_name, _data_type in self.schema)


@dataclass(frozen=True)
class Query:
    """An execution-ready DBCompiler plan and result metadata for the shared runner."""

    plan: dbc.PlanNode
    inputs: tuple[QueryInput, ...]
    limit: int | None

    @property
    def output_columns(self) -> tuple[str, ...]:
        return self.plan.result_column_names


class QueryBuilder:
    """Build query scans while recording the inputs that must be registered before compilation."""

    def __init__(self):
        self._inputs: dict[str, QueryInput] = {}

    def scan(
        self,
        table_name: str,
        column_names: Sequence[str],
        identifier_type: dbc.DataType | None = None,
    ) -> dbc.TableScanNode:
        """Create a projected TPC-H scan and record its input schema.

        All scans of a table contribute to the schema used for registering the table in the
        catalog. This function accumulates the union in ``QueryInput.schema``.

        Args:
            table_name: Name of the TPC-H table to scan.
            column_names: Columns to expose, in output order.
            identifier_type: Type for identifier columns. Defaults to ``INT64``.

        Returns:
            A table scan exposing the requested columns and their TPC-H types.

        Raises:
            ValueError: If the table is unsupported, the projection is empty, or a column does
                not belong to the table, or scans request conflicting types for one column.
        """
        projected_columns = tuple(column_names)
        if not projected_columns:
            raise ValueError(f"TPC-H scan of {table_name!r} must project at least one column")

        projected_schema = tuple(schema(table_name, projected_columns, identifier_type))
        scan = dbc.TableScanNode(table_name, projected_schema)
        existing_input = self._inputs.get(table_name)
        if existing_input is None:
            self._inputs[table_name] = QueryInput(table_name, projected_schema)
        else:
            registered_columns = dict(existing_input.schema)
            conflicting_columns = [
                (column_name, registered_columns[column_name], data_type)
                for column_name, data_type in projected_schema
                if column_name in registered_columns
                and registered_columns[column_name] != data_type
            ]
            if conflicting_columns:
                conflicts = ", ".join(
                    f"{column_name}: {registered_type!r} != {requested_type!r}"
                    for column_name, registered_type, requested_type in conflicting_columns
                )
                raise ValueError(
                    f"TPC-H query requests conflicting column types for {table_name!r}: "
                    f"{conflicts}"
                )

            added_columns = tuple(
                (column_name, data_type)
                for column_name, data_type in projected_schema
                if column_name not in registered_columns
            )
            if added_columns:
                self._inputs[table_name] = QueryInput(
                    table_name, existing_input.schema + added_columns
                )

        return scan

    def query(
        self,
        plan: dbc.PlanNode,
        *,
        limit: int | None = None,
    ) -> Query:
        """Package a completed plan and an optional post-execution row limit.

        The plan must already contain any required ordering. The limit remains runner metadata
        until DBCompiler provides a plan node that can apply it during execution.
        """
        if not plan.output_columns:
            raise ValueError("TPC-H query must produce at least one output column")
        if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int)):
            raise TypeError("TPC-H query limit must be a positive integer or None")
        if limit is not None and limit < 1:
            raise ValueError("TPC-H query limit must be a positive integer or None")
        return Query(plan, tuple(self._inputs.values()), limit)


QueryFactory = Callable[[QueryBuilder], Query]


def _registered_query_factories() -> dict[int, QueryFactory]:
    if __package__:
        from . import (
            tpch_q1,
            tpch_q2,
            tpch_q3,
            tpch_q4,
            tpch_q5,
            tpch_q6,
            tpch_q7,
            tpch_q8,
            tpch_q9,
            tpch_q10,
            tpch_q12,
            tpch_q14,
            tpch_q15,
            tpch_q17,
            tpch_q19,
            tpch_q20,
            tpch_q21,
        )
    else:
        import tpch_q1
        import tpch_q2
        import tpch_q3
        import tpch_q4
        import tpch_q5
        import tpch_q6
        import tpch_q7
        import tpch_q8
        import tpch_q9
        import tpch_q10
        import tpch_q12
        import tpch_q14
        import tpch_q15
        import tpch_q17
        import tpch_q19
        import tpch_q20
        import tpch_q21

    return {
        1: tpch_q1.build_query,
        2: tpch_q2.build_query,
        3: tpch_q3.build_query,
        4: tpch_q4.build_query,
        5: tpch_q5.build_query,
        6: tpch_q6.build_query,
        7: tpch_q7.build_query,
        8: tpch_q8.build_query,
        9: tpch_q9.build_query,
        10: tpch_q10.build_query,
        12: tpch_q12.build_query,
        14: tpch_q14.build_query,
        15: tpch_q15.build_query,
        17: tpch_q17.build_query,
        19: tpch_q19.build_query,
        20: tpch_q20.build_query,
        21: tpch_q21.build_query,
    }


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def parse_cmd_arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the command line shared by all Python TPC-H queries."""
    registered_queries = sorted(_registered_query_factories())
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "query_number",
        type=int,
        choices=registered_queries,
        help=f"TPC-H query number; currently one of {registered_queries}",
    )
    parser.add_argument(
        "dataset_dir", type=pathlib.Path, help="Directory of TPC-H table parquet files"
    )
    parser.add_argument(
        "reference_dir",
        type=pathlib.Path,
        help="Directory of reference results named q<NN>.parquet",
    )
    parser.add_argument(
        "--num-runs",
        type=_positive_int,
        default=5,
        help="Number of timed executions (default: 5)",
    )
    parser.add_argument(
        "--input-location",
        choices=supported_input_locations,
        default="device",
        help="Read standard Parquet into device memory or stream NVComp-Parquet files",
    )
    parser.add_argument(
        "--num-threads",
        type=_positive_int,
        default=1,
        help="Worker threads driving each query pipeline (default: 1)",
    )
    parser.add_argument(
        "--scan-chunk-rows",
        type=_positive_int,
        default=default_scan_chunk_rows,
        help="Maximum rows per in-memory scan chunk (default: 200000000)",
    )
    return parser.parse_args(argv)


def _to_decimal(value: object) -> Decimal | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, Decimal):
        return value
    if isinstance(value, numbers.Integral):
        return Decimal(int(value))
    if isinstance(value, numbers.Real):
        float_value = float(value)
        if not math.isfinite(float_value):
            return None
        return Decimal(str(value))
    return None


def _cells_match(got: object, expected: object) -> bool:
    if isinstance(got, datetime.datetime) and isinstance(expected, datetime.datetime):
        return got == expected
    if isinstance(got, datetime.date) and isinstance(expected, datetime.date):
        got_date = got.date() if isinstance(got, datetime.datetime) else got
        expected_date = expected.date() if isinstance(expected, datetime.datetime) else expected
        return got_date == expected_date

    got_number = _to_decimal(got)
    expected_number = _to_decimal(expected)
    if got_number is not None and expected_number is not None:
        return abs(got_number - expected_number) <= (
            reference_absolute_tolerance
            + reference_relative_tolerance * abs(expected_number)
        )
    if isinstance(got, numbers.Real) and isinstance(expected, numbers.Real):
        if math.isnan(float(got)) and math.isnan(float(expected)):
            return True
    return bool(got == expected)


def compare_to_reference(df, reference_path: pathlib.Path) -> int:
    """Order-sensitively compare a result against a reference and return mismatch count.

    Numeric cells match within ``0.01 + 0.01 * abs(expected)``. Other cells must match exactly. The
    first ten cell mismatches are printed. Column names are reported but values are compared
    positionally, matching ``scripts/run_queries.py``.
    """
    import pyarrow.parquet as pq

    reference = pq.read_table(reference_path).to_pandas()
    if list(df.columns) != list(reference.columns):
        print(f"column names differ (got {list(df.columns)}, expected {list(reference.columns)})")
    if df.shape[1] != reference.shape[1]:
        print(f"column count mismatch: got {df.shape[1]}, expected {reference.shape[1]}")
        return abs(df.shape[1] - reference.shape[1]) + 1
    if len(df) != len(reference):
        print(f"row count mismatch: got {len(df)}, expected {len(reference)}")
        return abs(len(df) - len(reference)) + 1

    max_listed_mismatches = 10
    num_mismatches = 0
    for column_idx, column_name in enumerate(reference.columns):
        got_column = df.iloc[:, column_idx].tolist()
        expected_column = reference.iloc[:, column_idx].tolist()
        for row_idx, (got, expected) in enumerate(
            zip(got_column, expected_column, strict=True)
        ):
            if not _cells_match(got, expected):
                num_mismatches += 1
                if num_mismatches <= max_listed_mismatches:
                    print(
                        f"mismatch at {column_name}[{row_idx}]: "
                        f"got {got}, expected {expected}"
                    )
    return num_mismatches


def _prepare_query_inputs(
    session: dbc.Session,
    query: Query,
    dataset_dir: pathlib.Path,
    input_location: str,
    soft_row_limit: int,
) -> None:
    for query_input in query.inputs:
        parquet_path = dataset_dir / f"{query_input.table_name}.parquet"
        if input_location == "file":
            session.register_file_table(
                query_input.table_name, query_input.schema, [str(parquet_path)]
            )
        elif input_location == "device":
            session.load_parquet(
                query_input.table_name,
                [str(parquet_path)],
                schema=query_input.schema,
                soft_row_limit=soft_row_limit,
            )
        else:
            raise ValueError(
                f"unsupported input location {input_location!r}; "
                f"choose one of {supported_input_locations}"
            )


def run_query(
    query_number: int,
    dataset_dir: pathlib.Path,
    reference_dir: pathlib.Path,
    num_runs: int = 5,
    input_location: str = "device",
    num_threads: int = 1,
    scan_chunk_rows: int = default_scan_chunk_rows,
    soft_row_limit: int = default_soft_row_limit,
) -> int:
    """Build, benchmark, and verify a TPC-H query.

    ``soft_row_limit`` controls how Parquet row groups are packed into persistent catalog
    partitions when loading data into device memory. ``scan_chunk_rows`` instead controls the
    maximum rows emitted by each in-memory table scan during execution. File-backed scans ignore
    both settings and emit one Parquet row group at a time.

    Args:
        query_number: Number of a supported TPC-H query.
        dataset_dir: Directory containing table files named ``<table>.parquet``.
        reference_dir: Directory containing results named ``q<NN>.parquet``.
        num_runs: Number of timed query executions.
        input_location: ``"device"`` to load standard Parquet into device memory, or ``"file"``
            to stream NVComp-Parquet during execution.
        num_threads: Number of worker threads driving each query pipeline.
        scan_chunk_rows: Maximum rows emitted per in-memory table scan chunk.
        soft_row_limit: Soft upper bound on rows per catalog partition during in-memory loading.

    Returns:
        Zero when the result matches the reference within tolerance; one when the reference is
        missing or the result does not match.

    Raises:
        ValueError: If the query or input location is unsupported, or a numeric option is less
            than one.
        RuntimeError: If the requested executions produce no result.
    """
    factories = _registered_query_factories()
    if query_number not in factories:
        raise ValueError(
            f"TPC-H query {query_number} is not implemented; choose one of {sorted(factories)}"
        )
    if num_runs < 1:
        raise ValueError("num_runs must be at least 1")
    if input_location not in supported_input_locations:
        raise ValueError(
            f"unsupported input location {input_location!r}; "
            f"choose one of {supported_input_locations}"
        )
    if num_threads < 1:
        raise ValueError("num_threads must be at least 1")
    if scan_chunk_rows < 1:
        raise ValueError("scan_chunk_rows must be at least 1")
    if soft_row_limit < 1:
        raise ValueError("soft_row_limit must be at least 1")

    reference_path = reference_dir / f"q{query_number:02d}.parquet"
    if not reference_path.is_file():
        print(f"no reference file at {reference_path}", file=sys.stderr)
        return 1

    session = dbc.Session()
    query = factories[query_number](QueryBuilder())
    _prepare_query_inputs(session, query, dataset_dir, input_location, soft_row_limit)

    jit_start = time.perf_counter()
    compiled = session.compile(query.plan)
    jit_ms = 1e3 * (time.perf_counter() - jit_start)

    exec_ms: list[float] = []
    result: dbc.Table | None = None
    for _run_idx in range(num_runs):
        run_start = time.perf_counter()
        result = compiled.execute(chunk_size=scan_chunk_rows, num_threads=num_threads)
        exec_ms.append(1e3 * (time.perf_counter() - run_start))

    print(f"jit_ms={jit_ms:.3f}")
    print("exec_ms=" + ",".join(f"{sample:.3f}" for sample in exec_ms))
    print(f"exec_ms_min={min(exec_ms):.3f}")

    if result is None:
        raise RuntimeError("query execution produced no result")
    dataframe = result.to_cudf(query.output_columns)
    if query.limit is not None:
        dataframe = dataframe.head(query.limit)
    dataframe = dataframe.to_pandas()

    num_mismatches = compare_to_reference(dataframe, reference_path)
    if num_mismatches:
        print(f"verification FAILED: {num_mismatches} cell(s) differ beyond tolerance")
        return 1
    print("verification PASSED: matches reference within tolerance")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_cmd_arguments(argv)
    return run_query(
        query_number=args.query_number,
        dataset_dir=args.dataset_dir,
        reference_dir=args.reference_dir,
        num_runs=args.num_runs,
        input_location=args.input_location,
        num_threads=args.num_threads,
        scan_chunk_rows=args.scan_chunk_rows,
    )


if __name__ == "__main__":
    sys.exit(main())
