# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Execute the TPC-H SQL files on one GPU and compare ordered results to Parquet references."""

import argparse
import traceback
from decimal import Decimal
from pathlib import Path

import dbcompiler as dbc
import pyarrow as pa
import pyarrow.parquet as pq

from queries import tpch


def load_query(number: int, scale_factor: float) -> str:
    """Read a query, setting Q11's inverse fraction to 10000 times the scale factor."""
    sql = (Path(__file__).parent / "sql" / f"q{number:02d}.sql").read_text()
    if number != 11:
        return sql

    factor = Decimal(str(scale_factor))
    if not factor.is_finite() or factor <= 0:
        raise ValueError("scale_factor must be finite and positive")
    default_comparison = "* 10000 >"
    if sql.count(default_comparison) != 1:
        raise ValueError("expected one SF1 threshold comparison in q11.sql")
    inverse_fraction = (factor * 10_000).normalize()
    return sql.replace(default_comparison, f"* {inverse_fraction:f} >")


def check_result(actual, expected):
    if actual.column_names != expected.column_names or actual.num_rows != expected.num_rows:
        raise AssertionError(
            f"Got {actual.num_rows} rows and columns {actual.column_names}, "
            f"expected {expected.num_rows} rows and columns {expected.column_names}"
        )
    for name in expected.column_names:
        column = actual[name]
        if pa.types.is_timestamp(column.type) and pa.types.is_date(expected[name].type):
            column = column.cast(expected[name].type, safe=True)
        for row_idx, (value, reference) in enumerate(zip(column.to_pylist(), expected[name].to_pylist())):
            if value != reference:
                raise AssertionError(f"Row {row_idx}, column {name}: {value!r} != {reference!r}")


def execute_query(sql, inputs, dataset, reference):
    session = dbc.Session(gpus=[0], pool_percent_of_total_memory=85, device_cache_percent_of_pool=0)
    tpch.prepare_inputs(session, inputs, dataset, "device", "compressed", tpch.default_soft_row_limit)
    session.maintain_dictionaries()

    plan = session.plan_sql(sql)
    compiled = session.compile(plan)
    result = compiled.execute(gpu=0, num_instances=1, num_threads=1)
    actual = result.to_cudf(plan.result_column_names, row_limit=None).to_arrow()
    expected = pq.read_table(reference)
    check_result(actual, expected)
    return actual.num_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("references", type=Path)
    parser.add_argument("--scale-factor", required=True, type=float)
    parser.add_argument(
        "--queries", nargs="+", type=int, choices=tpch.query_numbers, default=tpch.query_numbers
    )
    args = parser.parse_args()

    factories = tpch.registered_query_factories()
    failures = []
    for number in args.queries:
        label = f"Q{number:02d}"
        print(f"Executing {label}", flush=True)
        try:
            # Reuse only the handwritten query's input columns. The SQL determines the plan.
            builder = tpch.make_query_builder(
                number, compression="compressed", scale_factor=args.scale_factor
            )
            inputs = factories[number](builder).inputs
            count = execute_query(
                load_query(number, args.scale_factor), inputs, args.dataset,
                tpch.reference_file(args.references, number),
            )
            print(f"{label} passed ({count} rows)", flush=True)
        except Exception:
            failures.append(label)
            print(f"{label} failed", flush=True)
            traceback.print_exc()
    if failures:
        raise SystemExit("Failed: " + ", ".join(failures))


if __name__ == "__main__":
    main()
