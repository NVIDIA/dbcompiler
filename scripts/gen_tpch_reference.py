#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate TPC-H reference results with DuckDB.

Loads the eight TPC-H tables from ``<table>.parquet`` or ``<table>/*.parquet`` and runs the
official query texts shipped in DuckDB's ``tpch`` extension. Each result is written to both CSV
and Parquet so it can be diffed against GPU implementations.

Q11 is the one query whose text depends on the scale factor: its FRACTION substitution parameter
is 0.0001 / SF, but DuckDB ships the SF1 value. Pass ``--scale-factor`` so Q11 uses the right one.
"""

from __future__ import annotations

import argparse
import sys
from decimal import Decimal
from pathlib import Path

import duckdb

from tpch_dataset import table_parquet_paths, tpch_tables

all_query_ids = tuple(range(1, 23))

# TPC-H Q11 with two deliberate changes to the DuckDB text. FRACTION follows the specification
# (0.0001 / SF) instead of DuckDB's hard-coded SF1 value, which yields an empty result at SF100.
# Compare value * (10000 * SF) > total to avoid a rounded reciprocal whose many decimal digits
# can overflow DuckDB's decimal multiplication or change the strict comparison at the threshold.
# The ORDER BY adds ps_partkey as a tie-break because the official ordering by value alone leaves
# rows with equal values in unspecified order, and the GPU runner compares results positionally.
q11_query_template = """
SELECT
    ps_partkey,
    sum(ps_supplycost * ps_availqty) AS value
FROM
    partsupp,
    supplier,
    nation
WHERE
    ps_suppkey = s_suppkey
    AND s_nationkey = n_nationkey
    AND n_name = 'GERMANY'
GROUP BY
    ps_partkey
HAVING
    sum(ps_supplycost * ps_availqty) * {inverse_fraction} > (
        SELECT
            sum(ps_supplycost * ps_availqty)
        FROM
            partsupp,
            supplier,
            nation
        WHERE
            ps_suppkey = s_suppkey
            AND s_nationkey = n_nationkey
            AND n_name = 'GERMANY')
ORDER BY
    value DESC,
    ps_partkey DESC
"""


def q11_query_text(scale_factor: float) -> str:
    """Return Q11 with the HAVING comparison scaled by 10000 * scale_factor."""
    decimal_scale_factor = Decimal(str(scale_factor))
    if not decimal_scale_factor.is_finite() or decimal_scale_factor <= 0:
        raise ValueError("scale_factor must be finite and positive")
    inverse_fraction = (decimal_scale_factor * 10_000).normalize()
    return q11_query_template.format(inverse_fraction=format(inverse_fraction, "f"))


def escape_sql_string(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def parse_query_ids(spec: str) -> list[int]:
    query_ids: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_str, hi_str = part.split("-", 1)
            lo, hi = int(lo_str), int(hi_str)
            if lo > hi:
                raise ValueError(f"invalid range: {part}")
            query_ids.extend(range(lo, hi + 1))
        else:
            query_ids.append(int(part))
    for query_id in query_ids:
        if query_id not in all_query_ids:
            raise ValueError(f"query id {query_id} is not in 1..22")
    seen: set[int] = set()
    unique: list[int] = []
    for query_id in query_ids:
        if query_id not in seen:
            seen.add(query_id)
            unique.append(query_id)
    return unique


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "dataset_dir",
        type=Path,
        help="Directory containing single-file or partitioned TPC-H tables",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=Path("ref_results"),
        help="Directory to write CSV and Parquet results (default: ref_results)",
    )
    parser.add_argument(
        "-q",
        "--queries",
        type=str,
        default=None,
        help="Queries to run, e.g. '4,6' or '1-5,7'. Default: all 22.",
    )
    parser.add_argument(
        "--scale-factor",
        type=float,
        required=True,
        help="TPC-H scale factor of the dataset; only Q11's FRACTION depends on it",
    )
    parser.add_argument("--threads", type=int, default=None, help="DuckDB worker threads")
    parser.add_argument("--memory-limit", default=None, help="DuckDB memory limit, e.g. 600GB")
    parser.add_argument("--temp-directory", type=Path, default=None,
                        help="Directory for DuckDB spill files; use a large shared filesystem")
    args = parser.parse_args()
    if args.threads is not None and args.threads < 1:
        parser.error("--threads must be positive")
    q11_query_text(args.scale_factor)

    if not args.dataset_dir.is_dir():
        print(f"error: dataset directory does not exist: {args.dataset_dir}", file=sys.stderr)
        return 1

    try:
        table_paths = {table: table_parquet_paths(args.dataset_dir, table) for table in tpch_tables}
    except (ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    try:
        query_ids = parse_query_ids(args.queries) if args.queries else list(all_query_ids)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    args.output_dir.mkdir(parents=True, exist_ok=True)

    config = {}
    if args.threads is not None:
        config["threads"] = args.threads
    if args.memory_limit is not None:
        config["memory_limit"] = args.memory_limit
    if args.temp_directory is not None:
        args.temp_directory.mkdir(parents=True, exist_ok=True)
        config["temp_directory"] = str(args.temp_directory.resolve())
    con = duckdb.connect(config=config)
    con.execute("INSTALL tpch")
    con.execute("LOAD tpch")

    for table in tpch_tables:
        con.from_parquet(table_paths[table]).create_view(table)

    queries = {
        row[0]: row[1]
        for row in con.execute("SELECT query_nr, query FROM tpch_queries()").fetchall()
    }

    for query_id in query_ids:
        query_text = (
            q11_query_text(args.scale_factor) if query_id == 11 else queries[query_id]
        ).strip().rstrip(";")
        csv_path = (args.output_dir / f"q{query_id:02d}.csv").resolve()
        parquet_path = (args.output_dir / f"q{query_id:02d}.parquet").resolve()

        print(f"Running TPC-H Q{query_id} -> {csv_path.name}, {parquet_path.name}", flush=True)
        # Compute the query once, then export the same ordered result in both formats.
        con.execute(f"CREATE TEMP TABLE reference_result AS {query_text}")
        csv_temporary = csv_path.with_suffix(".csv.inprogress")
        parquet_temporary = parquet_path.with_suffix(".parquet.inprogress")
        con.execute(
            f"COPY reference_result TO {escape_sql_string(str(csv_temporary))} "
            "(FORMAT CSV, HEADER, DELIMITER ',')"
        )
        con.execute(
            f"COPY reference_result TO {escape_sql_string(str(parquet_temporary))} (FORMAT PARQUET)"
        )
        csv_temporary.replace(csv_path)
        parquet_temporary.replace(parquet_path)
        con.execute("DROP TABLE reference_result")

    con.close()

    return 0


if __name__ == "__main__":
    sys.exit(main())
