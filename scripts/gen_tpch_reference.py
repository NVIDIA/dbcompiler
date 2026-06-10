#!/usr/bin/env python3
"""Generate TPC-H reference results with DuckDB.

Loads the eight TPC-H tables from a directory of parquet files (one file per
table, e.g. ``lineitem.parquet``) and runs the official query texts shipped in
DuckDB's ``tpch`` extension. Each result is written to both CSV and Parquet so
it can be diffed against GPU implementations.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import duckdb


tpch_tables = (
    "customer",
    "lineitem",
    "nation",
    "orders",
    "part",
    "partsupp",
    "region",
    "supplier",
)

all_query_ids = tuple(range(1, 23))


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
        help="Directory containing the eight TPC-H parquet files",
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
    args = parser.parse_args()

    if not args.dataset_dir.is_dir():
        print(f"error: dataset directory does not exist: {args.dataset_dir}", file=sys.stderr)
        return 1

    missing = [t for t in tpch_tables if not (args.dataset_dir / f"{t}.parquet").exists()]
    if missing:
        print(
            f"error: missing parquet files in {args.dataset_dir}: {', '.join(missing)}",
            file=sys.stderr,
        )
        return 1

    try:
        query_ids = parse_query_ids(args.queries) if args.queries else list(all_query_ids)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    args.output_dir.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect()
    con.execute("INSTALL tpch")
    con.execute("LOAD tpch")

    for table in tpch_tables:
        path = (args.dataset_dir / f"{table}.parquet").resolve()
        con.execute(f"CREATE VIEW {table} AS SELECT * FROM read_parquet({escape_sql_string(str(path))})")

    queries = {
        row[0]: row[1]
        for row in con.execute("SELECT query_nr, query FROM tpch_queries()").fetchall()
    }

    for query_id in query_ids:
        query_text = queries[query_id].rstrip().rstrip(";")
        csv_path = (args.output_dir / f"q{query_id:02d}.csv").resolve()
        parquet_path = (args.output_dir / f"q{query_id:02d}.parquet").resolve()

        print(f"Running TPC-H Q{query_id} -> {csv_path.name}, {parquet_path.name}")
        con.execute(
            f"COPY ({query_text}) TO {escape_sql_string(str(csv_path))} "
            "(FORMAT CSV, HEADER, DELIMITER ',')"
        )
        con.execute(
            f"COPY ({query_text}) TO {escape_sql_string(str(parquet_path))} (FORMAT PARQUET)"
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
