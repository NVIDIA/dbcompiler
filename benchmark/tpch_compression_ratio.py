# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

"""Report retained-memory compression ratios for columns used by the 22 TPC-H queries.

Each column is loaded once with the dense layout and, when its canonical layout is encoded, once
with the residency-specific encoding declared in ``tpch.py``. Loading one projection at a time
keeps peak memory independent of the number of columns in a table. The reported ratio is dense
payload bytes divided by encoded payload bytes.

Usage:
    DBCOMPILER_HOST_POOL_BYTES=32G python benchmark/tpch_compression_ratio.py <dataset_dir> [options]
"""

from __future__ import annotations

import argparse
import csv
import math
import pathlib
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import groupby

import dbcompiler as dbc

# The canonical schema stays beside the query runner rather than being duplicated here.
queries_dir = pathlib.Path(__file__).resolve().parents[1] / "queries"
sys.path.insert(0, str(queries_dir))

import tpch  # noqa: E402


supported_residencies = ("device", "host")
supported_output_formats = ("table", "csv")
default_pool_percent_of_total_memory = 90
columns_unused_by_queries = {
    "lineitem": frozenset(("l_linenumber", "l_comment")),
    "orders": frozenset(("o_clerk",)),
    "part": frozenset(("p_comment",)),
    "partsupp": frozenset(("ps_comment",)),
    "nation": frozenset(("n_comment",)),
    "region": frozenset(("r_comment",)),
}


def query_columns(identifier: dbc.DataType) -> dict[str, dict[str, tpch.TableColumn]]:
    """Return the canonical TPC-H columns referenced by at least one of the 22 queries."""
    return {
        table_name: {
            column_name: column
            for column_name, column in columns.items()
            if column_name not in columns_unused_by_queries.get(table_name, ())
        }
        for table_name, columns in tpch.table_columns(identifier).items()
    }


@dataclass(frozen=True)
class StorageBreakdown:
    """Payload bytes retained by the constituent streams of one column."""

    value_bytes: int
    varlen_bytes: int
    position_list_bytes: int
    validity_bytes: int

    @classmethod
    def from_stats(cls, stats: dbc.ColumnStorageStats) -> StorageBreakdown:
        return cls(
            value_bytes=stats["value_bytes"],
            varlen_bytes=stats["varlen_bytes"],
            position_list_bytes=stats["position_list_bytes"],
            validity_bytes=stats["validity_bytes"],
        )

    @property
    def total_bytes(self) -> int:
        return (
            self.value_bytes
            + self.varlen_bytes
            + self.position_list_bytes
            + self.validity_bytes
        )


@dataclass(frozen=True)
class CompressionResult:
    """Dense and canonical storage measurements for one TPC-H column."""

    table_name: str
    column_name: str
    encoding: str
    num_rows: int
    num_partitions: int
    plain: StorageBreakdown
    encoded: StorageBreakdown

    @property
    def compression_ratio(self) -> float:
        if self.encoded.total_bytes == 0:
            return 1.0 if self.plain.total_bytes == 0 else math.inf
        return self.plain.total_bytes / self.encoded.total_bytes


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def _percent(text: str) -> int:
    value = int(text)
    if value < 1 or value > 100:
        raise argparse.ArgumentTypeError("must be between 1 and 100")
    return value


def parse_cmd_arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the compression-ratio benchmark command line."""
    table_names = tuple(query_columns(dbc.int64()))
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "dataset_dir", type=pathlib.Path, help="Directory of standard TPC-H Parquet files"
    )
    parser.add_argument(
        "--residency",
        choices=supported_residencies,
        default="device",
        help="Resolve and load the canonical device or host layout (default: device)",
    )
    parser.add_argument(
        "--scan-chunk-rows",
        dest="soft_row_limit",
        type=_positive_int,
        default=tpch.default_soft_row_limit,
        help=(
            "Soft upper bound on rows per catalog partition; must match the query benchmark for "
            "directly comparable ratios (default: 200000000)"
        ),
    )
    parser.add_argument(
        "--pool-percent-of-total-memory",
        type=_percent,
        default=default_pool_percent_of_total_memory,
        help="Share of total device memory assigned to the benchmark session (default: 90)",
    )
    parser.add_argument(
        "--table",
        action="append",
        choices=table_names,
        help="Measure only this table; may be repeated (default: all tables)",
    )
    parser.add_argument(
        "--output-format",
        choices=supported_output_formats,
        default="table",
        help="Human-readable table or machine-readable CSV (default: table)",
    )
    return parser.parse_args(argv)


def _one_column_stats(stats: dbc.TableStorageStats, column_name: str) -> StorageBreakdown:
    columns = stats["columns"]
    if len(columns) != 1 or columns[0]["name"] != column_name:
        raise RuntimeError(
            f"storage statistics for {column_name!r} did not contain exactly that column"
        )
    return StorageBreakdown.from_stats(columns[0])


def measure_column(
    session: dbc.Session,
    parquet_path: pathlib.Path,
    table_name: str,
    column_name: str,
    column: tpch.TableColumn,
    residency: str,
    soft_row_limit: int,
) -> CompressionResult:
    """Load and measure one column in its dense and canonical layouts."""
    plain_encoding = column.resolve_encoding("plain", residency)
    plain_stats = _load_column_stats(
        session,
        "plain",
        parquet_path,
        column_name,
        column,
        plain_encoding,
        residency,
        soft_row_limit,
    )
    plain = _one_column_stats(plain_stats, column_name)

    encoded_encoding = column.resolve_encoding("compressed", residency)
    encoding_name = column.encoding.resolve(residency)
    if encoded_encoding.is_encoded:
        encoded_stats = _load_column_stats(
            session,
            "encoded",
            parquet_path,
            column_name,
            column,
            encoded_encoding,
            residency,
            soft_row_limit,
        )
        if (
            encoded_stats["num_rows"] != plain_stats["num_rows"]
            or encoded_stats["num_partitions"] != plain_stats["num_partitions"]
        ):
            raise RuntimeError(
                f"plain and encoded loads of {table_name}.{column_name} have different shapes"
            )
        encoded = _one_column_stats(encoded_stats, column_name)
    else:
        encoded = plain

    return CompressionResult(
        table_name=table_name,
        column_name=column_name,
        encoding=encoding_name,
        num_rows=plain_stats["num_rows"],
        num_partitions=plain_stats["num_partitions"],
        plain=plain,
        encoded=encoded,
    )


def _load_column_stats(
    session: dbc.Session,
    catalog_name: str,
    parquet_path: pathlib.Path,
    column_name: str,
    column: tpch.TableColumn,
    encoding: dbc.ColumnEncoding,
    residency: str,
    soft_row_limit: int,
) -> dbc.TableStorageStats:
    """Load one projection, capture its storage statistics, and release it."""
    session.register_table(catalog_name, [(column_name, column.data_type, encoding)])
    try:
        session.load_parquet(
            catalog_name,
            [str(parquet_path)],
            soft_row_limit=soft_row_limit,
            residency=residency,
        )
        return session.table_storage_stats(catalog_name)
    finally:
        session.unregister_table(catalog_name)


def measure_all_columns(
    dataset_dir: pathlib.Path,
    table_names: Sequence[str],
    residency: str,
    soft_row_limit: int,
    pool_percent_of_total_memory: int,
) -> list[CompressionResult]:
    """Measure every query-referenced column of the selected canonical TPC-H tables."""
    schemas = query_columns(dbc.int64())
    num_columns = sum(len(schemas[table_name]) for table_name in table_names)
    session = dbc.Session(
        pool_percent_of_total_memory=pool_percent_of_total_memory,
        device_cache_percent_of_pool=0,
    )
    results: list[CompressionResult] = []
    measurement_idx = 0
    for table_name in table_names:
        parquet_path = dataset_dir / f"{table_name}.parquet"
        for column_name, column in schemas[table_name].items():
            measurement_idx += 1
            encoding_name = column.encoding.resolve(residency)
            print(
                f"[{measurement_idx}/{num_columns}] measuring "
                f"{table_name}.{column_name} as {encoding_name}",
                file=sys.stderr,
                flush=True,
            )
            results.append(
                measure_column(
                    session,
                    parquet_path,
                    table_name,
                    column_name,
                    column,
                    residency,
                    soft_row_limit,
                )
            )
    return results


def _ratio(plain_bytes: int, encoded_bytes: int) -> float:
    if encoded_bytes == 0:
        return 1.0 if plain_bytes == 0 else math.inf
    return plain_bytes / encoded_bytes


def _format_float(value: float, suffix: str = "") -> str:
    return f"{value:.2f}{suffix}" if math.isfinite(value) else f"{value}{suffix}"


def _result_row(result: CompressionResult) -> list[str]:
    return [
        result.table_name,
        result.column_name,
        result.encoding,
        f"{result.num_rows:,}",
        str(result.num_partitions),
        f"{result.plain.total_bytes:,}",
        f"{result.encoded.total_bytes:,}",
        _format_float(result.compression_ratio, "x"),
    ]


def _total_row(label: str, results: Sequence[CompressionResult]) -> list[str]:
    plain_bytes = sum(result.plain.total_bytes for result in results)
    encoded_bytes = sum(result.encoded.total_bytes for result in results)
    return [
        label,
        "TOTAL",
        "",
        "",
        "",
        f"{plain_bytes:,}",
        f"{encoded_bytes:,}",
        _format_float(_ratio(plain_bytes, encoded_bytes), "x"),
    ]


def print_table(results: Sequence[CompressionResult]) -> None:
    """Print column measurements followed by weighted table and grand totals."""
    headers = [
        "table",
        "column",
        "encoding",
        "rows",
        "parts",
        "plain bytes",
        "stored bytes",
        "ratio",
    ]
    rows: list[list[str]] = []
    for table_name, table_group in groupby(results, key=lambda result: result.table_name):
        table_results = list(table_group)
        rows.extend(_result_row(result) for result in table_results)
        rows.append(_total_row(table_name, table_results))
    rows.append(_total_row("ALL", results))

    widths = [
        max(len(header), *(len(row[column_idx]) for row in rows))
        for column_idx, header in enumerate(headers)
    ]
    print("  ".join(header.ljust(widths[column_idx]) for column_idx, header in enumerate(headers)))
    print("  ".join("-" * width for width in widths))
    for row in rows:
        print(
            "  ".join(
                value.ljust(widths[column_idx])
                if column_idx < 3
                else value.rjust(widths[column_idx])
                for column_idx, value in enumerate(row)
            )
        )
    print("\nratio = plain bytes / stored bytes; totals are ratios of byte sums")


def print_csv(results: Sequence[CompressionResult]) -> None:
    """Print exact per-column measurements as CSV."""
    writer = csv.writer(sys.stdout)
    writer.writerow(
        [
            "table",
            "column",
            "encoding",
            "rows",
            "partitions",
            "plain_value_bytes",
            "plain_varlen_bytes",
            "plain_position_list_bytes",
            "plain_validity_bytes",
            "plain_bytes",
            "encoded_value_bytes",
            "encoded_varlen_bytes",
            "encoded_position_list_bytes",
            "encoded_validity_bytes",
            "encoded_bytes",
            "compression_ratio",
        ]
    )
    for result in results:
        writer.writerow(
            [
                result.table_name,
                result.column_name,
                result.encoding,
                result.num_rows,
                result.num_partitions,
                result.plain.value_bytes,
                result.plain.varlen_bytes,
                result.plain.position_list_bytes,
                result.plain.validity_bytes,
                result.plain.total_bytes,
                result.encoded.value_bytes,
                result.encoded.varlen_bytes,
                result.encoded.position_list_bytes,
                result.encoded.validity_bytes,
                result.encoded.total_bytes,
                result.compression_ratio,
            ]
        )


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_cmd_arguments(argv)
    schemas = query_columns(dbc.int64())
    table_names = list(dict.fromkeys(args.table)) if args.table is not None else list(schemas)
    missing_paths = [
        args.dataset_dir / f"{table_name}.parquet"
        for table_name in table_names
        if not (args.dataset_dir / f"{table_name}.parquet").is_file()
    ]
    if missing_paths:
        print(
            "missing TPC-H Parquet file(s): " + ", ".join(str(path) for path in missing_paths),
            file=sys.stderr,
        )
        return 1

    results = measure_all_columns(
        args.dataset_dir,
        table_names,
        args.residency,
        args.soft_row_limit,
        args.pool_percent_of_total_memory,
    )
    if args.output_format == "csv":
        print_csv(results)
    else:
        print_table(results)
    return 0


if __name__ == "__main__":
    sys.exit(main())
