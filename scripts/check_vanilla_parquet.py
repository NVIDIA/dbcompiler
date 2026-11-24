#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check that vanilla Parquet files written by ``parquet_writer --format=vanilla`` reproduce their
source files in vanilla readers, and that their footers follow the vanilla Parquet profile.

Every converted file is compared with the source file of the same name. The checks are:

* ``footer``: the profile marker, the source's field IDs, one row group per nonempty source row
  group with the same row counts, column chunks that start on 4096-byte boundaries, only the
  profile's encodings and codecs, one encoding per chunk, and an offset index and statistics for
  every chunk. The size statistics of string chunks are not checked because pyarrow does not
  expose them.
* ``pyarrow``: each row group read with ``pyarrow.parquet`` equals the source row group in column
  names, nullability, types and values. A nullable column without nulls matches a non-nullable one.
  The source footer may carry an Arrow schema that asks for string views, so string views count as
  strings. Schema and field metadata are ignored, since the footer check compares field IDs.
* ``duckdb``: ``read_parquet`` gives the same column types, the same row count, and the same
  order-sensitive fingerprint, the sum of a hash of every row and its row number.
* ``cudf``: each row group read with ``cudf.read_parquet`` equals the source row group, compared
  the same way after conversion to Arrow.

Usage: python -I check_vanilla_parquet.py [--readers footer,pyarrow,duckdb,cudf] <source> <converted>

``source`` and ``converted`` are either two files or two directories. Two directories must hold the
same ``*.parquet`` files, including partitioned tables in subdirectories, because a query run loads
every part of a table, and each file is checked against the file at the same relative path. A file
under only one of the directories fails the ``files`` check.
"""
import argparse
import glob
import sys
import time
from pathlib import Path

profile_key = "dbcompiler.parquet_profile"
profile_version = "vanilla-gpu-1"
column_chunk_alignment = 4096
data_encodings = {"RLE_DICTIONARY", "DELTA_BINARY_PACKED", "DELTA_LENGTH_BYTE_ARRAY"}
all_readers = ["footer", "pyarrow", "duckdb", "cudf"]


def nonempty_row_groups(metadata):
    return [idx for idx in range(metadata.num_row_groups) if metadata.row_group(idx).num_rows > 0]


def field_ids(metadata):
    """The field ID of every column, or None for a column without one."""
    ids = []
    for field in metadata.schema.to_arrow_schema():
        field_id = (field.metadata or {}).get(b"PARQUET:field_id")
        ids.append(None if field_id is None else int(field_id))
    return ids


def check_footer(source_path, converted_path):
    import pyarrow.parquet as pq

    problems = []
    source = pq.ParquetFile(source_path).metadata
    converted = pq.ParquetFile(converted_path).metadata
    key_value = converted.metadata or {}
    if key_value.get(profile_key.encode()) != profile_version.encode():
        problems.append(f"profile marker is {key_value.get(profile_key.encode())!r}")
    if field_ids(converted) != field_ids(source):
        problems.append(f"field IDs {field_ids(converted)}, source has {field_ids(source)}")
    if converted.num_rows != source.num_rows:
        problems.append(f"{converted.num_rows} rows, source has {source.num_rows}")
    source_counts = [source.row_group(idx).num_rows for idx in nonempty_row_groups(source)]
    converted_counts = [converted.row_group(idx).num_rows for idx in range(converted.num_row_groups)]
    if converted_counts != source_counts:
        problems.append(f"row group sizes {converted_counts}, source has {source_counts}")
    for row_group_idx in range(converted.num_row_groups):
        row_group = converted.row_group(row_group_idx)
        for col_idx in range(row_group.num_columns):
            chunk = row_group.column(col_idx)
            where = f"row group {row_group_idx} column {chunk.path_in_schema}"
            start = chunk.dictionary_page_offset if chunk.has_dictionary_page else chunk.data_page_offset
            if start % column_chunk_alignment != 0:
                problems.append(f"{where} starts at {start}, not on a 4096-byte boundary")
            encodings = set(chunk.encodings)
            used = encodings & data_encodings
            allowed = {"PLAIN", "RLE_DICTIONARY"} if chunk.has_dictionary_page else used
            if len(used) != 1 or encodings != allowed:
                problems.append(f"{where} uses encodings {sorted(encodings)}")
            if chunk.compression not in ("SNAPPY", "UNCOMPRESSED"):
                problems.append(f"{where} uses codec {chunk.compression}")
            if not chunk.has_offset_index:
                problems.append(f"{where} has no offset index")
            if not chunk.is_stats_set or not chunk.statistics.has_min_max:
                problems.append(f"{where} has no min and max statistics")
    return problems


def compare_row_groups(source_path, converted_path, read_row_group, equal):
    import pyarrow.parquet as pq

    problems = []
    source_groups = nonempty_row_groups(pq.ParquetFile(source_path).metadata)
    for converted_idx, source_idx in enumerate(source_groups):
        expected = read_row_group(source_path, source_idx)
        actual = read_row_group(converted_path, converted_idx)
        problem = equal(actual, expected)
        if problem:
            problems.append(f"row group {converted_idx}: {problem}")
    return problems


def normalize_table(table):
    """Drops schema metadata, turns string views into strings, and marks every column without nulls
    as non-nullable. The writer stores every column as REQUIRED, so a nullable source column without
    nulls must match its non-nullable copy."""
    import pyarrow as pa

    fields = []
    for field, column in zip(table.schema, table.columns):
        field_type = pa.string() if field.type == pa.string_view() else field.type
        nullable = field.nullable and column.null_count > 0
        fields.append(pa.field(field.name, field_type, nullable))
    return table.cast(pa.schema(fields))


def equal_tables(actual, expected):
    actual = normalize_table(actual)
    expected = normalize_table(expected)
    if actual.schema != expected.schema:
        return f"schema {actual.schema}, expected {expected.schema}"
    for name in expected.column_names:
        if not actual.column(name).equals(expected.column(name)):
            return f"column {name} differs"
    return None


def check_pyarrow(source_path, converted_path):
    import pyarrow.parquet as pq

    def read_row_group(path, row_group_idx):
        return pq.ParquetFile(path).read_row_group(row_group_idx)

    return compare_row_groups(source_path, converted_path, read_row_group, equal_tables)


def literal_path(path):
    """cuDF and DuckDB treat a file path as a glob pattern, so part[1].parquet would read
    part1.parquet, and star*.parquet every file that starts with star. This puts each of *, ? and
    [ in brackets, which both readers match literally."""
    return glob.escape(str(path))


def check_cudf(source_path, converted_path):
    import cudf

    def read_row_group(path, row_group_idx):
        return cudf.read_parquet(literal_path(path), row_groups=[row_group_idx]).to_arrow()

    return compare_row_groups(source_path, converted_path, read_row_group, equal_tables)


def duckdb_identifier(name):
    """Quotes a column name for DuckDB SQL."""
    return '"' + name.replace('"', '""') + '"'


def duckdb_string(text):
    """Quotes text as a DuckDB SQL string literal."""
    return "'" + text.replace("'", "''") + "'"


def check_duckdb(source_path, converted_path):
    import duckdb

    connection = duckdb.connect()

    def run(query, path):
        # DuckDB globs even a bound path, so binding alone does not make it literal.
        return connection.execute(query, [literal_path(path)]).fetchall()

    def describe(path):
        rows = run("DESCRIBE SELECT * FROM read_parquet(?)", path)
        return [(row[0], row[1]) for row in rows]

    def fingerprint(path, columns):
        hashed = ", ".join(["file_row_number"] + [duckdb_identifier(name) for name, _ in columns])
        query = (f"SELECT count(*), sum(hash({hashed})::HUGEINT) "
                 "FROM read_parquet(?, file_row_number = true)")
        return run(query, path)[0]

    def fingerprint_by_field_id(path, columns_by_id):
        # DuckDB 1.5 fails internally when file_row_number is combined with a field ID map, so this
        # sum of row hashes ignores row order. The fingerprint above already checks the order.
        entries = ", ".join(
            f"{field_id}: {{name: {duckdb_string(name)}, type: {duckdb_string(column_type)}, "
            "default_value: NULL}"
            for field_id, name, column_type in columns_by_id)
        hashed = ", ".join(duckdb_identifier(name) for _, name, _ in columns_by_id)
        query = (f"SELECT count(*), sum(hash({hashed})::HUGEINT) "
                 f"FROM read_parquet(?, schema = map {{{entries}}})")
        return run(query, path)[0]

    expected_columns = describe(source_path)
    actual_columns = describe(converted_path)
    if actual_columns != expected_columns:
        return [f"columns {actual_columns}, expected {expected_columns}"]
    expected = fingerprint(source_path, expected_columns)
    actual = fingerprint(converted_path, expected_columns)
    if actual != expected:
        return [f"row count and fingerprint {actual}, expected {expected}"]

    # The first row of parquet_schema is the root of the schema.
    source_ids = run("SELECT field_id FROM parquet_schema(?)", source_path)[1:]
    columns_by_id = [(field_id, name, column_type)
                     for (field_id,), (name, column_type) in zip(source_ids, expected_columns)
                     if field_id is not None]
    if columns_by_id:
        expected = fingerprint_by_field_id(source_path, columns_by_id)
        actual = fingerprint_by_field_id(converted_path, columns_by_id)
        if actual != expected:
            return [f"read by field ID, row count and fingerprint {actual}, expected {expected}"]
    return []


checks = {
    "footer": check_footer,
    "pyarrow": check_pyarrow,
    "duckdb": check_duckdb,
    "cudf": check_cudf,
}


def file_pairs(source, converted):
    """Returns (name, source file, converted file) triples, where the name is the relative path so
    that parts of different tables stay distinguishable in the report. For two directories, a file
    under only one of them still gets a triple, so that it can be reported as missing from the
    other."""
    if not converted.is_dir():
        return [(converted.name, source, converted)]
    if not source.is_dir():
        raise SystemExit(f"{converted} is a directory, but {source} is not")
    relative_paths = set()
    for directory in (source, converted):
        relative_paths.update(path.relative_to(directory) for path in directory.rglob("*.parquet"))
    if not relative_paths:
        raise SystemExit(f"no Parquet files in {source} or {converted}")
    return [(str(path), source / path, converted / path) for path in sorted(relative_paths)]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--readers", default=",".join(all_readers),
                        help="comma-separated checks to run (default: all)")
    parser.add_argument("source", type=Path)
    parser.add_argument("converted", type=Path)
    arguments = parser.parse_args()
    readers = arguments.readers.split(",")
    unknown = set(readers) - set(all_readers)
    if unknown:
        raise SystemExit(f"unknown checks: {sorted(unknown)}")

    failures = 0
    for name, source_path, converted_path in file_pairs(arguments.source, arguments.converted):
        missing = [path for path in (source_path, converted_path) if not path.is_file()]
        if missing:
            print(f"{name:20} {'files':8} FAILED", flush=True)
            for path in missing:
                print(f"    {path} does not exist")
            failures += 1
            continue
        for reader in readers:
            start = time.monotonic()
            try:
                problems = checks[reader](source_path, converted_path)
            except Exception as error:  # noqa: BLE001 - a reader that throws is a failed check
                problems = [f"{type(error).__name__}: {error}"]
            elapsed = time.monotonic() - start
            status = "ok" if not problems else "FAILED"
            print(f"{name:20} {reader:8} {status} ({elapsed:.1f} s)", flush=True)
            for problem in problems[:10]:
                print(f"    {problem}")
            failures += bool(problems)
    if failures:
        print(f"{failures} checks failed")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
