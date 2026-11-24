# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared discovery of single-file and partitioned TPC-H datasets."""

import json
import re
from pathlib import Path


tpch_tables = ("customer", "lineitem", "nation", "orders", "part", "partsupp", "region", "supplier")
generation_manifest = "tpch_generation.json"


def _natural_sort_key(path: Path) -> tuple[list[str | int], str]:
    """Compare digit runs as numbers, so that ``customer.2.parquet`` precedes ``customer.10``.

    Generated parts hold consecutive key ranges, and the loader packs files into partitions in
    list order. Loading parts in numeric order keeps keys increasing, which LINEAR encoding stores
    almost for free. The full name breaks ties between names such as ``t.01`` and ``t.1``.
    """
    tokens = re.split(r"(\d+)", path.name)
    natural_tokens = [
        int(token) if token_idx % 2 else token for token_idx, token in enumerate(tokens)
    ]
    return natural_tokens, path.name


def table_parquet_files(dataset_dir: Path, table: str) -> list[Path]:
    """Return a table's files in numeric part order, rejecting ambiguous or unfinished input.

    Each path is ``dataset_dir`` joined with the file's name in the dataset. Symlinks are not
    followed, so tools that copy a dataset can keep its layout when a file links elsewhere.
    """
    dataset_dir = Path(dataset_dir)
    if table not in tpch_tables:
        raise ValueError(f"Unknown TPC-H table: {table}")
    manifest_path = dataset_dir / generation_manifest
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if not manifest.get("complete", False):
            raise ValueError(f"Dataset generation is incomplete: {dataset_dir}")
    else:
        manifest = None
    single = dataset_dir / f"{table}.parquet"
    directory = dataset_dir / table
    parts = sorted(
        (path for path in directory.glob("*.parquet") if path.is_file()), key=_natural_sort_key
    )
    if single.is_file() and parts:
        raise ValueError(f"Ambiguous table {table}: both {single} and {directory} contain data")
    if single.with_suffix(".parquet.inprogress").exists() or any(directory.glob("*.inprogress")):
        raise ValueError(f"Incomplete Parquet input for {table} in {dataset_dir}")
    paths = [single] if single.is_file() else parts
    if not paths:
        raise FileNotFoundError(f"Missing {single} or {directory}/*.parquet")
    if manifest is not None:
        expected_parts = manifest["tables"][table]
        expected = (
            [single] if expected_parts == 1 else
            [directory / f"{table}.{part}.parquet" for part in range(1, expected_parts + 1)]
        )
        if paths != expected:
            raise ValueError(f"Unexpected or missing Parquet parts for {table} in {dataset_dir}")
    return paths


def table_parquet_paths(dataset_dir: Path, table: str) -> list[str]:
    """Return the absolute, symlink-resolved paths of ``table_parquet_files``, for reading."""
    return [str(path.resolve()) for path in table_parquet_files(dataset_dir, table)]
