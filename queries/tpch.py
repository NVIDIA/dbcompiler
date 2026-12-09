# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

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
import importlib
import math
import numbers
import pathlib
import sys
import time
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal

import cupy
import dbcompiler as dbc
import nvtx

# Dataset tooling is shared with the standalone generation scripts.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
from tpch_dataset import table_parquet_paths

default_soft_row_limit = 200_000_000
default_scale_factor = 100.0
default_device_cache_percent_of_pool = 80
reference_relative_tolerance = Decimal("0.01")
reference_absolute_tolerance = Decimal("0.01")
supported_plans = ("single-gpu", "multi-gpu")
multi_gpu_query_numbers = tuple(range(1, 23))
supported_exchange_deliveries = ("borrow", "copy")
supported_input_locations = ("device", "host", "cache", "file")
supported_compressions = ("plain", "compressed")
supported_probe_filter_modes = ("filter", "residual")

# Cache columns need to be read for the all rows. If columns are only used after a selective
# operation, copying the entire column could cost more than reading the surviving rows. These
# exclusions use TPC-H's fixed data distribution and a 3% selectivity threshold.
selective_cache_exclusions: dict[int, dict[str, frozenset[str]]] = {
    2: {"partsupp": frozenset(("ps_suppkey", "ps_supplycost"))},
    3: {
        "lineitem": frozenset(("l_extendedprice", "l_discount")),
        "orders": frozenset(("o_shippriority",)),
    },
    5: {"lineitem": frozenset(("l_extendedprice", "l_discount"))},
    6: {"lineitem": frozenset(("l_extendedprice",))},
    7: {
        "lineitem": frozenset(("l_suppkey", "l_extendedprice", "l_discount"))
    },
    8: {
        "lineitem": frozenset(
            ("l_orderkey", "l_suppkey", "l_extendedprice", "l_discount")
        )
    },
    10: {"lineitem": frozenset(("l_extendedprice", "l_discount"))},
    12: {
        "lineitem": frozenset(("l_orderkey",)),
        "orders": frozenset(("o_orderpriority",)),
    },
    14: {
        "lineitem": frozenset(("l_partkey", "l_extendedprice", "l_discount"))
    },
    17: {"lineitem": frozenset(("l_quantity", "l_extendedprice"))},
    18: {
        "orders": frozenset(("o_custkey", "o_orderdate", "o_totalprice")),
        "customer": frozenset(("c_name",)),
    },
    19: {"lineitem": frozenset(("l_extendedprice", "l_discount"))},
    20: {
        "lineitem": frozenset(("l_suppkey", "l_quantity")),
        "partsupp": frozenset(("ps_suppkey", "ps_availqty")),
    },
    21: {"orders": frozenset(("o_orderstatus",))},
}


@dataclass(frozen=True)
class ColumnEncodingPolicy:
    """The codec a TPC-H column is stored in, for each residency the data can have.

    A column's encoding belongs to the column, not to a query: every query reading it is compiled
    against the same layout, so the choice is made once in the schema below. What can differ is where
    the data lives, because the trade-off does: a codec that costs a decode per read can still pay
    for itself on the host, where the transfer dominates. ``host`` left unset means the host layout
    is the device layout.
    """

    device: str
    host: str | None = None

    def resolve(self, residency: str) -> str:
        if residency == "device":
            return self.device
        if residency == "host":
            return self.device if self.host is None else self.host
        raise ValueError(f"unsupported residency {residency!r}; one of ('device', 'host')")


def _column_encoding(codec: str) -> dbc.ColumnEncoding:
    """Build a column encoding from the notation the schema below writes codecs in.

    A codec applies to the column's values and nests exactly as the engine serializes it, as in
    ``rle(linear,plain)``. ``dict(<codec>)`` is this file's shorthand for dictionary encoding, which
    is not a value codec: the distinct values stay dense and each row holds a code into them, so
    ``ColumnEncoding`` spells it out beside the value tree rather than inside it.
    """
    if codec.startswith("dict(") and codec.endswith(")"):
        return dbc.ColumnEncoding(has_pos_list=True, codes=codec[len("dict(") : -1])
    return dbc.ColumnEncoding(values=codec)


@dataclass(frozen=True)
class TableColumn:
    """A TPC-H column: its type, and the codec it is stored in per residency."""

    data_type: dbc.DataType
    encoding: ColumnEncodingPolicy

    def resolve_encoding(self, compression: str, residency: str) -> dbc.ColumnEncoding:
        """Return the encoding to register the column with under a compression mode."""
        if compression == "plain":
            return dbc.ColumnEncoding()
        if compression == "compressed":
            return _column_encoding(self.encoding.resolve(residency))
        raise ValueError(
            f"unsupported compression {compression!r}; one of {supported_compressions}"
        )


def _encoding_policies() -> dict[str, dict[str, str | ColumnEncodingPolicy]]:
    """Return the codec of every TPC-H column that is not stored plain; the rest stay dense.

    An entry is the codec the column's values are stored in, or a `ColumnEncodingPolicy` for a column
    whose host and device layouts differ. What suits what: `for_bitpack` for a numeric column whose
    values sit in a narrow range, since a read at a row unpacks it without a decode pass; `linear`
    for a key generated in increasing order, which then stores almost nothing per row;
    `dict(<codec>)` for a low-cardinality column, whose rows become codes into its distinct values;
    and `rle` for a sorted key that repeats.

    A column gets one layout, chosen the way the C++ compressed queries encode it. Where those
    queries disagree because one of them was written to exercise a codec -- Q6's variant
    bit-packs l_quantity, which Q1 dictionary-encodes -- the layout follows what the column is,
    not what a query wants of it.
    """
    return {
        "lineitem": {
            "l_orderkey": ColumnEncodingPolicy(
                device="rle(linear,plain)", host="rle(linear,delta_bitpack)"
            ),
            "l_partkey": "for_bitpack",
            "l_suppkey": "for_bitpack",
            "l_quantity": "dict(for_bitpack)",
            "l_extendedprice": "for_bitpack",
            "l_discount": "for_bitpack",
            "l_tax": "for_bitpack",
            "l_returnflag": "dict(for_bitpack)",
            "l_linestatus": "dict(for_bitpack)",
            "l_shipdate": "for_bitpack",
            "l_commitdate": "for_bitpack",
            "l_receiptdate": "for_bitpack",
            "l_shipinstruct": "dict(for_bitpack)",
            "l_shipmode": "dict(for_bitpack)",
        },
        "orders": {
            "o_orderkey": "linear",
            "o_custkey": "for_bitpack",
            "o_totalprice": "for_bitpack",
            "o_orderdate": "for_bitpack",
            "o_orderpriority": "dict(for_bitpack)",
            "o_shippriority": "for_bitpack",
        },
        "customer": {
            "c_custkey": "linear",
            "c_mktsegment": "dict(for_bitpack)",
            "c_nationkey": "for_bitpack",
            "c_acctbal": "for_bitpack",
        },
        "part": {
            "p_partkey": "linear",
            "p_mfgr": "dict(for_bitpack)",
            "p_brand": "dict(for_bitpack)",
            "p_type": "dict(for_bitpack)",
            "p_container": "dict(for_bitpack)",
            "p_size": "for_bitpack",
            "p_retailprice": "for_bitpack",
        },
        "partsupp": {
            "ps_partkey": "for_bitpack",
            "ps_suppkey": "for_bitpack",
            "ps_availqty": "for_bitpack",
            "ps_supplycost": "for_bitpack",
        },
        "supplier": {
            "s_suppkey": "linear",
            "s_nationkey": "for_bitpack",
            "s_acctbal": "for_bitpack",
        },
        "nation": {"n_nationkey": "linear", "n_regionkey": "for_bitpack"},
        "region": {"r_regionkey": "linear"},
    }


def table_columns(identifier: dbc.DataType) -> dict[str, dict[str, TableColumn]]:
    """Return the canonical schema of every TPC-H table: per column, its type and its encoding.

    This is the one place a TPC-H column's physical layout is decided. Queries project from it and
    cannot override it, so two queries reading the same column always compile against the same
    layout, and the catalog is always loaded with the layout they were compiled against.
    """
    policies = _encoding_policies()

    def policy_of(table_name: str, column_name: str) -> ColumnEncodingPolicy:
        entry = policies.get(table_name, {}).get(column_name, "plain")
        return entry if isinstance(entry, ColumnEncodingPolicy) else ColumnEncodingPolicy(entry)

    return {
        table_name: {
            column_name: TableColumn(data_type, policy_of(table_name, column_name))
            for column_name, data_type in column_types.items()
        }
        for table_name, column_types in _table_column_types(identifier).items()
    }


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


def resolve_columns(
    table_name: str,
    column_names: Sequence[str],
    identifier_type: dbc.DataType | None = None,
) -> list[tuple[str, TableColumn]]:
    """Return the canonical ``(column_name, TableColumn)`` pairs for a TPC-H projection.

    ``identifier_type`` selects the width of identifier columns and defaults to INT64, matching
    the C++ queries.
    """
    identifier = identifier_type if identifier_type is not None else dbc.int64()
    tables = table_columns(identifier)
    if table_name not in tables:
        raise ValueError(f"unsupported TPC-H table {table_name!r}; one of {sorted(tables)}")
    table = tables[table_name]
    missing = [column_name for column_name in column_names if column_name not in table]
    if missing:
        raise ValueError(f"columns {missing} are not part of TPC-H table {table_name!r}")
    return [(column_name, table[column_name]) for column_name in column_names]


@dataclass(frozen=True)
class QueryInput:
    """One TPC-H table and the union of columns required by all of its scans.

    The columns keep their encoding policy rather than a resolved encoding, because which encoding
    applies depends on how the runner is asked to hold the table.
    """

    table_name: str
    columns: tuple[tuple[str, TableColumn], ...]

    @property
    def column_names(self) -> tuple[str, ...]:
        return tuple(column_name for column_name, _column in self.columns)

    def schema(self, compression: str, residency: str) -> list[tuple[str, object, object]]:
        """Return registration entries with each column's encoding resolved for one residency."""
        return [
            (column_name, column.data_type, column.resolve_encoding(compression, residency))
            for column_name, column in self.columns
        ]


@dataclass(frozen=True)
class Query:
    """An execution-ready DBCompiler plan and result metadata for the shared runner."""

    plan: dbc.PlanNode
    inputs: tuple[QueryInput, ...]
    limit: int | None

    @property
    def output_columns(self) -> tuple[str, ...]:
        return self.plan.result_column_names

    @property
    def sort_key_indices(self) -> tuple[int, ...]:
        """Final ordering keys, or no keys when the output node does not declare an order."""
        return self.plan.sort_key_indices if isinstance(self.plan, dbc.SortNode) else ()


class QueryBuilder:
    """Build query scans while recording the inputs that must be registered before compilation."""

    def __init__(
        self,
        compression: str = "plain",
        probe_filter_mode: str | None = None,
        enable_device_cache: bool = False,
        cache_exclusions: Mapping[str, Collection[str]] | None = None,
        scale_factor: float = default_scale_factor,
        multi_node: bool = False,
    ):
        """Configure compression, probe filtering, projected-column device caching, and the scale.

        Args:
            compression: Encoding mode for registered input columns.
            probe_filter_mode: Whether eligible probe-only predicates use a separate filter or a
                join residual. Defaults to a residual for compressed input and a filter otherwise.
            enable_device_cache: Whether to cache projected scan columns on the device.
            cache_exclusions: Projected columns to leave uncached, grouped by table name.
            scale_factor: TPC-H scale factor of the dataset. Q11 uses it to calculate its FRACTION
                substitution parameter of 0.0001 / SF.
            multi_node: Use plans that do not assume dictionaries are shared across ranks.
        """
        if compression not in supported_compressions:
            raise ValueError(
                f"unsupported compression {compression!r}; choose one of {supported_compressions}"
            )
        if probe_filter_mode is None:
            probe_filter_mode = "residual" if compression == "compressed" else "filter"
        if probe_filter_mode not in supported_probe_filter_modes:
            raise ValueError(
                f"unsupported probe filter mode {probe_filter_mode!r}; "
                f"choose one of {supported_probe_filter_modes}"
            )
        if compression != "compressed" and probe_filter_mode != "filter":
            raise ValueError("residual probe filter mode requires compressed input")
        if not scale_factor > 0:
            raise ValueError("scale_factor must be positive")
        self.compression = compression
        self.probe_filter_mode = probe_filter_mode
        self.scale_factor = scale_factor
        self.multi_node = multi_node
        self._inputs: dict[str, QueryInput] = {}
        self._device_cache_enabled = enable_device_cache
        self._cache_exclusions = {
            table_name: frozenset(column_names)
            for table_name, column_names in (cache_exclusions or {}).items()
        }

    def scan(
        self,
        table_name: str,
        column_names: Sequence[str],
        identifier_type: dbc.DataType | None = None,
    ) -> dbc.TableScanNode:
        """Create a projected TPC-H scan and record its input columns.

        The projection names columns of the canonical schema; their types and encodings come from
        there, so a query cannot ask for a layout of its own. All scans of a table contribute to
        the schema used for registering it, whose union this accumulates in ``QueryInput``.

        Args:
            table_name: Name of the TPC-H table to scan.
            column_names: Columns to expose, in output order.
            identifier_type: Type for identifier columns. Defaults to ``INT64``.

        Returns:
            A table scan exposing the requested columns and their TPC-H types.

        Raises:
            ValueError: If the table is unsupported, the projection is empty, a column does not
                belong to the table, or scans of one column disagree on its identifier width.
        """
        projected_names = tuple(column_names)
        if not projected_names:
            raise ValueError(f"TPC-H scan of {table_name!r} must project at least one column")

        projected_columns = tuple(resolve_columns(table_name, projected_names, identifier_type))
        excluded_columns = self._cache_exclusions.get(table_name, frozenset())
        cached_columns = tuple(
            column_name
            for column_name in projected_names
            if column_name not in excluded_columns
        )
        scan = dbc.TableScanNode(
            table_name,
            [(column_name, column.data_type) for column_name, column in projected_columns],
            cached_columns=cached_columns if self._device_cache_enabled else (),
        )
        existing_input = self._inputs.get(table_name)
        if existing_input is None:
            self._inputs[table_name] = QueryInput(table_name, projected_columns)
            return scan

        registered_columns = dict(existing_input.columns)
        conflicting_columns = [
            (column_name, registered_columns[column_name].data_type, column.data_type)
            for column_name, column in projected_columns
            if column_name in registered_columns
            and registered_columns[column_name].data_type != column.data_type
        ]
        if conflicting_columns:
            conflicts = ", ".join(
                f"{column_name}: {registered_type!r} != {requested_type!r}"
                for column_name, registered_type, requested_type in conflicting_columns
            )
            raise ValueError(
                f"TPC-H query requests conflicting column types for {table_name!r}: {conflicts}"
            )

        added_columns = tuple(
            (column_name, column)
            for column_name, column in projected_columns
            if column_name not in registered_columns
        )
        if added_columns:
            self._inputs[table_name] = QueryInput(
                table_name, existing_input.columns + added_columns
            )

        return scan

    def query(
        self,
        plan: dbc.PlanNode,
        *,
        limit: int | None = None,
    ) -> Query:
        """Package a completed plan and an optional post-execution row limit.

        The plan must already contain any required ordering. This limit only caps exported rows;
        use SortNode with a limit in the plan to reduce rows during execution.
        """
        if not plan.output_columns:
            raise ValueError("TPC-H query must produce at least one output column")
        if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int)):
            raise TypeError("TPC-H query limit must be a positive integer or None")
        if limit is not None and limit < 1:
            raise ValueError("TPC-H query limit must be a positive integer or None")
        return Query(plan, tuple(self._inputs.values()), limit)


def make_query_builder(
    query_number: int,
    compression: str = "plain",
    probe_filter_mode: str | None = None,
    enable_device_cache: bool = False,
    scale_factor: float = default_scale_factor,
    multi_node: bool = False,
) -> QueryBuilder:
    """Build a query with its selective cache policy."""
    return QueryBuilder(
        compression=compression,
        probe_filter_mode=probe_filter_mode,
        enable_device_cache=enable_device_cache,
        cache_exclusions=selective_cache_exclusions.get(query_number),
        scale_factor=scale_factor,
        multi_node=multi_node,
    )


QueryFactory = Callable[[QueryBuilder], Query]


def registered_query_factories(plan: str = "single-gpu") -> dict[int, QueryFactory]:
    """Return the factory of every query that the ``plan`` set defines, keyed by query number."""
    if plan not in supported_plans:
        raise ValueError(f"unsupported plan {plan!r}; choose one of {supported_plans}")
    if plan == "multi-gpu":
        module_prefix = f"{__package__}.multi_gpu" if __package__ else "multi_gpu"
        return {
            query_number: importlib.import_module(
                f"{module_prefix}.tpch_q{query_number}"
            ).build_query
            for query_number in multi_gpu_query_numbers
        }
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
            tpch_q11,
            tpch_q12,
            tpch_q13,
            tpch_q14,
            tpch_q15,
            tpch_q16,
            tpch_q17,
            tpch_q18,
            tpch_q19,
            tpch_q20,
            tpch_q21,
            tpch_q22,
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
        import tpch_q11
        import tpch_q12
        import tpch_q13
        import tpch_q14
        import tpch_q15
        import tpch_q16
        import tpch_q17
        import tpch_q18
        import tpch_q19
        import tpch_q20
        import tpch_q21
        import tpch_q22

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
        11: tpch_q11.build_query,
        12: tpch_q12.build_query,
        13: tpch_q13.build_query,
        14: tpch_q14.build_query,
        15: tpch_q15.build_query,
        16: tpch_q16.build_query,
        17: tpch_q17.build_query,
        18: tpch_q18.build_query,
        19: tpch_q19.build_query,
        20: tpch_q20.build_query,
        21: tpch_q21.build_query,
        22: tpch_q22.build_query,
    }


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def add_execution_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the options that select the plan family, the GPUs, and the parallelism of a run.

    The parsed values are checked by ``validate_execution_options`` and keep their option names:
    ``plan``, ``gpus``, ``num_instances``, ``num_threads``, and ``exchange_delivery``.
    """
    parser.add_argument(
        "--plan",
        choices=supported_plans,
        default="single-gpu",
        help=(
            "Physical plan family (default: single-gpu; multi-gpu supports "
            + ", ".join(f"Q{query_number}" for query_number in multi_gpu_query_numbers) + ")"
        ),
    )
    parser.add_argument(
        "--gpus",
        type=int,
        nargs="+",
        metavar="GPU",
        help=(
            "Ordered CUDA device IDs for loading and execution (default: current device). "
            "Selecting several GPUs requires --plan multi-gpu."
        ),
    )
    parser.add_argument(
        "--num-instances",
        type=_positive_int,
        help=(
            "Parallel pipeline instances, at least the selected GPU count "
            "(default: number of selected GPUs)"
        ),
    )
    parser.add_argument(
        "--num-threads",
        type=_positive_int,
        default=None,
        help="Total execution threads including the caller (default: one per selected GPU)",
    )
    parser.add_argument(
        "--exchange-delivery",
        choices=supported_exchange_deliveries,
        help=(
            "Select delivery within each rank, including on the same GPU "
            "(default: borrow over NVLink and on the same GPU, copy over PCIe)"
        ),
    )


def validate_execution_options(
    plan: str,
    gpus: Sequence[int] | None,
    num_instances: int | None,
    num_threads: int | None,
    exchange_delivery: str | None,
    world_size: int = 1,
) -> None:
    """Reject a plan family, GPU selection, or parallelism that a TPC-H run cannot execute.

    Checking before loading saves a failed run the cost of loading its input first. Passing ``None``
    for an option selects the same default as ``CompiledQuery.execute``.

    Args:
        plan: Physical plan family, one of ``supported_plans``.
        gpus: Ordered CUDA device IDs that this rank loads and executes on, defaulting to the
            current device.
        num_instances: Parallel pipeline instances across the GPUs of all ranks, defaulting to and
            no fewer than the total GPU count.
        num_threads: Execution threads of this rank, including the caller, defaulting to and no
            fewer than this rank's GPU count.
        exchange_delivery: ``"borrow"`` or ``"copy"`` to force how exchange receivers obtain
            chunks within each rank. Across ranks, VMM borrows and NIXL copies.
        world_size: Number of ranks in a cluster, each driving as many GPUs as ``gpus`` lists.
            Defaults to a single process.

    Raises:
        ValueError: If the plan family or exchange delivery is unknown, the GPU list is empty,
            negative, or repeats a device, or the counts provide fewer than one instance or thread
            per selected GPU.
        NotImplementedError: If the single-gpu plans are asked to run with several GPUs or
            instances.
    """
    if plan not in supported_plans:
        raise ValueError(f"unsupported plan {plan!r}; choose one of {supported_plans}")
    if exchange_delivery is not None and exchange_delivery not in supported_exchange_deliveries:
        raise ValueError(
            f"unsupported exchange delivery {exchange_delivery!r}; "
            f"choose one of {supported_exchange_deliveries}"
        )
    if num_threads is not None and num_threads < 1:
        raise ValueError("num_threads must be at least 1")
    if num_instances is not None and num_instances < 1:
        raise ValueError("num_instances must be at least 1")
    if gpus is not None:
        if not gpus or any(gpu < 0 for gpu in gpus) or len(set(gpus)) != len(gpus):
            raise ValueError("gpus must be nonempty, non-negative, and contain no duplicates")
    local_gpu_count = len(gpus) if gpus is not None else 1
    gpu_count = local_gpu_count * world_size
    if num_instances is not None and num_instances < gpu_count:
        raise ValueError("num_instances must provide at least one instance per selected GPU")
    if plan == "single-gpu" and (gpu_count > 1 or (num_instances or 1) > 1):
        raise NotImplementedError(
            "The single-gpu plans require one GPU and one instance; select --plan multi-gpu "
            "for cooperative execution"
        )
    if num_threads is not None and num_threads < local_gpu_count:
        raise ValueError("num_threads must provide at least one thread per selected GPU")


def exchange_layout_for(exchange_delivery: str | None) -> str | None:
    """Return the exchange layout to compile with for a forced exchange delivery.

    Copying a chunk to another GPU cannot carry position lists, so forcing ``"copy"`` needs the
    dense layout. With ``None``, multi-rank plans default to dense and single-rank plans use
    the GPU topology.
    """
    return "dense" if exchange_delivery == "copy" else None


def parse_cmd_arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the command line shared by all Python TPC-H queries."""
    registered_queries = sorted(registered_query_factories())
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
    add_execution_arguments(parser)
    parser.add_argument(
        "--scale-factor",
        type=float,
        default=default_scale_factor,
        help=(
            "TPC-H scale factor used for the Q11 FRACTION "
            "substitution parameter of 0.0001 / SF (default: 100)"
        ),
    )
    parser.add_argument(
        "--input-location",
        choices=supported_input_locations,
        default="device",
        help=(
            "Load standard Parquet into device or host memory, load it into host memory with a "
            "device cache, or stream files converted by parquet_writer"
        ),
    )
    parser.add_argument(
        "--compression",
        choices=supported_compressions,
        default="plain",
        help="Register tables dense, or with the canonical schema's encoding per column",
    )
    parser.add_argument(
        "--probe-filter",
        choices=supported_probe_filter_modes,
        default=None,
        help=(
            "For eligible compressed probes, evaluate probe-only predicates in a separate filter "
            "or as a join residual (default: residual with compressed input, filter otherwise)"
        ),
    )
    parser.add_argument(
        "--scan-chunk-rows",
        dest="soft_row_limit",
        type=_positive_int,
        default=default_soft_row_limit,
        help=(
            "Soft upper bound on rows per in-memory catalog partition; "
            "the in-memory scan emits one partition per chunk (default: 200000000)"
        ),
    )
    add_cluster_arguments(parser)
    return parser.parse_args(argv)


def add_cluster_arguments(parser: argparse.ArgumentParser) -> None:
    """Add per-rank pool, GPU placement, and transport options shared by the runners."""
    parser.add_argument(
        "--pool-percent",
        type=_positive_int,
        default=90,
        help=(
            "Percentage of each GPU's memory for the session pool (default: 90). Ranks that share "
            "a GPU need less than their share, for example 40 for two ranks."
        ),
    )
    parser.add_argument(
        "--pool-kind",
        choices=("automatic", "rmm", "cuda_async", "rmm_fabric"),
        default="automatic",
        help=(
            "GPU pool allocator. Multi-rank VMM requires FABRIC. With NIXL, automatic falls back to RMM "
            "when FABRIC support or authorization is unavailable. Explicit rmm_fabric never falls back."
        ),
    )
    cluster = parser.add_argument_group(
        "multi-node runs",
        "Start one process per node with scripts/launch_cluster.py, which sets the variables "
        "that --cluster reads. Every rank runs the same command, and rank 0 verifies the result.",
    )
    cluster.add_argument(
        "--cluster",
        action="store_true",
        help=(
            "Run across the ranks that scripts/launch_cluster.py started. Needs --plan multi-gpu "
            "and --input-location file or host; every rank reads its share of the row groups."
        ),
    )
    cluster.add_argument(
        "--cluster-transport", choices=("nixl", "vmm"), default="vmm",
        help="Read cross-rank exchange input with direct CUDA VMM loads (default) or NIXL transfers.",
    )
    cluster.add_argument(
        "--nixl-backends",
        nargs="+",
        default=["UCX"],
        metavar="BACKEND",
        help=(
            "Backends for multi-rank runs with --cluster-transport nixl, in order of preference "
            "(default: UCX). For example, use --cluster-transport nixl --nixl-backends UCX. "
            "Use LIBFABRIC on AWS EFA."
        ),
    )
    cluster.add_argument(
        "--gpus-per-rank",
        type=_positive_int,
        help=(
            "GPUs each rank takes from --gpus (default: all of them). Ranks that share a host "
            "take consecutive groups by local rank, so --gpus 0 1 --gpus-per-rank 1 gives two "
            "ranks on one host a GPU each."
        ),
    )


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


def _compare_q3_rows(df, reference) -> int:
    """Match full rows within exact reference ORDER BY ties, preserving group order."""
    expected_columns = ["l_orderkey", "revenue", "o_orderdate", "o_shippriority"]
    if list(df.columns) != expected_columns or list(reference.columns) != expected_columns:
        print(f"Q3 requires columns {expected_columns} in that order")
        return 1

    got_rows = list(df.itertuples(index=False, name=None))
    expected_rows = list(reference.itertuples(index=False, name=None))
    num_mismatches = 0
    group_start = 0
    while group_start < len(expected_rows):
        group_end = group_start + 1
        sort_key = expected_rows[group_start][1:3]
        # Use exact reference keys to form ties: numeric tolerance must not merge nearby ranks.
        while group_end < len(expected_rows) and expected_rows[group_end][1:3] == sort_key:
            group_end += 1
        candidates = expected_rows[group_start:group_end]
        got_group = got_rows[group_start:group_end]
        # TPC-H has one Q3 group per order key. Consume each candidate once to reject duplicates.
        remaining = {row[0]: row for row in candidates}
        for row_idx, got in enumerate(got_group, start=group_start):
            expected = remaining.pop(got[0], None)
            if expected is not None and (
                _cells_match(got[1], expected[1])
                and _cells_match(got[2], expected[2])
                and got[3] == expected[3]
            ):
                continue
            num_mismatches += 1
            if num_mismatches <= 10:
                print(f"Q3 mismatch at row {row_idx}: got {got}, expected {expected}")
        group_start = group_end
    return num_mismatches


def _compare_q18_rows(df, reference) -> int:
    """Compare complete Q18 rows within exact price/date ties, consuming each order once."""
    expected_columns = [
        "c_name", "c_custkey", "o_orderkey", "o_orderdate", "o_totalprice", "sum(l_quantity)"
    ]
    if list(df.columns) != expected_columns or list(reference.columns) != expected_columns:
        print(f"Q18 requires columns {expected_columns} in that order")
        return 1

    got_rows = list(df.itertuples(index=False, name=None))
    expected_rows = list(reference.itertuples(index=False, name=None))
    num_mismatches = 0
    group_start = 0
    while group_start < len(expected_rows):
        group_end = group_start + 1
        sort_key = expected_rows[group_start][3:5]
        while group_end < len(expected_rows) and expected_rows[group_end][3:5] == sort_key:
            group_end += 1
        candidates = expected_rows[group_start:group_end]
        got_group = got_rows[group_start:group_end]
        remaining = {row[2]: row for row in candidates}
        for row_idx, got in enumerate(got_group, start=group_start):
            expected = remaining.pop(got[2], None)
            if expected is not None and (
                got[:3] == expected[:3]
                and _cells_match(got[3], expected[3])
                and got[4] == expected[4]
                and _cells_match(got[5], expected[5])
            ):
                continue
            num_mismatches += 1
            if num_mismatches <= 10:
                print(f"Q18 mismatch at row {row_idx}: got {got}, expected {expected}")
        group_start = group_end
    return num_mismatches


def reference_file(reference_dir: pathlib.Path, query_number: int) -> pathlib.Path:
    """Return the path of a query's reference result, which is named ``q<NN>.parquet``."""
    return reference_dir / f"q{query_number:02d}.parquet"


def result_to_pandas(result: dbc.Table, query: Query):
    """Convert a result to pandas on the GPU that produced it, keeping only the query's limit."""
    with cupy.cuda.Device(result.device):
        dataframe = result.to_cudf(query.output_columns, row_limit=query.limit)
        return dataframe.to_pandas()


def _limit_cutoff_size(reference, key_indices: Sequence[int], limit: int | None) -> int:
    """Return how many trailing reference rows tie on the ORDER BY columns at the LIMIT cutoff.

    When a LIMIT cuts through rows with equal ORDER BY values, any of them may be kept, so the
    reference cannot say which rows belong at the end. A result without a LIMIT, or shorter than
    it, holds every qualifying row, and ties only change the order. Returns 0 when no rows need to
    be treated as interchangeable.
    """
    if not key_indices or limit is None or len(reference) != limit or len(reference) < 2:
        return 0
    expected_rows = list(reference.itertuples(index=False, name=None))
    boundary_key = tuple(expected_rows[-1][column_idx] for column_idx in key_indices)
    prefix_size = len(expected_rows) - 1
    while prefix_size > 0 and tuple(
        expected_rows[prefix_size - 1][column_idx] for column_idx in key_indices
    ) == boundary_key:
        prefix_size -= 1
    cutoff_size = len(expected_rows) - prefix_size
    return cutoff_size if cutoff_size > 1 else 0


def _compare_cutoff_keys(df, reference, key_indices: Sequence[int], cutoff_size: int) -> int:
    """Check the ORDER BY values of the result rows tied at the LIMIT cutoff.

    Tied rows are interchangeable, but every one of them must still carry the reference's final
    ORDER BY values. Returns the number of rows whose ORDER BY values differ.
    """
    boundary_row = next(reference.iloc[-1:].itertuples(index=False, name=None))
    got_rows = list(df.iloc[-cutoff_size:].itertuples(index=False, name=None))
    num_mismatches = 0
    for row_idx, got in enumerate(got_rows, start=len(df) - cutoff_size):
        if all(
            _cells_match(got[column_idx], boundary_row[column_idx]) for column_idx in key_indices
        ):
            continue
        num_mismatches += 1
        if num_mismatches <= 10:
            expected_key = {
                reference.columns[column_idx]: boundary_row[column_idx]
                for column_idx in key_indices
            }
            print(
                f"LIMIT cutoff mismatch at row {row_idx}: got {got}, "
                f"expected ORDER BY values {expected_key}"
            )
    return num_mismatches


def compare_to_reference(
    df,
    reference_path: pathlib.Path,
    *,
    sort_key_indices: Sequence[int] = (),
    limit: int | None = None,
) -> int:
    """Compare a result against a reference and return mismatch count.

    Numeric cells match within ``0.01 + 0.01 * abs(expected)``. Other cells must match exactly.
    Column names are reported but values are compared positionally. Q3 and Q18 permit full-row
    permutations within exact ORDER BY ties.

    When ``limit`` cuts through a group of rows tied on the ``sort_key_indices`` columns, the tied
    rows at the end may legitimately differ from the reference. For those rows only the ORDER BY
    columns are checked, and a warning is printed. All other rows are compared in full. Total row
    counts are always checked. Validation reads only the reference result, never the source
    dataset.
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
    num_cutoff_mismatches = 0
    cutoff_size = _limit_cutoff_size(reference, sort_key_indices, limit)
    if cutoff_size:
        prefix_size = len(reference) - cutoff_size
        print(
            "WARNING: LIMIT cuts through rows with equal ORDER BY values. "
            f"Fully verifying the first {prefix_size}/{len(reference)} rows; "
            f"only ORDER BY columns are checked in the last {cutoff_size} rows.",
            flush=True,
        )
        num_cutoff_mismatches = _compare_cutoff_keys(df, reference, sort_key_indices, cutoff_size)
        df, reference = df.iloc[:prefix_size], reference.iloc[:prefix_size]

    if reference_path.stem == "q03":
        return num_cutoff_mismatches + _compare_q3_rows(df, reference)

    if reference_path.stem == "q18":
        return num_cutoff_mismatches + _compare_q18_rows(df, reference)

    max_listed_mismatches = 10
    num_mismatches = num_cutoff_mismatches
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


def prepare_inputs(
    session: dbc.Session,
    inputs: Sequence[QueryInput],
    dataset_dir: pathlib.Path,
    input_location: str,
    compression: str,
    soft_row_limit: int,
) -> None:
    """Register every table in ``inputs`` and, unless the input is file-backed, load its data.

    Loaded tables use the encoding for their device or host residency. File-backed scans produce
    dense columns and therefore only support a plain schema. Cache mode loads into host memory and
    the scan applies the cache later.
    """
    if input_location == "file" and compression == "compressed":
        raise ValueError(
            "compressed input requires a loaded table: the file-backed scan decompresses each "
            "row group into dense columns, so it cannot deliver a declared encoding"
        )
    for query_input in inputs:
        parquet_paths = table_parquet_paths(dataset_dir, query_input.table_name)
        if input_location == "file":
            session.register_file_table(
                query_input.table_name,
                query_input.schema(compression, residency="device"),
                parquet_paths,
            )
        else:
            residency = "host" if input_location == "cache" else input_location
            session.load_parquet(
                query_input.table_name,
                parquet_paths,
                schema=query_input.schema(compression, residency=residency),
                soft_row_limit=soft_row_limit,
                residency=residency,
                gpus=session.gpus,
            )
            if session.cluster is not None and residency == "host":
                stats = session.table_storage_stats(query_input.table_name)
                stored_bytes = sum(column["total_bytes"] for column in stats["columns"])
                print(
                    f"host_input table={query_input.table_name} rows={stats['num_rows']} "
                    f"partitions={stats['num_partitions']} bytes={stored_bytes}",
                    flush=True,
                )


def run_query(
    query_number: int,
    dataset_dir: pathlib.Path,
    reference_dir: pathlib.Path,
    num_runs: int = 5,
    input_location: str = "device",
    compression: str = "plain",
    probe_filter_mode: str | None = None,
    num_threads: int | None = None,
    soft_row_limit: int = default_soft_row_limit,
    scale_factor: float = default_scale_factor,
    gpus: Sequence[int] | None = None,
    plan: str = "single-gpu",
    num_instances: int | None = None,
    exchange_delivery: str | None = None,
    pool_percent: int = 90,
    cluster: dbc.Cluster | None = None,
    gpus_per_rank: int | None = None,
    pool_kind: str = "automatic",
) -> int:
    """Build, benchmark, and verify a TPC-H query.

    ``soft_row_limit`` controls the size of each partition in the in-memory catalog storage, which
    also fixes the scan granularity: the in-memory table scan emits one partition per chunk.
    File-backed scans ignore the setting and emit one Parquet row group at a time.

    Args:
        query_number: Number of a supported TPC-H query.
        dataset_dir: Directory containing ``<table>.parquet`` or ``<table>/*.parquet``.
        reference_dir: Directory containing results named ``q<NN>.parquet``.
        num_runs: Number of timed query executions.
        input_location: ``"device"`` or ``"host"`` to load standard Parquet into that memory,
            ``"cache"`` to load it into host memory and keep projected scan columns in the device
            cache across executions, or ``"file"`` to stream files converted by
            ``parquet_writer`` during execution.
        compression: ``"plain"`` to register every column dense, or ``"compressed"`` to register
            each with the encoding the canonical schema gives it.
        probe_filter_mode: For eligible compressed RLE probes, evaluate a probe-only predicate in a
            separate filter or as the join residual. Defaults to a residual for compressed input
            and a filter otherwise.
        num_threads: Total execution threads, including the caller. Defaults to one per selected
            GPU and must provide at least that many.
        soft_row_limit: Soft upper bound on rows per catalog partition during in-memory loading.
        scale_factor: TPC-H scale factor used for Q11's fraction.
        gpus: Ordered CUDA device IDs used for loading and execution, defaulting to the current
            device. More than one GPU requires the multi-gpu plan family.
        plan: Physical plan family, single-gpu by default. The multi-gpu family currently supplies
            Q1-3, Q5-7, Q10-12, Q14-15, Q17, and Q19, and also works with one GPU. The original plans
            remain unchanged.
        num_instances: Parallel pipeline instances, defaulting to and no fewer than the selected
            GPU count.
        exchange_delivery: ``"borrow"`` or ``"copy"`` to force how exchange receivers obtain
            chunks within each rank. Across ranks, VMM borrows and NIXL copies. Forcing
            copy compiles the query with the dense exchange layout, which copying needs. Otherwise
            multi-rank plans default to dense and single-rank plans use the GPU topology.
        pool_percent: Percentage of each GPU's memory for the session pool.
        pool_kind: GPU pool allocator. Multi-rank VMM requires FABRIC. NIXL automatic can fall back to RMM.
        cluster: Runs across the ranks of a multi-node cluster, which needs the multi-gpu plans
            and file or host input. ``gpus`` then lists the host's GPUs, ``num_instances`` counts across
            all ranks, ``num_threads`` is per rank, and only rank 0 verifies the result.
        gpus_per_rank: GPUs each rank of a cluster takes from ``gpus``, all of them by default.

    Returns:
        Zero when the result matches the reference within tolerance, or on a rank other than 0
        of a cluster once its runs finish; one when the reference is missing or the result does
        not match.

    Raises:
        ValueError: If a query, input location, numeric option, or GPU selection is invalid.
        NotImplementedError: If the query is unavailable in the selected plan family, or the
            single-gpu family is asked to run with multiple GPUs or instances.
        RuntimeError: If the requested executions produce no result.
    """
    factories = registered_query_factories(plan)
    if query_number not in factories:
        if plan == "multi-gpu":
            raise NotImplementedError(
                f"TPC-H Q{query_number} has no multi-gpu plan; choose one of {sorted(factories)}"
            )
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
    if compression not in supported_compressions:
        raise ValueError(
            f"unsupported compression {compression!r}; choose one of {supported_compressions}"
        )
    if probe_filter_mode is None:
        probe_filter_mode = "residual" if compression == "compressed" else "filter"
    if probe_filter_mode not in supported_probe_filter_modes:
        raise ValueError(
            f"unsupported probe filter mode {probe_filter_mode!r}; "
            f"choose one of {supported_probe_filter_modes}"
        )
    if compression != "compressed" and probe_filter_mode != "filter":
        raise ValueError("residual probe filter mode requires compressed input")
    if soft_row_limit < 1:
        raise ValueError("soft_row_limit must be at least 1")
    if not scale_factor > 0:
        raise ValueError("scale_factor must be positive")
    if cluster is not None:
        if plan != "multi-gpu":
            raise NotImplementedError("a cluster runs the multi-gpu plans; select --plan multi-gpu")
        if input_location not in ("file", "host"):
            raise NotImplementedError(
                "a cluster requires --input-location file or host for rank-sharded input"
            )
        host_gpus = list(gpus) if gpus is not None else [cupy.cuda.runtime.getDevice()]
        gpus = cluster.select_gpus(host_gpus, gpus_per_rank)
    elif gpus_per_rank is not None:
        raise ValueError("gpus_per_rank applies only to a cluster")
    world_size = cluster.world_size if cluster is not None else 1
    validate_execution_options(
        plan, gpus, num_instances, num_threads, exchange_delivery, world_size=world_size
    )

    verifies_result = cluster is None or cluster.rank == 0
    reference_path = reference_file(reference_dir, query_number)
    if verifies_result and not reference_path.is_file():
        print(f"no reference file at {reference_path}", file=sys.stderr)
        return 1

    device_cache_enabled = input_location == "cache"
    device_cache_percent_of_pool = (
        default_device_cache_percent_of_pool if device_cache_enabled else 0
    )
    session = dbc.Session(
        pool_percent,
        device_cache_percent_of_pool,
        pool_kind=getattr(dbc.DevicePoolKind, pool_kind.upper()),
        gpus=gpus,
        num_threads=num_threads,
        cluster=cluster,
    )
    print(f"plan={plan}", flush=True)
    if cluster is not None:
        cluster_info = f"cluster rank={cluster.rank} world_size={world_size} transport={cluster.transport}"
        if world_size > 1 and cluster.transport == "nixl":
            cluster_info += f" nixl_backends={','.join(cluster.nixl_backends)}"
        print(cluster_info, flush=True)
    print("gpus=" + ",".join(str(gpu) for gpu in session.gpus), flush=True)
    print(f"num_instances={num_instances or len(session.gpus) * world_size}", flush=True)
    print(f"num_threads={num_threads or len(session.gpus)}", flush=True)
    print(f"exchange_delivery={exchange_delivery or 'default'}", flush=True)
    exchange_layout = exchange_layout_for(exchange_delivery)
    query = factories[query_number](
        make_query_builder(
            query_number,
            compression=compression,
            probe_filter_mode=probe_filter_mode,
            enable_device_cache=device_cache_enabled,
            scale_factor=scale_factor,
            multi_node=cluster is not None,
        )
    )
    prepare_inputs(
        session,
        query.inputs,
        dataset_dir,
        input_location,
        compression,
        soft_row_limit,
    )
    if input_location == "file":
        # Otherwise the first timed run would create the pinned I/O pools.
        session.create_staging_pools()

    if compression == "compressed":
        session.maintain_dictionaries()

    jit_start = time.perf_counter()
    compiled = session.compile(query.plan, exchange_layout=exchange_layout)
    print(f"exchange_layout={compiled.exchange_layout}", flush=True)
    jit_ms = 1e3 * (time.perf_counter() - jit_start)

    exec_ms: list[float] = []
    result: dbc.Table | None = None
    run_range_name = f"Run TPC-H Q{query_number}"
    if cluster is not None:
        # Finish setup on every rank before any rank starts its first execution timer.
        session.barrier()
    # One capture range keeps startup and result verification outside an execution-only profile.
    with nvtx.annotate(f"Timed TPC-H Q{query_number}", domain="DBCompiler"):
        for run_idx in range(num_runs):
            run_start = time.perf_counter()
            with nvtx.annotate(
                run_range_name,
                domain="DBCompiler",
                payload=run_idx + 1,
            ):
                result = compiled.execute(
                    gpus=None if cluster is not None else session.gpus,
                    num_instances=num_instances, num_threads=num_threads,
                    exchange_delivery=exchange_delivery,
                )
            exec_ms.append(1e3 * (time.perf_counter() - run_start))

    print(f"jit_ms={jit_ms:.3f}")
    print("exec_ms=" + ",".join(f"{sample:.3f}" for sample in exec_ms))
    print(f"exec_ms_min={min(exec_ms):.3f}")
    if device_cache_enabled:
        print(f"cache_stats={session.cache_stats()}")

    if not verifies_result:
        print(f"rank {cluster.rank} finished; rank 0 verifies the result")
        return 0
    if result is None:
        raise RuntimeError("query execution produced no result")
    dataframe = result_to_pandas(result, query)

    num_mismatches = compare_to_reference(
        dataframe, reference_path, sort_key_indices=query.sort_key_indices, limit=query.limit
    )
    if num_mismatches:
        print(f"verification FAILED: {num_mismatches} mismatch(es)")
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
        compression=args.compression,
        probe_filter_mode=args.probe_filter,
        num_threads=args.num_threads,
        soft_row_limit=args.soft_row_limit,
        scale_factor=args.scale_factor,
        gpus=args.gpus,
        plan=args.plan,
        num_instances=args.num_instances,
        exchange_delivery=args.exchange_delivery,
        pool_percent=args.pool_percent,
        pool_kind=args.pool_kind,
        cluster=(
            dbc.Cluster.from_environment(
                transport=args.cluster_transport, nixl_backends=args.nixl_backends
            )
            if args.cluster
            else None
        ),
        gpus_per_rank=args.gpus_per_rank,
    )


if __name__ == "__main__":
    sys.exit(main())
