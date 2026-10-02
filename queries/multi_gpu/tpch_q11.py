# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION is prohibited.

"""TPC-H Query 11 with explicit broadcast and gather exchanges."""

from __future__ import annotations

from typing import TYPE_CHECKING

import dbcompiler as dbc

if TYPE_CHECKING:
    import tpch


def build_query(builder: tpch.QueryBuilder) -> tpch.Query:
    """Broadcast German suppliers and merge part values before the global HAVING threshold.

    Q11's FRACTION substitution parameter is 0.0001 / SF, so the plan depends on the builder's
    scale factor.
    """
    compressed = builder.compression == "compressed"
    nation_scan = builder.scan("nation", ["n_nationkey", "n_name"])
    germany = dbc.FilterNode(
        nation_scan, nation_scan.column("n_name") == dbc.lit_string("GERMANY")
    )
    germany = dbc.ProjectNode(germany, ["n_nationkey"])

    germany = dbc.BroadcastNode(germany)

    supplier_scan = builder.scan("supplier", ["s_suppkey", "s_nationkey"])
    supplier_nation_join = dbc.InnerJoinNode(
        left=supplier_scan,
        right=germany,
        left_keys=[supplier_scan.column("s_nationkey")],
        right_keys=[germany.column("n_nationkey")],
        strategy=dbc.InnerJoinStrategy.DISTINCT_RIGHT_KEYS,
        left_preload_columns=["s_nationkey"] if compressed else (),
    )
    german_suppliers = dbc.ProjectNode(supplier_nation_join, ["s_suppkey"])

    # Materialize selected supplier keys on their producer before broadcasting.
    german_suppliers = dbc.MaterializeNode(german_suppliers, ["s_suppkey"])
    german_suppliers = dbc.BroadcastNode(german_suppliers)

    partsupp_scan = builder.scan(
        "partsupp", ["ps_partkey", "ps_suppkey", "ps_supplycost", "ps_availqty"]
    )
    partsupp_supplier_join = dbc.InnerJoinNode(
        left=partsupp_scan,
        right=german_suppliers,
        left_keys=[partsupp_scan.column("ps_suppkey")],
        right_keys=[german_suppliers.column("s_suppkey")],
        strategy=dbc.InnerJoinStrategy.DISTINCT_RIGHT_KEYS,
        left_preload_columns=["ps_suppkey"] if compressed else (),
    )
    german_partsupp = dbc.ProjectNode(
        partsupp_supplier_join, ["ps_partkey", "ps_supplycost", "ps_availqty"]
    )

    # ps_availqty is an integer count; at scale zero the product keeps ps_supplycost's scale.
    part_value = german_partsupp.column("ps_supplycost") * dbc.cast_decimal64(
        german_partsupp.column("ps_availqty"), 0
    )
    part_values = dbc.AggregationNode(
        input=german_partsupp,
        keys=[german_partsupp.column("ps_partkey")],
        aggregates=[dbc.sum(part_value).alias("value")],
        strategy=dbc.GroupbyStrategy.GLOBAL_ONLY,
        hash_function=dbc.GroupbyHashFunction.IDENTITY,
        aggregate_preload_columns=["ps_supplycost"] if compressed else (),
    )
    gathered = dbc.GatherNode(part_values)
    part_values = dbc.AggregationNode(
        input=gathered,
        keys=[gathered.column("ps_partkey")],
        aggregates=[
            dbc.sum(gathered.column("value")).alias("value"),
        ],
        strategy=dbc.GroupbyStrategy.GLOBAL_ONLY,
        hash_function=dbc.GroupbyHashFunction.IDENTITY,
    )

    part_values = dbc.ReusableMaterializeNode(part_values)

    # The subquery sums exactly the rows the groups cover, so its total is the sum of the per-part
    # sums. Summing the grouped result is exact in fixed point and avoids a second pass over the
    # joined rows.
    total_value = dbc.AggregationNode(
        input=part_values,
        aggregates=[dbc.sum(part_values.column("value")).alias("total_value")],
        aggregate_preload_columns=["value"] if compressed else (),
    )

    # value > total * FRACTION with FRACTION = 0.0001 / SF, rewritten as
    # value * (SF * 10000) > total so both sides stay at scale two and the comparison is exact.
    inverse_fraction = dbc.lit_decimal64(round(builder.scale_factor * 10_000), 0)
    qualifying_parts = dbc.SingletonJoinNode(
        left=part_values,
        right=total_value,
        predicate=(
            part_values.column("value") * inverse_fraction > total_value.column("total_value")
        ),
    )
    # The SQL orders by value alone, which leaves rows with equal values in unspecified order. The
    # reference breaks those ties by ps_partkey, so the plan does the same.
    result = dbc.SortNode(
        qualifying_parts,
        [dbc.SortKey("value", ascending=False), dbc.SortKey("ps_partkey", ascending=False)],
    )
    return builder.query(result)
