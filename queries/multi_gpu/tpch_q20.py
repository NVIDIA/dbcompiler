# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION is prohibited.

"""TPC-H Query 20 with explicit distributed exchanges."""

from __future__ import annotations

import datetime
from typing import TYPE_CHECKING

import dbcompiler as dbc

if TYPE_CHECKING:
    import tpch


def _forest_part_keys(builder: tpch.QueryBuilder) -> dbc.PlanNode:
    part_scan = builder.scan("part", ["p_partkey", "p_name"])
    forest_parts = dbc.FilterNode(
        part_scan, part_scan.column("p_name").starts_with("forest")
    )
    return dbc.ProjectNode(forest_parts, ["p_partkey"])


def build_query(builder: tpch.QueryBuilder) -> tpch.Query:
    """Merge shipped quantities globally and broadcast qualifying supplier keys."""
    compressed = builder.compression == "compressed"
    forest_parts = dbc.ReusableMaterializeNode(_forest_part_keys(builder))

    forest_parts = dbc.BroadcastNode(forest_parts)

    lineitem_scan = builder.scan(
        "lineitem", ["l_partkey", "l_suppkey", "l_shipdate", "l_quantity"]
    )
    qualifying_lineitems = dbc.FilterNode(
        lineitem_scan,
        (
            lineitem_scan.column("l_shipdate")
            >= dbc.lit_date(datetime.date(1994, 1, 1))
        )
        & (
            lineitem_scan.column("l_shipdate")
            < dbc.lit_date(datetime.date(1995, 1, 1))
        ),
        preload_columns=["l_shipdate"] if compressed else (),
    )
    qualifying_lineitems = dbc.ProjectNode(
        qualifying_lineitems, ["l_partkey", "l_suppkey", "l_quantity"]
    )
    forest_lineitems = dbc.SemiJoinNode(
        left=qualifying_lineitems,
        right=forest_parts,
        left_keys=[qualifying_lineitems.column("l_partkey")],
        right_keys=[forest_parts.column("p_partkey")],
        build_strategy=dbc.JoinBuildStrategy.BUILD_RIGHT,
    )
    forest_lineitems = dbc.MaterializeNode(
        forest_lineitems, ["l_partkey", "l_suppkey"]
    )
    shipped_quantity = dbc.AggregationNode(
        input=forest_lineitems,
        keys=[
            forest_lineitems.column("l_partkey").alias("l_partkey"),
            forest_lineitems.column("l_suppkey").alias("l_suppkey"),
        ],
        aggregates=[
            dbc.sum(forest_lineitems.column("l_quantity")).alias("sum_quantity")
        ],
        strategy=dbc.GroupbyStrategy.GLOBAL_ONLY,
        aggregate_preload_columns=["l_quantity"] if compressed else (),
    )

    # The availability test needs each part/supplier pair's quantity across all lineitem shards.
    gathered = dbc.GatherNode(shipped_quantity)
    shipped_quantity = dbc.AggregationNode(
        input=gathered,
        keys=[gathered.column("l_partkey"), gathered.column("l_suppkey")],
        aggregates=[dbc.sum(gathered.column("sum_quantity")).alias("sum_quantity")],
        strategy=dbc.GroupbyStrategy.GLOBAL_ONLY,
    )
    shipped_quantity = dbc.BroadcastNode(shipped_quantity)

    partsupp_scan = builder.scan(
        "partsupp", ["ps_partkey", "ps_suppkey", "ps_availqty"]
    )
    forest_partsupp = dbc.SemiJoinNode(
        left=partsupp_scan,
        right=forest_parts,
        left_keys=[partsupp_scan.column("ps_partkey")],
        right_keys=[forest_parts.column("p_partkey")],
        build_strategy=dbc.JoinBuildStrategy.BUILD_RIGHT,
        left_preload_columns=["ps_partkey"] if compressed else (),
    )
    twice_available_quantity = dbc.cast_decimal64(
        forest_partsupp.column("ps_availqty"), 2
    ) * dbc.lit_decimal64(2, 0)
    qualifying_partsupp = dbc.SemiJoinNode(
        left=forest_partsupp,
        right=shipped_quantity,
        left_keys=[
            forest_partsupp.column("ps_partkey"),
            forest_partsupp.column("ps_suppkey"),
        ],
        right_keys=[
            shipped_quantity.column("l_partkey"),
            shipped_quantity.column("l_suppkey"),
        ],
        residual_predicate=(
            twice_available_quantity > shipped_quantity.column("sum_quantity")
        ),
        build_strategy=dbc.JoinBuildStrategy.BUILD_RIGHT,
    )
    qualifying_supplier_keys = dbc.ProjectNode(
        qualifying_partsupp, ["ps_suppkey"]
    )

    qualifying_supplier_keys = dbc.BroadcastNode(
        dbc.ReusableMaterializeNode(qualifying_supplier_keys)
    )

    nation_scan = builder.scan("nation", ["n_nationkey", "n_name"])
    canada = dbc.FilterNode(
        nation_scan, nation_scan.column("n_name") == dbc.lit_string("CANADA")
    )
    canada = dbc.ProjectNode(canada, ["n_nationkey"])

    canada = dbc.BroadcastNode(canada)

    supplier_scan = builder.scan(
        "supplier", ["s_suppkey", "s_nationkey", "s_name", "s_address"]
    )
    canadian_supplier_join = dbc.InnerJoinNode(
        left=supplier_scan,
        right=canada,
        left_keys=[supplier_scan.column("s_nationkey")],
        right_keys=[canada.column("n_nationkey")],
        strategy=dbc.InnerJoinStrategy.DISTINCT_RIGHT_KEYS,
    )
    canadian_suppliers = dbc.ProjectNode(
        canadian_supplier_join, ["s_suppkey", "s_name", "s_address"]
    )
    selected_suppliers = dbc.SemiJoinNode(
        left=canadian_suppliers,
        right=qualifying_supplier_keys,
        left_keys=[canadian_suppliers.column("s_suppkey")],
        right_keys=[qualifying_supplier_keys.column("ps_suppkey")],
        build_strategy=dbc.JoinBuildStrategy.BUILD_RIGHT,
    )
    result = dbc.ProjectNode(selected_suppliers, ["s_name", "s_address"])
    result = dbc.GatherNode(dbc.ReusableMaterializeNode(result))
    result = dbc.SortNode(
        result, [dbc.SortKey("s_name", nulls_first=True)]
    )
    return builder.query(result)
