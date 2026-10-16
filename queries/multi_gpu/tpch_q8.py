# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

"""TPC-H Query 8 with explicit broadcast and gather exchanges."""

from __future__ import annotations

import datetime
from typing import TYPE_CHECKING

import dbcompiler as dbc

if TYPE_CHECKING:
    import tpch


def build_query(builder: tpch.QueryBuilder) -> tpch.Query:
    """Broadcast filtered join inputs and merge yearly volumes before computing market share."""
    compressed = builder.compression == "compressed"
    region_scan = builder.scan("region", ["r_regionkey", "r_name"])
    america = dbc.FilterNode(
        region_scan, region_scan.column("r_name") == dbc.lit_string("AMERICA")
    )
    america = dbc.ProjectNode(america, ["r_regionkey"])

    america = dbc.BroadcastNode(america)

    customer_nation_scan = builder.scan(
        "nation", ["n_nationkey", "n_regionkey"]
    )
    customer_nation_join = dbc.SemiJoinNode(
        left=customer_nation_scan,
        right=america,
        left_keys=[customer_nation_scan.column("n_regionkey")],
        right_keys=[america.column("r_regionkey")],
        build_strategy=dbc.JoinBuildStrategy.BUILD_RIGHT,
    )
    american_nations = dbc.ProjectNode(customer_nation_join, ["n_nationkey"])

    american_nations = dbc.BroadcastNode(american_nations)

    customer_scan = builder.scan("customer", ["c_custkey", "c_nationkey"])
    customer_join = dbc.SemiJoinNode(
        left=customer_scan,
        right=american_nations,
        left_keys=[customer_scan.column("c_nationkey")],
        right_keys=[american_nations.column("n_nationkey")],
        build_strategy=dbc.JoinBuildStrategy.BUILD_RIGHT,
        left_preload_columns=["c_nationkey"] if compressed else (),
    )
    american_customers = dbc.ProjectNode(customer_join, ["c_custkey"])

    american_customers = dbc.ReusableMaterializeNode(american_customers)
    american_customers = dbc.BroadcastNode(american_customers)

    orders_scan = builder.scan(
        "orders", ["o_orderkey", "o_custkey", "o_orderdate"]
    )
    qualifying_orders = dbc.FilterNode(
        orders_scan,
        (
            orders_scan.column("o_orderdate")
            >= dbc.lit_date(datetime.date(1995, 1, 1))
        )
        & (
            orders_scan.column("o_orderdate")
            <= dbc.lit_date(datetime.date(1996, 12, 31))
        ),
        preload_columns=["o_orderdate"] if compressed else (),
    )
    orders_customer_join = dbc.SemiJoinNode(
        left=qualifying_orders,
        right=american_customers,
        left_keys=[qualifying_orders.column("o_custkey")],
        right_keys=[american_customers.column("c_custkey")],
        build_strategy=dbc.JoinBuildStrategy.BUILD_RIGHT,
    )
    qualifying_orders = dbc.ProjectNode(
        orders_customer_join, ["o_orderkey", "o_orderdate"]
    )

    # Compact selected order keys and dates before broadcasting to lineitem partitions.
    qualifying_orders = dbc.ReusableMaterializeNode(qualifying_orders)
    qualifying_orders = dbc.BroadcastNode(qualifying_orders)

    part_scan = builder.scan("part", ["p_partkey", "p_type"])
    target_parts = dbc.FilterNode(
        part_scan,
        part_scan.column("p_type") == dbc.lit_string("ECONOMY ANODIZED STEEL"),
    )
    target_parts = dbc.ProjectNode(target_parts, ["p_partkey"])

    target_parts = dbc.ReusableMaterializeNode(target_parts)
    target_parts = dbc.BroadcastNode(target_parts)

    lineitem_scan = builder.scan(
        "lineitem",
        [
            "l_orderkey",
            "l_partkey",
            "l_suppkey",
            "l_extendedprice",
            "l_discount",
        ],
    )
    lineitem_part_join = dbc.SemiJoinNode(
        left=lineitem_scan,
        right=target_parts,
        left_keys=[lineitem_scan.column("l_partkey")],
        right_keys=[target_parts.column("p_partkey")],
        build_strategy=dbc.JoinBuildStrategy.BUILD_RIGHT,
    )
    target_lineitems = dbc.ProjectNode(
        lineitem_part_join,
        ["l_orderkey", "l_suppkey", "l_extendedprice", "l_discount"],
    )

    lineitem_orders_join = dbc.InnerJoinNode(
        left=target_lineitems,
        right=qualifying_orders,
        left_keys=[target_lineitems.column("l_orderkey")],
        right_keys=[qualifying_orders.column("o_orderkey")],
        strategy=dbc.InnerJoinStrategy.DISTINCT_RIGHT_KEYS,
    )
    volume_rows = dbc.ProjectNode(
        lineitem_orders_join,
        ["l_suppkey", "l_extendedprice", "l_discount", "o_orderdate"],
    )

    supplier_scan = builder.scan("supplier", ["s_suppkey", "s_nationkey"])
    supplier_nation_scan = builder.scan("nation", ["n_nationkey", "n_name"])
    supplier_nation_scan = dbc.BroadcastNode(supplier_nation_scan)
    supplier_nation_join = dbc.InnerJoinNode(
        left=supplier_scan,
        right=supplier_nation_scan,
        left_keys=[supplier_scan.column("s_nationkey")],
        right_keys=[supplier_nation_scan.column("n_nationkey")],
        strategy=dbc.InnerJoinStrategy.DISTINCT_RIGHT_KEYS,
    )
    supplier_nation = dbc.ProjectNode(
        supplier_nation_join, ["s_suppkey", "n_name"]
    )

    supplier_nation = dbc.ReusableMaterializeNode(supplier_nation)
    supplier_nation = dbc.BroadcastNode(supplier_nation)

    supplier_join = dbc.InnerJoinNode(
        left=volume_rows,
        right=supplier_nation,
        left_keys=[volume_rows.column("l_suppkey")],
        right_keys=[supplier_nation.column("s_suppkey")],
        strategy=dbc.InnerJoinStrategy.DISTINCT_RIGHT_KEYS,
    )
    volume_rows = dbc.ProjectNode(
        supplier_join,
        ["l_extendedprice", "l_discount", "o_orderdate", "n_name"],
    )
    volume_rows = dbc.MaterializeNode(volume_rows, ["o_orderdate", "n_name"])

    one = dbc.lit_decimal64(100, 2)
    zero = dbc.lit_decimal64(0, 4)
    volume = volume_rows.column("l_extendedprice") * (
        one - volume_rows.column("l_discount")
    )
    brazil_volume = dbc.if_then_else(
        volume_rows.column("n_name") == dbc.lit_string("BRAZIL"), volume, zero
    )
    aggregated = dbc.AggregationNode(
        input=volume_rows,
        keys=[dbc.year(volume_rows.column("o_orderdate")).alias("o_year")],
        aggregates=[
            dbc.sum(brazil_volume).alias("brazil_volume"),
            dbc.sum(volume).alias("total_volume"),
        ],
        strategy=dbc.GroupbyStrategy.GLOBAL_ONLY,
    )

    # Merge both volumes globally before dividing. Local market shares cannot be summed.
    gathered = dbc.GatherNode(aggregated)
    aggregated = dbc.AggregationNode(
        input=gathered,
        keys=[gathered.column("o_year")],
        aggregates=[
            dbc.sum(gathered.column("brazil_volume")).alias("brazil_volume"),
            dbc.sum(gathered.column("total_volume")).alias("total_volume"),
        ],
        strategy=dbc.GroupbyStrategy.GLOBAL_ONLY,
    )

    # Dividing a scale-4 numerator by a scale-0 denominator retains four fractional digits. This
    # avoids upscaling the SF100 numerator, whose aggregate is already close to int64's range.
    market_share = (
        aggregated.column("brazil_volume")
        / dbc.cast_decimal64(aggregated.column("total_volume"), 0)
    ).alias("mkt_share")
    result = dbc.ProjectNode(aggregated, ["o_year", market_share])
    result = dbc.SortNode(result, ["o_year"])
    return builder.query(result)
