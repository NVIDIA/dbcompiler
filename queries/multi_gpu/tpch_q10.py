# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION is prohibited.

"""TPC-H Query 10 with explicit broadcast and gather exchanges."""

from __future__ import annotations

import datetime
from typing import TYPE_CHECKING

import dbcompiler as dbc

if TYPE_CHECKING:
    import tpch


def build_query(builder: tpch.QueryBuilder) -> tpch.Query:
    """Broadcast qualifying orders and merged revenue, then attach local customer payload."""
    compressed = builder.compression == "compressed"
    orders_scan = builder.scan(
        "orders", ["o_orderkey", "o_custkey", "o_orderdate"]
    )
    qualifying_orders = dbc.FilterNode(
        orders_scan,
        (
            orders_scan.column("o_orderdate")
            >= dbc.lit_date(datetime.date(1993, 10, 1))
        )
        & (
            orders_scan.column("o_orderdate")
            < dbc.lit_date(datetime.date(1994, 1, 1))
        ),
        preload_columns=["o_orderdate"] if compressed else (),
    )
    qualifying_orders = dbc.ProjectNode(
        qualifying_orders, ["o_orderkey", "o_custkey"]
    )

    # Materialize selected build columns on their producer GPU before broadcasting dense values.
    qualifying_orders = dbc.MaterializeNode(
        qualifying_orders, ["o_orderkey", "o_custkey"]
    )
    qualifying_orders = dbc.BroadcastNode(qualifying_orders)

    lineitem_scan = builder.scan(
        "lineitem",
        ["l_orderkey", "l_returnflag", "l_extendedprice", "l_discount"],
    )
    returnflag_predicate = (
        lineitem_scan.column("l_returnflag") == dbc.lit_string("R")
    )
    if (
        compressed and builder.probe_filter_mode == "residual"
    ):
        lineitem_probe = lineitem_scan
        probe_residual = returnflag_predicate
    else:
        lineitem_probe = dbc.FilterNode(lineitem_scan, returnflag_predicate)
        lineitem_probe = dbc.ProjectNode(
            lineitem_probe, ["l_orderkey", "l_extendedprice", "l_discount"]
        )
        probe_residual = None

    lineitem_orders_join = dbc.InnerJoinNode(
        left=lineitem_probe,
        right=qualifying_orders,
        left_keys=[lineitem_probe.column("l_orderkey")],
        right_keys=[qualifying_orders.column("o_orderkey")],
        residual_predicate=probe_residual,
        strategy=dbc.InnerJoinStrategy.DISTINCT_RIGHT_KEYS,
    )
    revenue_rows = dbc.ProjectNode(
        lineitem_orders_join,
        ["l_extendedprice", "l_discount", "o_custkey"],
    )

    one = dbc.lit_decimal64(100, 2)
    revenue = revenue_rows.column("l_extendedprice") * (
        one - revenue_rows.column("l_discount")
    )
    aggregated = dbc.AggregationNode(
        input=revenue_rows,
        keys=[revenue_rows.column("o_custkey").alias("c_custkey")],
        aggregates=[dbc.sum(revenue).alias("revenue")],
        strategy=dbc.GroupbyStrategy.GLOBAL_ONLY,
    )

    gathered = dbc.GatherNode(aggregated)
    aggregated = dbc.AggregationNode(
        input=gathered,
        keys=[gathered.column("c_custkey")],
        aggregates=[
            dbc.sum(gathered.column("revenue")).alias("revenue"),
        ],
        strategy=dbc.GroupbyStrategy.GLOBAL_ONLY,
    )
    aggregated = dbc.BroadcastNode(aggregated)

    customer = builder.scan(
        "customer",
        [
            "c_custkey",
            "c_nationkey",
            "c_name",
            "c_acctbal",
            "c_phone",
            "c_address",
            "c_comment",
        ],
    )
    customer_join = dbc.InnerJoinNode(
        left=customer,
        right=aggregated,
        left_keys=[customer.column("c_custkey")],
        right_keys=[aggregated.column("c_custkey")],
        strategy=dbc.InnerJoinStrategy.DISTINCT_RIGHT_KEYS,
    )
    # Keep customer payload partitioned and broadcast the narrower completed revenue table.
    # Position zero selects the customer scan's key instead of the duplicate aggregate-side key.
    customer_revenue = dbc.ProjectNode(
        customer_join,
        [
            0,
            "revenue",
            "c_nationkey",
            "c_name",
            "c_acctbal",
            "c_phone",
            "c_address",
            "c_comment",
        ],
    )

    nation = builder.scan("nation", ["n_nationkey", "n_name"])
    nation = dbc.BroadcastNode(nation)

    nation_join = dbc.InnerJoinNode(
        left=customer_revenue,
        right=nation,
        left_keys=[customer_revenue.column("c_nationkey")],
        right_keys=[nation.column("n_nationkey")],
        strategy=dbc.InnerJoinStrategy.DISTINCT_RIGHT_KEYS,
    )
    result = dbc.ProjectNode(
        nation_join,
        [
            "c_custkey",
            "c_name",
            "revenue",
            "c_acctbal",
            "n_name",
            "c_address",
            "c_phone",
            "c_comment",
        ],
    )
    result = dbc.SortNode(result, [dbc.SortKey("revenue", ascending=False, nulls_first=True)], limit=20)
    # Compact selected customer values and string bytes on each producer before gathering.
    result = dbc.ReusableMaterializeNode(result)
    result = dbc.GatherNode(result)
    result = dbc.SortNode(
        result,
        [dbc.SortKey("revenue", ascending=False, nulls_first=True)],
        limit=20,
    )
    return builder.query(result, limit=20)
