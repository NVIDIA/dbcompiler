# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

"""TPC-H Query 3 with explicit broadcast and gather exchanges."""

from __future__ import annotations

import datetime
from typing import TYPE_CHECKING

import dbcompiler as dbc

if TYPE_CHECKING:
    import tpch


def build_query(builder: tpch.QueryBuilder) -> tpch.Query:
    """Broadcast qualifying customers and orders, then merge revenue before ranking."""
    cutoff_date = dbc.lit_date(datetime.date(1995, 3, 15))

    customer_scan = builder.scan("customer", ["c_custkey", "c_mktsegment"])
    building_customers = dbc.FilterNode(
        customer_scan,
        customer_scan.column("c_mktsegment") == dbc.lit_string("BUILDING"),
    )
    building_customers = dbc.ProjectNode(building_customers, ["c_custkey"])

    # Materialize selected customer keys on their producer before broadcasting.
    building_customers = dbc.MaterializeNode(building_customers, ["c_custkey"])
    building_customers = dbc.BroadcastNode(building_customers)

    orders_scan = builder.scan(
        "orders", ["o_orderkey", "o_custkey", "o_orderdate", "o_shippriority"]
    )
    qualifying_orders = dbc.FilterNode(
        orders_scan, orders_scan.column("o_orderdate") < cutoff_date
    )
    orders_customer_join = dbc.InnerJoinNode(
        left=qualifying_orders,
        right=building_customers,
        left_keys=[qualifying_orders.column("o_custkey")],
        right_keys=[building_customers.column("c_custkey")],
        strategy=dbc.InnerJoinStrategy.DISTINCT_RIGHT_KEYS,
    )
    orders_customer = dbc.ProjectNode(
        orders_customer_join, ["o_orderkey", "o_orderdate", "o_shippriority"]
    )

    # Materialize selected order values once on the GPU that produced their positions.
    orders_customer = dbc.MaterializeNode(
        orders_customer, ["o_orderkey", "o_orderdate", "o_shippriority"]
    )
    orders_customer = dbc.BroadcastNode(orders_customer)

    lineitem_scan = builder.scan(
        "lineitem", ["l_orderkey", "l_extendedprice", "l_discount", "l_shipdate"]
    )
    shipdate_predicate = lineitem_scan.column("l_shipdate") > cutoff_date
    if (
        builder.compression == "compressed"
        and builder.probe_filter_mode == "residual"
    ):
        lineitem_probe = lineitem_scan
        probe_residual = shipdate_predicate
    else:
        lineitem_probe = dbc.FilterNode(lineitem_scan, shipdate_predicate)
        probe_residual = None
    lineitem_orders_join = dbc.InnerJoinNode(
        left=lineitem_probe,
        right=orders_customer,
        left_keys=[lineitem_probe.column("l_orderkey")],
        right_keys=[orders_customer.column("o_orderkey")],
        residual_predicate=probe_residual,
        strategy=dbc.InnerJoinStrategy.DISTINCT_RIGHT_KEYS,
    )
    revenue_rows = dbc.ProjectNode(
        lineitem_orders_join,
        [
            "l_orderkey",
            "o_orderdate",
            "o_shippriority",
            "l_extendedprice",
            "l_discount",
        ],
    )
    revenue_rows = dbc.MaterializeNode(
        revenue_rows, ["l_orderkey", "o_orderdate", "o_shippriority"]
    )

    one = dbc.lit_decimal64(100, 2)
    revenue = revenue_rows.column("l_extendedprice") * (
        one - revenue_rows.column("l_discount")
    )
    aggregated = dbc.AggregationNode(
        input=revenue_rows,
        keys=[
            revenue_rows.column("l_orderkey"),
            revenue_rows.column("o_orderdate"),
            revenue_rows.column("o_shippriority"),
        ],
        aggregates=[dbc.sum(revenue).alias("revenue")],
        strategy=dbc.GroupbyStrategy.GLOBAL_ONLY,
    )
    gathered = dbc.GatherNode(aggregated)
    aggregated = dbc.AggregationNode(
        input=gathered,
        keys=[
            gathered.column("l_orderkey"),
            gathered.column("o_orderdate"),
            gathered.column("o_shippriority"),
        ],
        aggregates=[
            dbc.sum(gathered.column("revenue")).alias("revenue"),
        ],
        strategy=dbc.GroupbyStrategy.GLOBAL_ONLY,
    )

    result = dbc.ProjectNode(
        aggregated, ["l_orderkey", "revenue", "o_orderdate", "o_shippriority"]
    )
    result = dbc.SortNode(
        result,
        [dbc.SortKey("revenue", ascending=False), "o_orderdate"],
    )
    return builder.query(result, limit=10)
