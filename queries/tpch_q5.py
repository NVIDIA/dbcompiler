# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""TPC-H Query 5 plan for the shared Python TPC-H runner."""

from __future__ import annotations

import datetime
from typing import TYPE_CHECKING

import dbcompiler as dbc

if TYPE_CHECKING:
    import tpch


def build_query(builder: tpch.QueryBuilder) -> tpch.Query:
    """Restrict customers and orders to Asia before joining them to lineitems."""
    compressed = builder.compression == "compressed"
    region_scan = builder.scan("region", ["r_regionkey", "r_name"])
    asia_region = dbc.FilterNode(
        region_scan, region_scan.column("r_name") == dbc.lit_string("ASIA")
    )
    asia_region = dbc.ProjectNode(asia_region, ["r_regionkey"])

    nation_scan = builder.scan("nation", ["n_nationkey", "n_regionkey", "n_name"])
    asian_nations = dbc.SemiJoinNode(
        left=nation_scan,
        right=asia_region,
        left_keys=[nation_scan.column("n_regionkey")],
        right_keys=[asia_region.column("r_regionkey")],
        build_strategy=dbc.JoinBuildStrategy.BUILD_RIGHT,
    )
    asian_nations = dbc.ProjectNode(asian_nations, ["n_nationkey", "n_name"])
    asian_nations = dbc.ReusableMaterializeNode(asian_nations)

    # The supplier and customer must share a nation, so we can discard other customers here.
    customer_scan = builder.scan("customer", ["c_nationkey", "c_custkey"])
    asian_customers = dbc.SemiJoinNode(
        left=customer_scan,
        right=asian_nations,
        left_keys=[customer_scan.column("c_nationkey")],
        right_keys=[asian_nations.column("n_nationkey")],
        build_strategy=dbc.JoinBuildStrategy.BUILD_RIGHT,
        left_preload_columns=["c_nationkey"] if compressed else (),
    )

    orders_scan = builder.scan("orders", ["o_custkey", "o_orderkey", "o_orderdate"])
    qualifying_orders = dbc.FilterNode(
        orders_scan,
        (
            orders_scan.column("o_orderdate")
            >= dbc.lit_date(datetime.date(1994, 1, 1))
        )
        & (
            orders_scan.column("o_orderdate")
            < dbc.lit_date(datetime.date(1995, 1, 1))
        ),
        preload_columns=["o_orderdate"] if compressed else (),
    )
    qualifying_orders = dbc.ProjectNode(
        qualifying_orders, ["o_custkey", "o_orderkey"]
    )
    orders_customer_join = dbc.InnerJoinNode(
        left=qualifying_orders,
        right=asian_customers,
        left_keys=[qualifying_orders.column("o_custkey")],
        right_keys=[asian_customers.column("c_custkey")],
        strategy=dbc.InnerJoinStrategy.DISTINCT_RIGHT_KEYS,
        left_preload_columns=["o_custkey"] if compressed else (),
    )
    orders_customer = dbc.ProjectNode(
        orders_customer_join, ["o_orderkey", "c_nationkey"]
    )

    lineitem = builder.scan(
        "lineitem", ["l_orderkey", "l_suppkey", "l_extendedprice", "l_discount"]
    )
    lineitem_orders_join = dbc.InnerJoinNode(
        left=lineitem,
        right=orders_customer,
        left_keys=[lineitem.column("l_orderkey")],
        right_keys=[orders_customer.column("o_orderkey")],
        strategy=dbc.InnerJoinStrategy.DISTINCT_RIGHT_KEYS,
    )
    revenue_rows = dbc.ProjectNode(
        lineitem_orders_join,
        ["l_suppkey", "l_extendedprice", "l_discount", "c_nationkey"],
    )

    supplier = builder.scan("supplier", ["s_suppkey", "s_nationkey"])
    supplier_join = dbc.InnerJoinNode(
        left=revenue_rows,
        right=supplier,
        left_keys=[
            revenue_rows.column("l_suppkey"),
            revenue_rows.column("c_nationkey"),
        ],
        right_keys=[
            supplier.column("s_suppkey"),
            supplier.column("s_nationkey"),
        ],
        strategy=dbc.InnerJoinStrategy.DISTINCT_RIGHT_KEYS,
    )
    revenue_rows = dbc.ProjectNode(
        supplier_join,
        ["l_extendedprice", "l_discount", "s_nationkey"],
    )

    nation_join = dbc.InnerJoinNode(
        left=revenue_rows,
        right=asian_nations,
        left_keys=[revenue_rows.column("s_nationkey")],
        right_keys=[asian_nations.column("n_nationkey")],
        strategy=dbc.InnerJoinStrategy.DISTINCT_RIGHT_KEYS,
    )
    revenue_columns = ("l_extendedprice", "l_discount", "n_name")
    revenue_rows = dbc.ProjectNode(nation_join, revenue_columns)
    # Gather matching rows so aggregation can buffer them without retaining entire row groups.
    revenue_rows = dbc.MaterializeNode(revenue_rows, revenue_columns)

    one = dbc.lit_decimal64(100, 2)
    revenue = revenue_rows.column("l_extendedprice") * (
        one - revenue_rows.column("l_discount")
    )
    aggregated = dbc.AggregationNode(
        input=revenue_rows,
        keys=[revenue_rows.column("n_name")],
        aggregates=[dbc.sum(revenue).alias("revenue")],
        strategy=dbc.GroupbyStrategy.GLOBAL_ONLY,
        aggregate_preload_columns=(
            ["l_extendedprice", "l_discount"] if compressed else ()
        ),
    )
    aggregated = dbc.SortNode(
        aggregated,
        [dbc.SortKey("revenue", ascending=False, nulls_first=True)],
    )
    return builder.query(aggregated)
