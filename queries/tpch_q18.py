# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION is prohibited.

"""TPC-H Query 18 plan for the shared Python TPC-H runner."""

from __future__ import annotations

from typing import TYPE_CHECKING

import dbcompiler as dbc

if TYPE_CHECKING:
    import tpch


def build_query(builder: tpch.QueryBuilder) -> tpch.Query:
    """Build Q18 with the reference orders-then-customer join order."""
    orders = builder.scan(
        "orders", ["o_orderkey", "o_custkey", "o_orderdate", "o_totalprice"]
    )
    customer = builder.scan("customer", ["c_custkey", "c_name"])
    lineitem = builder.scan("lineitem", ["l_orderkey", "l_quantity"])

    sum_quantity_name = "sum(l_quantity)"
    # TPC-H referential integrity makes the orders row count an upper bound on distinct lineitem
    # order keys.
    order_totals = dbc.AggregationNode(
        input=lineitem,
        keys=[lineitem.column("l_orderkey")],
        aggregates=[dbc.sum(lineitem.column("l_quantity")).alias(sum_quantity_name)],
        strategy=dbc.GroupbyStrategy.GLOBAL_ONLY,
        hash_function=dbc.GroupbyHashFunction.IDENTITY,
        cardinality_upper_bound=orders,
    )
    qualifying_order_totals = dbc.FilterNode(
        order_totals,
        order_totals.column(sum_quantity_name) > dbc.lit_decimal64(30_000, 2),
    )
    qualifying_order_totals = dbc.MaterializeNode(
        qualifying_order_totals, ["l_orderkey", sum_quantity_name]
    )

    orders_totals_join = dbc.InnerJoinNode(
        left=orders,
        right=qualifying_order_totals,
        left_keys=[orders.column("o_orderkey")],
        right_keys=[qualifying_order_totals.column("l_orderkey")],
        strategy=dbc.InnerJoinStrategy.DISTINCT_RIGHT_KEYS,
    )
    qualified_orders = dbc.ProjectNode(
        orders_totals_join,
        [
            "o_orderkey",
            "o_custkey",
            "o_orderdate",
            "o_totalprice",
            sum_quantity_name,
        ],
    )
    # The first join leaves payload columns behind position lists. Resolve them before the second
    # join so every carried order column has the directly readable layout its probe expects.
    qualified_orders = dbc.MaterializeNode(
        qualified_orders,
        [
            "o_orderkey",
            "o_custkey",
            "o_orderdate",
            "o_totalprice",
            sum_quantity_name,
        ],
    )

    orders_customer_join = dbc.InnerJoinNode(
        left=qualified_orders,
        right=customer,
        left_keys=[qualified_orders.column("o_custkey")],
        right_keys=[customer.column("c_custkey")],
        strategy=dbc.InnerJoinStrategy.DISTINCT_RIGHT_KEYS,
    )
    # The inner aggregate and both unique-key joins leave exactly one row per qualifying order, so
    # the SQL query's outer group-by would only sum one already-finalized quantity value.
    result = dbc.ProjectNode(
        orders_customer_join,
        [
            "c_name",
            "c_custkey",
            "o_orderkey",
            "o_orderdate",
            "o_totalprice",
            sum_quantity_name,
        ],
    )
    result = dbc.MaterializeNode(
        result,
        [
            "c_name",
            "c_custkey",
            "o_orderkey",
            "o_orderdate",
            "o_totalprice",
            sum_quantity_name,
        ],
    )
    result = dbc.SortNode(
        result,
        [dbc.SortKey("o_totalprice", ascending=False), "o_orderdate"],
    )
    return builder.query(result, limit=100)
