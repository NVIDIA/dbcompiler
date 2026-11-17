# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION is prohibited.

"""TPC-H Query 18 with explicit distributed exchanges."""

from __future__ import annotations

from typing import TYPE_CHECKING

import dbcompiler as dbc

if TYPE_CHECKING:
    import tpch


def build_query(builder: tpch.QueryBuilder) -> tpch.Query:
    """Merge complete order quantities before filtering and broadcasting qualifying orders."""
    compressed = builder.compression == "compressed"
    orders = builder.scan(
        "orders", ["o_orderkey", "o_custkey", "o_orderdate", "o_totalprice"]
    )
    customer = builder.scan("customer", ["c_custkey", "c_name"])
    lineitem = builder.scan("lineitem", ["l_orderkey", "l_quantity"])

    sum_quantity_name = "sum(l_quantity)"
    # Explicit physical plan: reduce encoded runs before exchanging partial sums.
    # Plain input still reduces chunks first to avoid sizing the table from all lineitem rows.
    order_totals = dbc.AggregationNode(
        input=lineitem,
        algorithm=(dbc.AggregateAlgorithm.RLE_RUN if compressed else dbc.AggregateAlgorithm.HASH),
        keys=[lineitem.column("l_orderkey")],
        aggregates=[dbc.sum(lineitem.column("l_quantity")).alias(sum_quantity_name)],
        strategy=(
            dbc.GroupbyStrategy.GLOBAL_ONLY
            if compressed
            else dbc.GroupbyStrategy.LOCAL_THEN_GLOBAL
        ),
        # Sharded order-key ranges can alias modulo the plain merge table's capacity.
        # Mix those keys to avoid long probe chains when merging chunk-local groups.
        hash_function=dbc.GroupbyHashFunction.XXHASH32,
        mapping_preload_columns=["l_orderkey"] if compressed else (),
        aggregate_preload_columns=["l_quantity"] if compressed else (),
    )
    # An order can span scan partitions, so apply the HAVING threshold only after merging sums.
    order_totals = dbc.ShuffleNode(
        order_totals, dbc.HashPartitioner([order_totals.column("l_orderkey")])
    )
    order_totals = dbc.AggregationNode(
        input=order_totals,
        algorithm=dbc.AggregateAlgorithm.HASH,
        keys=[order_totals.column("l_orderkey")],
        aggregates=[dbc.sum(order_totals.column(sum_quantity_name)).alias(sum_quantity_name)],
        strategy=dbc.GroupbyStrategy.GLOBAL_ONLY,
        hash_function=dbc.GroupbyHashFunction.IDENTITY,
    )
    qualifying_order_totals = dbc.FilterNode(
        order_totals,
        order_totals.column(sum_quantity_name) > dbc.lit_decimal64(30_000, 2),
        preload_columns=[sum_quantity_name] if compressed else (),
    )

    qualifying_order_totals = dbc.BroadcastNode(qualifying_order_totals)

    orders_totals_join = dbc.InnerJoinNode(
        left=orders,
        right=qualifying_order_totals,
        left_keys=[orders.column("o_orderkey")],
        right_keys=[qualifying_order_totals.column("l_orderkey")],
        strategy=dbc.InnerJoinStrategy.DISTINCT_RIGHT_KEYS,
        left_preload_columns=["o_orderkey"] if compressed else (),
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

    # Only a few orders pass HAVING. Broadcast them and keep customer names on their home GPU.
    qualified_orders = dbc.BroadcastNode(dbc.ReusableMaterializeNode(qualified_orders))
    orders_customer_join = dbc.InnerJoinNode(
        left=customer,
        right=qualified_orders,
        left_keys=[customer.column("c_custkey")],
        right_keys=[qualified_orders.column("o_custkey")],
        strategy=dbc.InnerJoinStrategy.GENERIC,
    )
    # The complete order aggregate and joins leave exactly one row per qualifying order, so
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
    result = dbc.GatherNode(dbc.ReusableMaterializeNode(result))
    result = dbc.SortNode(
        result,
        [dbc.SortKey("o_totalprice", ascending=False), "o_orderdate"],
    )
    return builder.query(result, limit=100)
