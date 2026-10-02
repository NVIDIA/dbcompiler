# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION is prohibited.

"""TPC-H Query 12 with explicit multi-GPU exchanges."""

from __future__ import annotations

import datetime
from typing import TYPE_CHECKING

import dbcompiler as dbc

if TYPE_CHECKING:
    import tpch


def build_query(builder: tpch.QueryBuilder) -> tpch.Query:
    """Broadcast qualifying lineitems and combine counts from disjoint orders."""
    compressed = builder.compression == "compressed"
    lineitem_scan = builder.scan(
        "lineitem",
        [
            "l_shipmode",
            "l_commitdate",
            "l_receiptdate",
            "l_shipdate",
            "l_orderkey",
        ],
    )
    qualifying_lineitems = dbc.FilterNode(
        lineitem_scan,
        (
            lineitem_scan.column("l_receiptdate")
            < dbc.lit_date(datetime.date(1995, 1, 1))
        )
        & (
            lineitem_scan.column("l_receiptdate")
            >= dbc.lit_date(datetime.date(1994, 1, 1))
        )
        & (
            (lineitem_scan.column("l_shipmode") == dbc.lit_string("MAIL"))
            | (lineitem_scan.column("l_shipmode") == dbc.lit_string("SHIP"))
        )
        & (
            lineitem_scan.column("l_shipdate")
            < lineitem_scan.column("l_commitdate")
        )
        & (
            lineitem_scan.column("l_commitdate")
            < lineitem_scan.column("l_receiptdate")
        ),
        preload_columns=(
            [
                "l_shipmode",
                "l_receiptdate",
            ]
            if compressed
            else ()
        ),
    )
    qualifying_lineitems = dbc.ProjectNode(
        qualifying_lineitems, ["l_shipmode", "l_orderkey"]
    )

    # Materialize selected build columns on their producer GPU before broadcasting dense values.
    qualifying_lineitems = dbc.MaterializeNode(
        qualifying_lineitems, ["l_shipmode", "l_orderkey"]
    )
    qualifying_lineitems = dbc.BroadcastNode(qualifying_lineitems)
    orders = builder.scan("orders", ["o_orderkey", "o_orderpriority"])
    # PlanLowering builds the logical right side. The highly selective lineitem input is smaller
    # than orders, but its order keys are not unique, so this must remain the generic join.
    orders_lineitem_join = dbc.InnerJoinNode(
        left=orders,
        right=qualifying_lineitems,
        left_keys=[orders.column("o_orderkey")],
        right_keys=[qualifying_lineitems.column("l_orderkey")],
        strategy=dbc.InnerJoinStrategy.GENERIC,
    )
    joined = dbc.ProjectNode(
        orders_lineitem_join, ["o_orderpriority", "l_shipmode"]
    )
    joined = dbc.MaterializeNode(joined, ["l_shipmode"])

    high_priority = (
        joined.column("o_orderpriority") == dbc.lit_string("1-URGENT")
    ) | (joined.column("o_orderpriority") == dbc.lit_string("2-HIGH"))
    low_priority = (
        joined.column("o_orderpriority") != dbc.lit_string("1-URGENT")
    ) & (joined.column("o_orderpriority") != dbc.lit_string("2-HIGH"))
    result = dbc.AggregationNode(
        input=joined,
        keys=[joined.column("l_shipmode")],
        aggregates=[
            dbc.sum(dbc.if_then_else(high_priority, 1, 0)).alias(
                "high_line_count"
            ),
            dbc.sum(dbc.if_then_else(low_priority, 1, 0)).alias(
                "low_line_count"
            ),
        ],
        strategy=dbc.GroupbyStrategy.LOCAL_PREAGG_THEN_GLOBAL,
        aggregate_preload_columns=["o_orderpriority"] if compressed else (),
    )
    gathered = dbc.GatherNode(result)
    result = dbc.AggregationNode(
        input=gathered,
        keys=[gathered.column("l_shipmode")],
        aggregates=[
            dbc.sum(gathered.column("high_line_count")).alias("high_line_count"),
            dbc.sum(gathered.column("low_line_count")).alias("low_line_count"),
        ],
        strategy=dbc.GroupbyStrategy.GLOBAL_ONLY,
    )
    result = dbc.SortNode(result, ["l_shipmode"])
    return builder.query(result)
