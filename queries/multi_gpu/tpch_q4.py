# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

"""TPC-H Query 4 with a hash-shuffled semi join and gathered partial counts."""

from __future__ import annotations

import datetime
from typing import TYPE_CHECKING

import dbcompiler as dbc

if TYPE_CHECKING:
    import tpch


def build_query(builder: tpch.QueryBuilder) -> tpch.Query:
    """Build Q4 for any number of parallel instances."""
    compressed = builder.compression == "compressed"
    orders_scan = builder.scan(
        "orders", ["o_orderkey", "o_orderdate", "o_orderpriority"]
    )
    orders = dbc.FilterNode(
        orders_scan,
        (orders_scan.column("o_orderdate") >= dbc.lit_date(datetime.date(1993, 7, 1)))
        & (orders_scan.column("o_orderdate") < dbc.lit_date(datetime.date(1993, 10, 1))),
        preload_columns=["o_orderdate"] if compressed else None,
    )
    orders = dbc.ProjectNode(orders, ["o_orderkey", "o_orderpriority"])

    lineitem_scan = builder.scan(
        "lineitem", ["l_orderkey", "l_commitdate", "l_receiptdate"]
    )
    qualifying_lineitems = dbc.FilterNode(
        lineitem_scan,
        lineitem_scan.column("l_commitdate") < lineitem_scan.column("l_receiptdate"),
        preload_columns=(
            ["l_commitdate", "l_receiptdate"] if compressed else None
        ),
    )
    qualifying_lineitems = dbc.ProjectNode(qualifying_lineitems, ["l_orderkey"])

    orders = dbc.ShuffleNode(
        orders, dbc.HashPartitioner([orders.column("o_orderkey")])
    )
    qualifying_lineitems = dbc.ShuffleNode(
        qualifying_lineitems,
        dbc.HashPartitioner([qualifying_lineitems.column("l_orderkey")]),
    )
    matched_orders = dbc.SemiJoinNode(
        left=orders,
        right=qualifying_lineitems,
        left_keys=[orders.column("o_orderkey")],
        right_keys=[qualifying_lineitems.column("l_orderkey")],
    )

    local_counts = dbc.AggregationNode(
        input=matched_orders,
        keys=[matched_orders.column("o_orderpriority")],
        aggregates=[dbc.count().alias("order_count")],
    )
    gathered = dbc.GatherNode(local_counts)
    merged = dbc.AggregationNode(
        input=gathered,
        keys=[gathered.column("o_orderpriority")],
        aggregates=[
            dbc.sum(gathered.column("order_count")).alias("order_count")
        ],
        strategy=dbc.GroupbyStrategy.GLOBAL_ONLY,
    )
    result = dbc.SortNode(merged, ["o_orderpriority"])
    return builder.query(result)
