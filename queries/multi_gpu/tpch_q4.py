# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

"""TPC-H Query 4 with broadcast orders and partitioned match-mask reduction."""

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
    # Broadcast only selected values and string bytes, rather than their full source buffers.
    orders = dbc.BroadcastNode(dbc.ReusableMaterializeNode(orders))

    lineitem = builder.scan(
        "lineitem", ["l_orderkey", "l_commitdate", "l_receiptdate"]
    )
    # Keep the probe key's RLE runs intact and evaluate the date condition inside the join.
    matched_orders = dbc.SemiJoinNode(
        left=orders,
        right=lineitem,
        left_keys=[orders.column("o_orderkey")],
        right_keys=[lineitem.column("l_orderkey")],
        residual_predicate=(lineitem.column("l_commitdate") < lineitem.column("l_receiptdate")),
        replicated_build=True,
    )

    # Each instance merges masks for its assigned row ranges, emitting each matched order once.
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
