# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

"""TPC-H Query 4 plan for the shared Python TPC-H runner."""

from __future__ import annotations

import datetime
from typing import TYPE_CHECKING

import dbcompiler as dbc

if TYPE_CHECKING:
    import tpch


def build_query(builder: tpch.QueryBuilder) -> tpch.Query:
    """Build Q4."""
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

    lineitem = builder.scan(
        "lineitem", ["l_orderkey", "l_commitdate", "l_receiptdate"]
    )
    matched_orders = dbc.SemiJoinNode(
        left=orders,
        right=lineitem,
        left_keys=[orders.column("o_orderkey")],
        right_keys=[lineitem.column("l_orderkey")],
        residual_predicate=(
            lineitem.column("l_commitdate") < lineitem.column("l_receiptdate")
        ),
    )
    plan = dbc.AggregationNode(
        input=matched_orders,
        keys=[matched_orders.column("o_orderpriority")],
        aggregates=[dbc.count().alias("order_count")],
        mapping_preload_columns=["o_orderpriority"] if compressed else (),
    )
    plan = dbc.SortNode(plan, ["o_orderpriority"])
    return builder.query(plan)
