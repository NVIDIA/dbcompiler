# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION is prohibited.

"""TPC-H Query 15 with explicit broadcast and gather exchanges."""

from __future__ import annotations

import datetime
from typing import TYPE_CHECKING

import dbcompiler as dbc

if TYPE_CHECKING:
    import tpch


def build_query(builder: tpch.QueryBuilder) -> tpch.Query:
    """Merge supplier revenues globally and broadcast all tied maximum suppliers."""
    compressed = builder.compression == "compressed"
    lineitem_scan = builder.scan(
        "lineitem",
        ["l_suppkey", "l_shipdate", "l_extendedprice", "l_discount"],
    )
    qualifying_lineitems = dbc.FilterNode(
        lineitem_scan,
        (
            lineitem_scan.column("l_shipdate")
            >= dbc.lit_date(datetime.date(1996, 1, 1))
        ) & (
            lineitem_scan.column("l_shipdate")
            < dbc.lit_date(datetime.date(1996, 4, 1))
        ),
        preload_columns=["l_shipdate"] if compressed else (),
    )
    qualifying_lineitems = dbc.ProjectNode(
        qualifying_lineitems,
        ["l_suppkey", "l_extendedprice", "l_discount"],
    )
    qualifying_lineitems = dbc.MaterializeNode(
        qualifying_lineitems,
        ["l_suppkey", "l_extendedprice", "l_discount"],
    )

    one = dbc.lit_decimal64(100, 2)
    revenue_value = qualifying_lineitems.column("l_extendedprice") * (
        one - qualifying_lineitems.column("l_discount")
    )
    revenue = dbc.AggregationNode(
        input=qualifying_lineitems,
        keys=[qualifying_lineitems.column("l_suppkey").alias("supplier_no")],
        aggregates=[dbc.sum(revenue_value).alias("total_revenue")],
        strategy=dbc.GroupbyStrategy.LOCAL_THEN_GLOBAL,
        mapping_preload_columns=["l_suppkey"] if compressed else (),
    )
    gathered = dbc.GatherNode(revenue)
    revenue = dbc.AggregationNode(
        input=gathered,
        keys=[gathered.column("supplier_no")],
        aggregates=[
            dbc.sum(gathered.column("total_revenue")).alias("total_revenue"),
        ],
        strategy=dbc.GroupbyStrategy.GLOBAL_ONLY,
    )

    revenue = dbc.ReusableMaterializeNode(revenue)

    maximum_revenue = dbc.AggregationNode(
        input=revenue,
        aggregates=[
            dbc.max(revenue.column("total_revenue")).alias("max_revenue")
        ],
        aggregate_preload_columns=["total_revenue"] if compressed else (),
    )
    maximum_suppliers_join = dbc.InnerJoinNode(
        left=revenue,
        right=maximum_revenue,
        left_keys=[revenue.column("total_revenue")],
        right_keys=[maximum_revenue.column("max_revenue")],
        strategy=dbc.InnerJoinStrategy.DISTINCT_RIGHT_KEYS,
    )
    maximum_suppliers = dbc.ProjectNode(
        maximum_suppliers_join, ["supplier_no", "total_revenue"]
    )

    maximum_suppliers = dbc.BroadcastNode(maximum_suppliers)

    supplier = builder.scan(
        "supplier", ["s_suppkey", "s_name", "s_address", "s_phone"]
    )
    supplier_revenue_join = dbc.InnerJoinNode(
        left=supplier,
        right=maximum_suppliers,
        left_keys=[supplier.column("s_suppkey")],
        right_keys=[maximum_suppliers.column("supplier_no")],
        strategy=dbc.InnerJoinStrategy.DISTINCT_RIGHT_KEYS,
    )
    result = dbc.ProjectNode(
        supplier_revenue_join,
        ["s_suppkey", "s_name", "s_address", "s_phone", "total_revenue"],
    )
    result = dbc.GatherNode(result)
    result = dbc.SortNode(result, ["s_suppkey"])
    return builder.query(result)
