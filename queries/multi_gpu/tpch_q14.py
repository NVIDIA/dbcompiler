# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

"""TPC-H Query 14 with explicit multi-GPU exchanges."""

from __future__ import annotations

import datetime
from typing import TYPE_CHECKING

import dbcompiler as dbc

if TYPE_CHECKING:
    import tpch


def build_query(builder: tpch.QueryBuilder) -> tpch.Query:
    """Broadcast qualifying lineitems and compute the ratio after merging totals."""
    compressed = builder.compression == "compressed"
    lineitem_scan = builder.scan(
        "lineitem",
        ["l_partkey", "l_extendedprice", "l_discount", "l_shipdate"],
    )
    qualifying_lineitems = dbc.FilterNode(
        lineitem_scan,
        (
            lineitem_scan.column("l_shipdate")
            >= dbc.lit_date(datetime.date(1995, 9, 1))
        )
        & (
            lineitem_scan.column("l_shipdate")
            < dbc.lit_date(datetime.date(1995, 10, 1))
        ),
        preload_columns=["l_shipdate"] if compressed else (),
    )

    one = dbc.lit_decimal64(100, 2)
    revenue = (
        qualifying_lineitems.column("l_extendedprice")
        * (one - qualifying_lineitems.column("l_discount"))
    ).alias("revenue")
    qualifying_lineitems = dbc.ProjectNode(
        qualifying_lineitems, ["l_partkey", revenue]
    )

    # Materialize selected keys on their producer GPU before broadcasting the dense values.
    qualifying_lineitems = dbc.MaterializeNode(qualifying_lineitems, ["l_partkey"])
    qualifying_lineitems = dbc.BroadcastNode(qualifying_lineitems)
    part_scan = builder.scan("part", ["p_partkey", "p_type"])
    part_join = dbc.InnerJoinNode(
        left=part_scan,
        right=qualifying_lineitems,
        left_keys=[part_scan.column("p_partkey")],
        right_keys=[qualifying_lineitems.column("l_partkey")],
        strategy=dbc.InnerJoinStrategy.GENERIC,
    )
    revenue_rows = dbc.ProjectNode(part_join, ["revenue", "p_type"])
    revenue_rows = dbc.MaterializeNode(revenue_rows, ["p_type"])

    zero = dbc.lit_decimal64(0, 4)
    promo_revenue = dbc.if_then_else(
        revenue_rows.column("p_type").starts_with("PROMO"),
        revenue_rows.column("revenue"),
        zero,
    )
    aggregated = dbc.AggregationNode(
        input=revenue_rows,
        aggregates=[
            dbc.sum(promo_revenue).alias("promo_sum"),
            dbc.sum(revenue_rows.column("revenue")).alias("total_sum"),
        ],
    )

    gathered = dbc.GatherNode(aggregated)
    aggregated = dbc.AggregationNode(
        input=gathered,
        aggregates=[
            dbc.sum(gathered.column("promo_sum")).alias("promo_sum"),
            dbc.sum(gathered.column("total_sum")).alias("total_sum"),
        ],
    )

    # Keep four fractional digits in the ratio without upscaling the large numerator. Multiplying
    # by an integer-scale 100 then produces the SQL percentage at the same scale.
    promo_percentage = (
        aggregated.column("promo_sum")
        / dbc.cast_decimal64(aggregated.column("total_sum"), 0)
        * dbc.lit_decimal64(100, 0)
    ).alias("promo_revenue")
    result = dbc.ProjectNode(aggregated, [promo_percentage])
    # A sort is also the terminal result sink; for this scalar query it preserves the single row.
    result = dbc.SortNode(result, ["promo_revenue"])
    return builder.query(result)
