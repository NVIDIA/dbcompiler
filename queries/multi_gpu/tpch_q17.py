# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION is prohibited.

"""TPC-H Query 17 with explicit broadcast and gather exchanges."""

from __future__ import annotations

from typing import TYPE_CHECKING

import dbcompiler as dbc

if TYPE_CHECKING:
    import tpch


def build_query(builder: tpch.QueryBuilder) -> tpch.Query:
    """Broadcast qualifying parts and global quantity statistics to local lineitems."""
    compressed = builder.compression == "compressed"
    part_scan = builder.scan("part", ["p_partkey", "p_brand", "p_container"])
    qualifying_parts = dbc.FilterNode(
        part_scan,
        (part_scan.column("p_brand") == dbc.lit_string("Brand#23"))
        & (part_scan.column("p_container") == dbc.lit_string("MED BOX")),
    )
    qualifying_parts = dbc.ProjectNode(qualifying_parts, ["p_partkey"])

    qualifying_parts = dbc.BroadcastNode(qualifying_parts)

    lineitem_scan = builder.scan(
        "lineitem", ["l_partkey", "l_quantity", "l_extendedprice"]
    )
    part_join = dbc.InnerJoinNode(
        left=lineitem_scan,
        right=qualifying_parts,
        left_keys=[lineitem_scan.column("l_partkey")],
        right_keys=[qualifying_parts.column("p_partkey")],
        strategy=dbc.InnerJoinStrategy.DISTINCT_RIGHT_KEYS,
        left_preload_columns=["l_partkey"] if compressed else (),
    )
    qualifying_lineitems = dbc.ProjectNode(
        part_join, ["l_partkey", "l_quantity", "l_extendedprice"]
    )
    qualifying_lineitems = dbc.ReusableMaterializeNode(qualifying_lineitems)

    quantity_statistics = dbc.AggregationNode(
        input=qualifying_lineitems,
        keys=[qualifying_lineitems.column("l_partkey").alias("l_partkey")],
        aggregates=[
            dbc.sum(qualifying_lineitems.column("l_quantity")).alias("sum_quantity"),
            dbc.count().alias("quantity_count"),
        ],
        strategy=dbc.GroupbyStrategy.GLOBAL_ONLY,
        mapping_preload_columns=["l_partkey"] if compressed else (),
        aggregate_preload_columns=["l_quantity"] if compressed else (),
    )

    gathered = dbc.GatherNode(quantity_statistics)
    quantity_statistics = dbc.AggregationNode(
        input=gathered,
        keys=[gathered.column("l_partkey")],
        aggregates=[
            dbc.sum(gathered.column("sum_quantity")).alias("sum_quantity"),
            dbc.sum(gathered.column("quantity_count")).alias("quantity_count"),
        ],
        strategy=dbc.GroupbyStrategy.GLOBAL_ONLY,
    )
    quantity_statistics = dbc.BroadcastNode(quantity_statistics)

    # For every nonempty group, q < 0.2 * AVG(q) is equivalent to
    # q * COUNT(*) * 5 < SUM(q). This avoids truncating the DECIMAL64 average before the strict
    # comparison while keeping both sides of the comparison at scale two.
    scaled_quantity = (
        qualifying_lineitems.column("l_quantity")
        * dbc.cast_decimal64(quantity_statistics.column("quantity_count"), 0)
        * dbc.lit_decimal64(5, 0)
    )
    below_average_join = dbc.InnerJoinNode(
        left=qualifying_lineitems,
        right=quantity_statistics,
        left_keys=[qualifying_lineitems.column("l_partkey")],
        right_keys=[quantity_statistics.column("l_partkey")],
        residual_predicate=(
            scaled_quantity < quantity_statistics.column("sum_quantity")
        ),
        strategy=dbc.InnerJoinStrategy.DISTINCT_RIGHT_KEYS,
    )
    qualifying_prices = dbc.ProjectNode(below_average_join, ["l_extendedprice"])

    total_price = dbc.AggregationNode(
        input=qualifying_prices,
        aggregates=[
            dbc.sum(qualifying_prices.column("l_extendedprice")).alias("price_sum")
        ],
        aggregate_preload_columns=["l_extendedprice"] if compressed else (),
    )
    gathered = dbc.GatherNode(total_price)
    total_price = dbc.AggregationNode(
        input=gathered,
        aggregates=[
            dbc.sum(gathered.column("price_sum")).alias("price_sum"),
        ],
    )

    average_yearly = (
        total_price.column("price_sum") / dbc.lit_decimal64(7, 0)
    ).alias("avg_yearly")
    result = dbc.ProjectNode(total_price, [average_yearly])
    # A sort is also the terminal result sink; for this scalar query it preserves the single row.
    result = dbc.SortNode(result, ["avg_yearly"])
    return builder.query(result)
