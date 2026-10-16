# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION is prohibited.

"""TPC-H Query 13 with explicit distributed exchanges."""

from __future__ import annotations

from typing import TYPE_CHECKING

import dbcompiler as dbc

if TYPE_CHECKING:
    import tpch


def build_query(builder: tpch.QueryBuilder) -> tpch.Query:
    """Merge order counts by customer before counting the customer distribution."""
    compressed = builder.compression == "compressed"
    customer = builder.scan("customer", ["c_custkey"])
    orders_scan = builder.scan(
        "orders", ["o_custkey", "o_comment"]
    )
    orders_scan = dbc.MaterializeNode(orders_scan, relocate_columns=["o_comment"])
    qualifying_orders = dbc.FilterNode(
        orders_scan,
        ~orders_scan.column("o_comment").string_match("special", "requests"),
    )
    qualifying_orders = dbc.ProjectNode(
        qualifying_orders, ["o_custkey"]
    )

    # Route both sides by customer key. Each group join then sees every order for its customers,
    # including the complete absence of qualifying orders, which must produce a zero count.
    qualifying_orders = dbc.ShuffleNode(
        qualifying_orders, dbc.HashPartitioner([qualifying_orders.column("o_custkey")])
    )
    customer = dbc.ShuffleNode(
        customer, dbc.HashPartitioner([customer.column("c_custkey")])
    )
    customer_counts = dbc.DistinctBuildKeyGroupJoinNode(
        left=customer,
        right=qualifying_orders,
        left_keys=[customer.column("c_custkey")],
        right_keys=[qualifying_orders.column("o_custkey")],
        group_keys=[customer.column("c_custkey")],
        aggregates=[dbc.count().alias("c_count")],
        strategy=dbc.GroupJoinStrategy.PREAGGREGATE,
    )
    distribution = dbc.AggregationNode(
        input=customer_counts,
        keys=[customer_counts.column("c_count")],
        aggregates=[dbc.count().alias("custdist")],
        strategy=dbc.GroupbyStrategy.LOCAL_PREAGG_THEN_GLOBAL,
        hash_function=dbc.GroupbyHashFunction.IDENTITY,
        mapping_preload_columns=["c_count"] if compressed else (),
    )
    gathered = dbc.GatherNode(distribution)
    distribution = dbc.AggregationNode(
        input=gathered,
        keys=[gathered.column("c_count")],
        aggregates=[dbc.sum(gathered.column("custdist")).alias("custdist")],
        strategy=dbc.GroupbyStrategy.GLOBAL_ONLY,
    )
    result = dbc.SortNode(
        distribution,
        [
            dbc.SortKey("custdist", ascending=False),
            dbc.SortKey("c_count", ascending=False),
        ],
    )
    return builder.query(result)
