# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION is prohibited.

"""TPC-H Query 13 plan for the shared Python TPC-H runner."""

from __future__ import annotations

from typing import TYPE_CHECKING

import dbcompiler as dbc

if TYPE_CHECKING:
    import tpch


def build_query(
    builder: tpch.QueryBuilder,
    group_join_strategy: dbc.GroupJoinStrategy | None = (
        dbc.GroupJoinStrategy.PREAGGREGATE
    ),
    outer_join_build_strategy: dbc.JoinBuildStrategy = dbc.JoinBuildStrategy.BUILD_LEFT,
    outer_join_strategy: dbc.OuterJoinStrategy | None = None,
) -> tpch.Query:
    """Build Q13 with GroupJoin preaggregation by default.

    A concrete ``group_join_strategy`` selects that GroupJoin implementation. ``None`` keeps the
    separate OuterJoin-then-GroupBy plan available for regression benchmarks.
    """
    compressed = builder.compression == "compressed"
    customer = builder.scan("customer", ["c_custkey"])
    orders_scan = builder.scan(
        "orders", ["o_custkey", "o_orderkey", "o_comment"]
    )
    orders_scan = dbc.MaterializeNode(orders_scan, relocate_columns=["o_comment"])
    qualifying_orders = dbc.FilterNode(
        orders_scan,
        ~orders_scan.column("o_comment").string_match("special", "requests"),
    )
    qualifying_orders = dbc.ProjectNode(
        qualifying_orders, ["o_custkey", "o_orderkey"]
    )

    if group_join_strategy is not None:
        customer_counts = dbc.DistinctBuildKeyGroupJoinNode(
            left=customer,
            right=qualifying_orders,
            left_keys=[customer.column("c_custkey")],
            right_keys=[qualifying_orders.column("o_custkey")],
            group_keys=[customer.column("c_custkey")],
            aggregates=[
                dbc.count(qualifying_orders.column("o_orderkey")).alias("c_count")
            ],
            strategy=group_join_strategy,
            preaggregate_hash_function=dbc.GroupbyHashFunction.IDENTITY,
            preaggregate_cardinality_upper_bound=customer,
            right_preload_columns=["o_custkey"] if compressed else (),
        )
    else:
        if outer_join_strategy is None:
            outer_join_strategy = (
                dbc.OuterJoinStrategy.DISTINCT_BUILD_KEYS
                if outer_join_build_strategy == dbc.JoinBuildStrategy.BUILD_LEFT
                else dbc.OuterJoinStrategy.GENERIC
            )
        customer_orders = dbc.LeftOuterJoinNode(
            left=customer,
            right=qualifying_orders,
            left_keys=[customer.column("c_custkey")],
            right_keys=[qualifying_orders.column("o_custkey")],
            build_strategy=outer_join_build_strategy,
            strategy=outer_join_strategy,
        )
        customer_orders = dbc.ProjectNode(
            customer_orders, ["c_custkey", "o_orderkey"]
        )
        customer_counts = dbc.AggregationNode(
            input=customer_orders,
            keys=[customer_orders.column("c_custkey")],
            aggregates=[
                dbc.count(customer_orders.column("o_orderkey")).alias("c_count")
            ],
            strategy=dbc.GroupbyStrategy.GLOBAL_ONLY,
            hash_function=dbc.GroupbyHashFunction.IDENTITY,
            cardinality_upper_bound=customer,
        )
    distribution = dbc.AggregationNode(
        input=customer_counts,
        keys=[customer_counts.column("c_count")],
        aggregates=[dbc.count().alias("custdist")],
        strategy=dbc.GroupbyStrategy.LOCAL_PREAGG_THEN_GLOBAL,
        hash_function=dbc.GroupbyHashFunction.IDENTITY,
        mapping_preload_columns=["c_count"] if compressed else (),
    )
    result = dbc.SortNode(
        distribution,
        [
            dbc.SortKey("custdist", ascending=False),
            dbc.SortKey("c_count", ascending=False),
        ],
    )
    return builder.query(result)
