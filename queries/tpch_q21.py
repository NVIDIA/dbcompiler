# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

"""TPC-H Query 21 plan for the shared Python TPC-H runner."""

from __future__ import annotations

from typing import TYPE_CHECKING

import dbcompiler as dbc

if TYPE_CHECKING:
    import tpch


def build_query(builder: tpch.QueryBuilder) -> tpch.Query:
    """Build the same build-left semi/anti-join plan as ``tpch_q21.cpp``."""
    compressed = builder.compression == "compressed"
    nation_scan = builder.scan("nation", ["n_nationkey", "n_name"])
    saudi_nation = dbc.FilterNode(
        nation_scan,
        nation_scan.column("n_name") == dbc.lit_string("SAUDI ARABIA"),
    )

    supplier = builder.scan("supplier", ["s_suppkey", "s_name", "s_nationkey"])
    supplier_nation_join = dbc.InnerJoinNode(
        left=supplier,
        right=saudi_nation,
        left_keys=[supplier.column("s_nationkey")],
        right_keys=[saudi_nation.column("n_nationkey")],
        strategy=dbc.InnerJoinStrategy.DISTINCT_RIGHT_KEYS,
    )
    # The native plan keeps the supplier columns but no nation build output.
    supplier_nation = dbc.ProjectNode(
        supplier_nation_join,
        ["s_suppkey", "s_name", "s_nationkey"],
    )

    lineitem_l1 = builder.scan(
        "lineitem", ["l_orderkey", "l_suppkey", "l_commitdate", "l_receiptdate"]
    )
    lineitem_supplier_join = dbc.InnerJoinNode(
        left=lineitem_l1,
        right=supplier_nation,
        left_keys=[lineitem_l1.column("l_suppkey")],
        right_keys=[supplier_nation.column("s_suppkey")],
        residual_predicate=(
            lineitem_l1.column("l_receiptdate")
            > lineitem_l1.column("l_commitdate")
        ),
        strategy=dbc.InnerJoinStrategy.DISTINCT_RIGHT_KEYS,
        left_preload_columns=["l_suppkey"] if compressed else (),
    )
    # The supplier build contributes only s_name. l1's dates are available to the fused late-line
    # predicate but are not carried by the build-left anti join.
    lineitem_supplier = dbc.ProjectNode(
        lineitem_supplier_join,
        ["l_orderkey", "l_suppkey", "l_commitdate", "l_receiptdate", "s_name"],
    )
    lineitem_supplier = dbc.MaterializeNode(
        lineitem_supplier, ["l_orderkey", "l_suppkey"]
    )

    lineitem_l3 = builder.scan(
        "lineitem", ["l_orderkey", "l_suppkey", "l_commitdate", "l_receiptdate"]
    )
    no_late_other_supplier_join = dbc.AntiJoinNode(
        left=lineitem_supplier,
        right=lineitem_l3,
        left_keys=[lineitem_supplier.column("l_orderkey")],
        right_keys=[lineitem_l3.column("l_orderkey")],
        residual_predicate=(
            (lineitem_supplier.column("l_suppkey") != lineitem_l3.column("l_suppkey"))
            & (
                lineitem_l3.column("l_receiptdate")
                > lineitem_l3.column("l_commitdate")
            )
        ),
        build_strategy=dbc.JoinBuildStrategy.BUILD_LEFT,
    )
    no_late_other_supplier = dbc.ProjectNode(
        no_late_other_supplier_join, ["l_orderkey", "l_suppkey", "s_name"]
    )
    no_late_other_supplier = dbc.MaterializeNode(
        no_late_other_supplier, ["l_orderkey"]
    )

    orders = builder.scan("orders", ["o_orderkey", "o_orderstatus"])
    finalized_orders = dbc.SemiJoinNode(
        left=no_late_other_supplier,
        right=orders,
        left_keys=[no_late_other_supplier.column("l_orderkey")],
        right_keys=[orders.column("o_orderkey")],
        residual_predicate=(orders.column("o_orderstatus") == dbc.lit_string("F")),
        build_strategy=dbc.JoinBuildStrategy.BUILD_LEFT,
        right_preload_columns=["o_orderkey"] if compressed else (),
    )
    finalized_orders = dbc.MaterializeNode(
        finalized_orders, ["l_orderkey", "l_suppkey"]
    )

    lineitem_l2 = builder.scan("lineitem", ["l_orderkey", "l_suppkey"])
    has_other_supplier_join = dbc.SemiJoinNode(
        left=finalized_orders,
        right=lineitem_l2,
        left_keys=[finalized_orders.column("l_orderkey")],
        right_keys=[lineitem_l2.column("l_orderkey")],
        residual_predicate=(
            finalized_orders.column("l_suppkey") != lineitem_l2.column("l_suppkey")
        ),
        build_strategy=dbc.JoinBuildStrategy.BUILD_LEFT,
    )
    supplier_names = dbc.ProjectNode(has_other_supplier_join, ["s_name"])
    supplier_names = dbc.MaterializeNode(supplier_names, ["s_name"])

    plan = dbc.AggregationNode(
        input=supplier_names,
        keys=[supplier_names.column("s_name")],
        aggregates=[dbc.count().alias("numwait")],
        strategy=dbc.GroupbyStrategy.LOCAL_THEN_GLOBAL,
    )
    plan = dbc.SortNode(
        plan,
        [dbc.SortKey("numwait", ascending=False), "s_name"],
    )
    return builder.query(plan, limit=100)
