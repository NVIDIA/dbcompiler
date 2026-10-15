# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

"""TPC-H Query 21 with replicated candidate builds and distributed match masks."""

from __future__ import annotations

from typing import TYPE_CHECKING

import dbcompiler as dbc

if TYPE_CHECKING:
    import tpch


def build_query(builder: tpch.QueryBuilder) -> tpch.Query:
    """Build Q21 using partitioned scans and globally reduced match masks."""
    compressed = builder.compression == "compressed"
    nation_scan = builder.scan("nation", ["n_nationkey", "n_name"])
    saudi_nation = dbc.FilterNode(
        nation_scan,
        nation_scan.column("n_name") == dbc.lit_string("SAUDI ARABIA"),
    )

    saudi_nation = dbc.BroadcastNode(dbc.ReusableMaterializeNode(saudi_nation))

    supplier = builder.scan("supplier", ["s_suppkey", "s_name", "s_nationkey"])
    supplier_nation_join = dbc.InnerJoinNode(
        left=supplier,
        right=saudi_nation,
        left_keys=[supplier.column("s_nationkey")],
        right_keys=[saudi_nation.column("n_nationkey")],
        strategy=dbc.InnerJoinStrategy.DISTINCT_RIGHT_KEYS,
    )
    # Reuse the selected supplier lookup for candidate filtering and the final name lookup.
    supplier_nation = dbc.ProjectNode(
        supplier_nation_join,
        ["s_suppkey", "s_name"],
    )
    supplier_nation = dbc.BroadcastNode(dbc.ReusableMaterializeNode(supplier_nation))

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
    # Carry only numeric keys through the selection joins to avoid repeatedly compacting names.
    lineitem_supplier = dbc.ProjectNode(
        lineitem_supplier_join,
        ["l_orderkey", "l_suppkey"],
    )
    lineitem_supplier = dbc.BroadcastNode(dbc.ReusableMaterializeNode(lineitem_supplier))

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
        replicated_build=True,
    )
    no_late_other_supplier = dbc.ProjectNode(
        no_late_other_supplier_join, ["l_orderkey", "l_suppkey"]
    )
    no_late_other_supplier = dbc.BroadcastNode(
        dbc.ReusableMaterializeNode(no_late_other_supplier)
    )

    orders = builder.scan("orders", ["o_orderkey", "o_orderstatus"])
    finalized_orders = dbc.SemiJoinNode(
        left=no_late_other_supplier,
        right=orders,
        left_keys=[no_late_other_supplier.column("l_orderkey")],
        right_keys=[orders.column("o_orderkey")],
        residual_predicate=(orders.column("o_orderstatus") == dbc.lit_string("F")),
        build_strategy=dbc.JoinBuildStrategy.BUILD_LEFT,
        replicated_build=True,
        right_preload_columns=["o_orderkey"] if compressed else (),
    )
    finalized_orders = dbc.BroadcastNode(dbc.ReusableMaterializeNode(finalized_orders))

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
        replicated_build=True,
    )
    supplier_keys = dbc.ProjectNode(has_other_supplier_join, ["l_suppkey"])
    supplier_keys = dbc.MaterializeNode(supplier_keys, ["l_suppkey"])
    supplier_counts = dbc.AggregationNode(
        input=supplier_keys,
        keys=[supplier_keys.column("l_suppkey")],
        aggregates=[dbc.count().alias("numwait")],
        strategy=dbc.GroupbyStrategy.GLOBAL_ONLY,
    )
    named_counts = dbc.InnerJoinNode(
        left=supplier_counts,
        right=supplier_nation,
        left_keys=[supplier_counts.column("l_suppkey")],
        right_keys=[supplier_nation.column("s_suppkey")],
        strategy=dbc.InnerJoinStrategy.DISTINCT_RIGHT_KEYS,
    )
    plan = dbc.ProjectNode(named_counts, ["s_name", "numwait"])
    plan = dbc.MaterializeNode(plan, ["s_name", "numwait"])

    gathered = dbc.GatherNode(plan)
    plan = dbc.AggregationNode(
        input=gathered,
        keys=[gathered.column("s_name")],
        aggregates=[dbc.sum(gathered.column("numwait")).alias("numwait")],
        strategy=dbc.GroupbyStrategy.GLOBAL_ONLY,
    )
    plan = dbc.SortNode(
        plan,
        [dbc.SortKey("numwait", ascending=False), "s_name"],
    )
    return builder.query(plan, limit=100)
