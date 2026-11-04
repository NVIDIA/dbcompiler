# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

"""TPC-H Query 9 with shuffled order joins and broadcast dimensions."""

from __future__ import annotations

from typing import TYPE_CHECKING

import dbcompiler as dbc

if TYPE_CHECKING:
    import tpch


def build_query(builder: tpch.QueryBuilder) -> tpch.Query:
    """Shuffle profit rows and orders by key, then merge profit by nation and year."""
    compressed = builder.compression == "compressed"
    nation = builder.scan("nation", ["n_nationkey", "n_name"])

    nation = dbc.BroadcastNode(nation)

    part_scan = builder.scan("part", ["p_partkey", "p_name"])
    green_parts = dbc.FilterNode(
        part_scan, part_scan.column("p_name").contains("green")
    )
    green_part_keys = dbc.ProjectNode(green_parts, ["p_partkey"])

    green_part_keys = dbc.BroadcastNode(dbc.ReusableMaterializeNode(green_part_keys))

    supplier = builder.scan("supplier", ["s_suppkey", "s_nationkey"])

    supplier = dbc.BroadcastNode(dbc.ReusableMaterializeNode(supplier))

    partsupp = builder.scan(
        "partsupp", ["ps_suppkey", "ps_partkey", "ps_supplycost"]
    )
    green_partsupp_join = dbc.InnerJoinNode(
        left=partsupp,
        right=green_part_keys,
        left_keys=[partsupp.column("ps_partkey")],
        right_keys=[green_part_keys.column("p_partkey")],
        strategy=dbc.InnerJoinStrategy.DISTINCT_RIGHT_KEYS,
        left_preload_columns=["ps_partkey"] if compressed else (),
    )
    # The part build is a membership set; its key is not carried beyond the join.
    green_partsupp = dbc.ProjectNode(
        green_partsupp_join,
        ["ps_suppkey", "ps_partkey", "ps_supplycost"],
    )
    partsupp_supplier_join = dbc.InnerJoinNode(
        left=green_partsupp,
        right=supplier,
        left_keys=[green_partsupp.column("ps_suppkey")],
        right_keys=[supplier.column("s_suppkey")],
        strategy=dbc.InnerJoinStrategy.DISTINCT_RIGHT_KEYS,
    )
    partsupp_supplier = dbc.ProjectNode(
        partsupp_supplier_join,
        ["ps_suppkey", "ps_partkey", "ps_supplycost", "s_nationkey"],
    )

    partsupp_supplier = dbc.BroadcastNode(dbc.ReusableMaterializeNode(partsupp_supplier))

    lineitem = builder.scan(
        "lineitem",
        [
            "l_suppkey",
            "l_partkey",
            "l_orderkey",
            "l_extendedprice",
            "l_discount",
            "l_quantity",
        ],
    )
    lineitem_partsupp_join = dbc.InnerJoinNode(
        left=lineitem,
        right=partsupp_supplier,
        left_keys=[lineitem.column("l_suppkey"), lineitem.column("l_partkey")],
        right_keys=[
            partsupp_supplier.column("ps_suppkey"),
            partsupp_supplier.column("ps_partkey"),
        ],
        strategy=dbc.InnerJoinStrategy.DISTINCT_RIGHT_KEYS,
        left_preload_columns=(
            ["l_suppkey", "l_partkey"] if compressed else None
        ),
    )
    profit_lineitems = dbc.ProjectNode(
        lineitem_partsupp_join,
        [
            "l_orderkey",
            "l_extendedprice",
            "l_discount",
            "l_quantity",
            "ps_supplycost",
            "s_nationkey",
        ],
    )
    # Compute profit before shuffling so the exchange carries only the key, nation, and amount.
    one = dbc.lit_decimal64(100, 2)
    amount = profit_lineitems.column("l_extendedprice") * (
        one - profit_lineitems.column("l_discount")
    ) - profit_lineitems.column("ps_supplycost") * profit_lineitems.column("l_quantity")
    profit_lineitems = dbc.ProjectNode(
        profit_lineitems, ["l_orderkey", "s_nationkey", amount.alias("amount")]
    )
    profit_lineitems = dbc.ShuffleNode(
        profit_lineitems, dbc.HashPartitioner([profit_lineitems.column("l_orderkey")])
    )

    orders = builder.scan("orders", ["o_orderkey", "o_orderdate"])
    orders = dbc.ShuffleNode(
        orders, dbc.HashPartitioner([orders.column("o_orderkey")])
    )
    orders_lineitems_join = dbc.InnerJoinNode(
        left=orders,
        right=profit_lineitems,
        left_keys=[orders.column("o_orderkey")],
        right_keys=[profit_lineitems.column("l_orderkey")],
        strategy=dbc.InnerJoinStrategy.GENERIC,
        left_preload_columns=["o_orderkey"] if compressed else (),
    )
    orders_lineitems = dbc.ProjectNode(
        orders_lineitems_join,
        [
            "o_orderdate",
            "amount",
            "s_nationkey",
        ],
    )
    nation_join = dbc.InnerJoinNode(
        left=orders_lineitems,
        right=nation,
        left_keys=[orders_lineitems.column("s_nationkey")],
        right_keys=[nation.column("n_nationkey")],
        strategy=dbc.InnerJoinStrategy.DISTINCT_RIGHT_KEYS,
    )
    profit_rows = dbc.ProjectNode(
        nation_join,
        [
            "o_orderdate",
            "amount",
            "n_name",
        ],
    )
    profit_rows = dbc.MaterializeNode(profit_rows, ["o_orderdate", "n_name"])

    plan = dbc.AggregationNode(
        input=profit_rows,
        keys=[
            profit_rows.column("n_name").alias("nation"),
            dbc.year(profit_rows.column("o_orderdate")).alias("o_year"),
        ],
        aggregates=[dbc.sum(profit_rows.column("amount")).alias("sum_profit")],
        strategy=dbc.GroupbyStrategy.LOCAL_THEN_GLOBAL,
    )
    gathered = dbc.GatherNode(plan)
    plan = dbc.AggregationNode(
        input=gathered,
        keys=[gathered.column("nation"), gathered.column("o_year")],
        aggregates=[dbc.sum(gathered.column("sum_profit")).alias("sum_profit")],
        strategy=dbc.GroupbyStrategy.GLOBAL_ONLY,
    )
    plan = dbc.SortNode(
        plan,
        ["nation", dbc.SortKey("o_year", ascending=False)],
    )
    return builder.query(plan)
