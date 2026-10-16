# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION is prohibited.

"""TPC-H Query 22 with explicit distributed exchanges."""

from __future__ import annotations

from typing import TYPE_CHECKING

import dbcompiler as dbc

if TYPE_CHECKING:
    import tpch

country_codes = ("13", "31", "23", "29", "30", "18", "17")


def build_query(builder: tpch.QueryBuilder) -> tpch.Query:
    """Use global balance statistics and a distributed anti-join match-mask reduction."""
    compressed = builder.compression == "compressed"
    customer_scan = builder.scan("customer", ["c_custkey", "c_phone", "c_acctbal"])
    # The country code is the first two characters of the phone number. Computing it once here
    # gives the filter, and later the group-by, a plain string column to work with.
    coded_customers = dbc.ProjectNode(
        customer_scan,
        [
            "c_custkey",
            customer_scan.column("c_phone").substring(1, 2).alias("cntrycode"),
            "c_acctbal",
        ],
    )
    in_country_list = None
    for code in country_codes:
        condition = coded_customers.column("cntrycode") == dbc.lit_string(code)
        in_country_list = condition if in_country_list is None else in_country_list | condition
    qualifying_customers = dbc.FilterNode(coded_customers, in_country_list)
    qualifying_customers = dbc.ReusableMaterializeNode(qualifying_customers)

    # The subquery's avg(c_acctbal) over positive balances is kept as a sum and a count, so the
    # comparison below stays exact: c_acctbal > sum / count  <=>  c_acctbal * count > sum.
    balance_statistics = dbc.AggregationNode(
        input=qualifying_customers,
        predicate=qualifying_customers.column("c_acctbal") > dbc.lit_decimal64(0, 2),
        aggregates=[
            dbc.sum(qualifying_customers.column("c_acctbal")).alias("balance_total"),
            dbc.count().alias("balance_count"),
        ],
    )
    gathered = dbc.GatherNode(balance_statistics)
    balance_statistics = dbc.AggregationNode(
        input=gathered,
        aggregates=[
            dbc.sum(gathered.column("balance_total")).alias("balance_total"),
            dbc.sum(gathered.column("balance_count")).alias("balance_count"),
        ],
    )
    balance_statistics = dbc.BroadcastNode(balance_statistics)
    above_average = dbc.SingletonJoinNode(
        left=qualifying_customers,
        right=balance_statistics,
        predicate=(
            qualifying_customers.column("c_acctbal")
            * dbc.cast_decimal64(balance_statistics.column("balance_count"), 0)
            > balance_statistics.column("balance_total")
        ),
    )

    # Every order shard must check the same candidates. The anti join reduces matches globally
    # and assigns each surviving customer to exactly one output instance.
    above_average = dbc.BroadcastNode(dbc.ReusableMaterializeNode(above_average))

    orders_scan = builder.scan("orders", ["o_custkey"])
    # The remaining customers are far fewer than the orders, so build the anti join on them and
    # stream the orders through it.
    without_orders = dbc.AntiJoinNode(
        left=above_average,
        right=orders_scan,
        left_keys=[above_average.column("c_custkey")],
        right_keys=[orders_scan.column("o_custkey")],
        build_strategy=dbc.JoinBuildStrategy.BUILD_LEFT,
        replicated_build=True,
    )

    result = dbc.AggregationNode(
        input=without_orders,
        keys=[without_orders.column("cntrycode")],
        aggregates=[
            dbc.count().alias("numcust"),
            dbc.sum(without_orders.column("c_acctbal")).alias("totacctbal"),
        ],
        aggregate_preload_columns=["c_acctbal"] if compressed else (),
    )
    gathered = dbc.GatherNode(result)
    result = dbc.AggregationNode(
        input=gathered,
        keys=[gathered.column("cntrycode")],
        aggregates=[
            dbc.sum(gathered.column("numcust")).alias("numcust"),
            dbc.sum(gathered.column("totacctbal")).alias("totacctbal"),
        ],
        strategy=dbc.GroupbyStrategy.GLOBAL_ONLY,
    )
    result = dbc.SortNode(result, ["cntrycode"])
    return builder.query(result)
