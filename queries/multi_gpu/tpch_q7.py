# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION is prohibited.

"""TPC-H Query 7 with explicit broadcast and gather exchanges."""

from __future__ import annotations

import datetime
from typing import TYPE_CHECKING

import dbcompiler as dbc

if TYPE_CHECKING:
    import tpch


def build_query(builder: tpch.QueryBuilder) -> tpch.Query:
    """Broadcast dimension and order matches, then merge shipping revenue."""
    compressed = builder.compression == "compressed"
    nation_scan = builder.scan("nation", ["n_nationkey", "n_name"])
    filtered_nation = dbc.FilterNode(
        nation_scan,
        (nation_scan.column("n_name") == dbc.lit_string("FRANCE"))
        | (nation_scan.column("n_name") == dbc.lit_string("GERMANY")),
    )

    filtered_nation = dbc.BroadcastNode(filtered_nation)

    customer_scan = builder.scan("customer", ["c_custkey", "c_nationkey"])
    customer_nation_join = dbc.InnerJoinNode(
        left=customer_scan,
        right=filtered_nation,
        left_keys=[customer_scan.column("c_nationkey")],
        right_keys=[filtered_nation.column("n_nationkey")],
        strategy=dbc.InnerJoinStrategy.DISTINCT_RIGHT_KEYS,
        left_preload_columns=["c_nationkey"] if compressed else (),
    )
    customer_nation = dbc.ProjectNode(
        customer_nation_join, ["c_custkey", "n_name"]
    )

    # Compact selected keys and nation strings before broadcasting.
    customer_nation = dbc.ReusableMaterializeNode(customer_nation)
    customer_nation = dbc.BroadcastNode(customer_nation)

    orders_scan = builder.scan("orders", ["o_orderkey", "o_custkey"])
    orders_customer_join = dbc.InnerJoinNode(
        left=orders_scan,
        right=customer_nation,
        left_keys=[orders_scan.column("o_custkey")],
        right_keys=[customer_nation.column("c_custkey")],
        strategy=dbc.InnerJoinStrategy.DISTINCT_RIGHT_KEYS,
        left_preload_columns=["o_custkey"] if compressed else (),
    )
    orders_customer = dbc.ProjectNode(
        orders_customer_join, ["o_orderkey", "n_name"]
    )

    # Compact selected keys and nation strings before broadcasting.
    orders_customer = dbc.ReusableMaterializeNode(orders_customer)
    orders_customer = dbc.BroadcastNode(orders_customer)

    lineitem_scan = builder.scan(
        "lineitem",
        [
            "l_orderkey",
            "l_suppkey",
            "l_shipdate",
            "l_extendedprice",
            "l_discount",
        ],
    )
    shipdate_predicate = (
        lineitem_scan.column("l_shipdate")
        >= dbc.lit_date(datetime.date(1995, 1, 1))
    ) & (
        lineitem_scan.column("l_shipdate")
        <= dbc.lit_date(datetime.date(1996, 12, 31))
    )
    if (
        compressed and builder.probe_filter_mode == "residual"
    ):
        lineitem_probe = lineitem_scan
        probe_residual = shipdate_predicate
    else:
        lineitem_probe = dbc.FilterNode(lineitem_scan, shipdate_predicate)
        probe_residual = None
    lineitem_orders_join = dbc.InnerJoinNode(
        left=lineitem_probe,
        right=orders_customer,
        left_keys=[lineitem_probe.column("l_orderkey")],
        right_keys=[orders_customer.column("o_orderkey")],
        residual_predicate=probe_residual,
        strategy=dbc.InnerJoinStrategy.DISTINCT_RIGHT_KEYS,
    )
    shipping_rows = dbc.ProjectNode(
        lineitem_orders_join,
        ["n_name", "l_suppkey", "l_shipdate", "l_extendedprice", "l_discount"],
    )

    supplier_scan = builder.scan("supplier", ["s_suppkey", "s_nationkey"])
    supplier_nation_join = dbc.InnerJoinNode(
        left=supplier_scan,
        right=filtered_nation,
        left_keys=[supplier_scan.column("s_nationkey")],
        right_keys=[filtered_nation.column("n_nationkey")],
        strategy=dbc.InnerJoinStrategy.DISTINCT_RIGHT_KEYS,
    )
    supplier_nation = dbc.ProjectNode(
        supplier_nation_join, ["s_suppkey", "n_name"]
    )

    # Compact selected keys and nation strings before broadcasting.
    supplier_nation = dbc.ReusableMaterializeNode(supplier_nation)
    supplier_nation = dbc.BroadcastNode(supplier_nation)

    supplier_join = dbc.InnerJoinNode(
        left=shipping_rows,
        right=supplier_nation,
        left_keys=[shipping_rows.column("l_suppkey")],
        right_keys=[supplier_nation.column("s_suppkey")],
        residual_predicate=(
            shipping_rows.column("n_name") != supplier_nation.column("n_name")
        ),
        strategy=dbc.InnerJoinStrategy.DISTINCT_RIGHT_KEYS,
    )
    # The join has two columns named n_name. Positional projection keeps the supplier nation first
    # and customer nation second before the aggregate assigns their SQL output aliases.
    shipping_rows = dbc.ProjectNode(supplier_join, [6, 0, 2, 3, 4])
    shipping_rows = dbc.MaterializeNode(shipping_rows, [0, 1, 2])

    one = dbc.lit_decimal64(100, 2)
    volume = shipping_rows.column(3) * (one - shipping_rows.column(4))
    aggregated = dbc.AggregationNode(
        input=shipping_rows,
        keys=[
            shipping_rows.column(0).alias("supp_nation"),
            shipping_rows.column(1).alias("cust_nation"),
            dbc.year(shipping_rows.column(2)).alias("l_year"),
        ],
        aggregates=[dbc.sum(volume).alias("revenue")],
        strategy=dbc.GroupbyStrategy.GLOBAL_ONLY,
        mapping_preload_columns=["l_shipdate"] if compressed else (),
    )
    gathered = dbc.GatherNode(aggregated)
    aggregated = dbc.AggregationNode(
        input=gathered,
        keys=[
            gathered.column("supp_nation"),
            gathered.column("cust_nation"),
            gathered.column("l_year"),
        ],
        aggregates=[
            dbc.sum(gathered.column("revenue")).alias("revenue"),
        ],
        strategy=dbc.GroupbyStrategy.GLOBAL_ONLY,
    )

    aggregated = dbc.SortNode(
        aggregated,
        ["supp_nation", "cust_nation", "l_year"],
    )
    return builder.query(aggregated)
