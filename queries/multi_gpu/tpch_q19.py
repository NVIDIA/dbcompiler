# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION is prohibited.

"""TPC-H Query 19 with explicit multi-GPU exchanges."""

from __future__ import annotations

from typing import TYPE_CHECKING

import dbcompiler as dbc

if TYPE_CHECKING:
    import tpch


def _equals_any(expression: dbc.Expression, values: tuple[str, ...]) -> dbc.Expression:
    """Build a short-circuiting disjunction of literal STRING equalities."""
    predicate = expression == dbc.lit_string(values[0])
    for value in values[1:]:
        predicate = predicate | (expression == dbc.lit_string(value))
    return predicate


def _join_residual(
    lineitems: dbc.PlanNode, parts: dbc.PlanNode
) -> dbc.Expression:
    """Complete Q19's three classes with quantity after the build filter proves size/container."""
    return (
        (
            (parts.column("p_brand") == dbc.lit_string("Brand#12"))
            & (lineitems.column("l_quantity") >= dbc.lit_decimal64(100, 2))
            & (lineitems.column("l_quantity") <= dbc.lit_decimal64(1100, 2))
        )
        | (
            (parts.column("p_brand") == dbc.lit_string("Brand#23"))
            & (lineitems.column("l_quantity") >= dbc.lit_decimal64(1000, 2))
            & (lineitems.column("l_quantity") <= dbc.lit_decimal64(2000, 2))
        )
        | (
            (parts.column("p_brand") == dbc.lit_string("Brand#34"))
            & (lineitems.column("l_quantity") >= dbc.lit_decimal64(2000, 2))
            & (lineitems.column("l_quantity") <= dbc.lit_decimal64(3000, 2))
        )
    )


def build_query(builder: tpch.QueryBuilder) -> tpch.Query:
    """Broadcast qualifying parts, probe local lineitems, and gather revenue sums."""
    compressed = builder.compression == "compressed"
    lineitem_scan = builder.scan(
        "lineitem",
        [
            "l_partkey",
            "l_quantity",
            "l_shipmode",
            "l_shipinstruct",
            "l_extendedprice",
            "l_discount",
        ],
    )
    qualifying_lineitems = dbc.FilterNode(
        lineitem_scan,
        _equals_any(lineitem_scan.column("l_shipmode"), ("AIR", "AIR REG"))
        & (
            lineitem_scan.column("l_shipinstruct")
            == dbc.lit_string("DELIVER IN PERSON")
        )
        & (lineitem_scan.column("l_quantity") >= dbc.lit_decimal64(100, 2))
        & (lineitem_scan.column("l_quantity") <= dbc.lit_decimal64(3000, 2)),
        preload_columns=(
            ["l_shipmode", "l_shipinstruct", "l_quantity"] if compressed else ()
        ),
    )
    qualifying_lineitems = dbc.ProjectNode(
        qualifying_lineitems,
        ["l_partkey", "l_quantity", "l_extendedprice", "l_discount"],
    )

    part_scan = builder.scan(
        "part", ["p_partkey", "p_brand", "p_container", "p_size"]
    )
    small_containers = _equals_any(
        part_scan.column("p_container"),
        ("SM CASE", "SM BOX", "SM PACK", "SM PKG"),
    )
    medium_containers = _equals_any(
        part_scan.column("p_container"),
        ("MED BAG", "MED BOX", "MED PKG", "MED PACK"),
    )
    large_containers = _equals_any(
        part_scan.column("p_container"),
        ("LG CASE", "LG BOX", "LG PACK", "LG PKG"),
    )
    qualifying_parts = dbc.FilterNode(
        part_scan,
        (part_scan.column("p_size") >= 1)
        & (
            (
                (part_scan.column("p_size") <= 5)
                & (part_scan.column("p_brand") == dbc.lit_string("Brand#12"))
                & small_containers
            )
            | (
                (part_scan.column("p_size") <= 10)
                & (part_scan.column("p_brand") == dbc.lit_string("Brand#23"))
                & medium_containers
            )
            | (
                (part_scan.column("p_size") <= 15)
                & (part_scan.column("p_brand") == dbc.lit_string("Brand#34"))
                & large_containers
            )
        ),
        preload_columns=["p_size"] if compressed else (),
    )

    qualifying_parts = dbc.ProjectNode(qualifying_parts, ["p_partkey", "p_brand"])
    qualifying_parts = dbc.BroadcastNode(qualifying_parts)
    residual_predicate = _join_residual(qualifying_lineitems, qualifying_parts)
    joined = dbc.InnerJoinNode(
        left=qualifying_lineitems,
        right=qualifying_parts,
        left_keys=[qualifying_lineitems.column("l_partkey")],
        right_keys=[qualifying_parts.column("p_partkey")],
        residual_predicate=residual_predicate,
        strategy=dbc.InnerJoinStrategy.DISTINCT_RIGHT_KEYS,
    )
    revenue_rows = dbc.ProjectNode(joined, ["l_extendedprice", "l_discount"])

    one = dbc.lit_decimal64(100, 2)
    revenue = revenue_rows.column("l_extendedprice") * (
        one - revenue_rows.column("l_discount")
    )
    result = dbc.AggregationNode(
        input=revenue_rows,
        aggregates=[dbc.sum(revenue).alias("revenue")],
        aggregate_preload_columns=(
            ["l_extendedprice", "l_discount"] if compressed else ()
        ),
    )
    gathered = dbc.GatherNode(result)
    result = dbc.AggregationNode(
        input=gathered,
        aggregates=[dbc.sum(gathered.column("revenue")).alias("revenue")],
    )
    return builder.query(result)
