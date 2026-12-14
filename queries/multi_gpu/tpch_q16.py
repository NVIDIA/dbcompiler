# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""TPC-H Query 16 with distributed deduplication for distinct supplier counts."""

from __future__ import annotations

from typing import TYPE_CHECKING

import dbcompiler as dbc

if TYPE_CHECKING:
    import tpch


def build_query(builder: tpch.QueryBuilder) -> tpch.Query:
    """Count distinct qualifying suppliers per brand, type, and size."""
    compressed = builder.compression == "compressed"
    # Maintenance unifies IDs only inside one rank. Cluster grouping uses string values.
    supplier_scan = builder.scan("supplier", ["s_suppkey", "s_comment"])
    complaints = dbc.FilterNode(
        supplier_scan,
        supplier_scan.column("s_comment").string_match("Customer", "Complaints"),
    )
    complaints = dbc.ProjectNode(complaints, ["s_suppkey"])

    complaints = dbc.BroadcastNode(dbc.MaterializeNode(complaints, ["s_suppkey"]))
    complaints = dbc.MaterializeNode(complaints, relocate_columns=["s_suppkey"])

    part_scan = builder.scan("part", ["p_partkey", "p_brand", "p_type", "p_size"])
    size = part_scan.column("p_size")
    sizes = (
        (size == 49)
        | (size == 14)
        | (size == 23)
        | (size == 45)
        | (size == 19)
        | (size == 3)
        | (size == 36)
        | (size == 9)
    )
    qualifying_parts = dbc.FilterNode(
        part_scan,
        sizes
        & (part_scan.column("p_brand") != "Brand#45")
        & ~part_scan.column("p_type").starts_with("MEDIUM POLISHED"),
        preload_columns=["p_size"] if compressed else (),
    )
    if compressed and not builder.multi_node:
        qualifying_parts = dbc.StringToIdNode(
            qualifying_parts, "part", ["p_brand", "p_type"]
        )
        # The brand and type IDs are fixed-width, so they have no character bytes to compact.
        qualifying_parts = dbc.MaterializeNode(
            qualifying_parts, ["p_partkey", "p_brand", "p_type", "p_size"]
        )
    else:
        qualifying_parts = dbc.MaterializeNode(
            qualifying_parts,
            ["p_partkey", "p_size"],
            compact_columns=["p_brand", "p_type"],
        )

    qualifying_parts = dbc.BroadcastNode(qualifying_parts)

    partsupp = builder.scan("partsupp", ["ps_partkey", "ps_suppkey"])
    part_join = dbc.InnerJoinNode(
        left=partsupp,
        right=qualifying_parts,
        left_keys=[partsupp.column("ps_partkey")],
        right_keys=[qualifying_parts.column("p_partkey")],
        strategy=dbc.InnerJoinStrategy.DISTINCT_RIGHT_KEYS,
        left_preload_columns=["ps_partkey"] if compressed else (),
    )
    joined = dbc.ProjectNode(part_join, ["p_brand", "p_type", "p_size", "ps_suppkey"])
    joined = dbc.AntiJoinNode(
        left=joined,
        right=complaints,
        left_keys=[joined.column("ps_suppkey")],
        right_keys=[complaints.column("s_suppkey")],
        build_strategy=dbc.JoinBuildStrategy.BUILD_RIGHT,
    )

    # Grouping still requires an aggregate state. Its count is unused: the next group-by counts
    # the distinct (brand, type, size, supplier) rows, even when a supplier supplies several parts.
    group_names = ["p_brand", "p_type", "p_size"]
    distinct_suppliers = dbc.AggregationNode(
        input=joined,
        keys=[joined.column(name) for name in group_names + ["ps_suppkey"]],
        aggregates=[dbc.count().alias("unused_count")],
        strategy=dbc.GroupbyStrategy.GLOBAL_ONLY,
    )
    # A supplier can occur in several source partitions. Co-locate its locally distinct rows
    # before deduplicating again, so the final count never counts that supplier twice per group.
    distinct_suppliers = dbc.ProjectNode(
        distinct_suppliers, group_names + ["ps_suppkey"]
    )
    distinct_suppliers = dbc.ShuffleNode(
        distinct_suppliers, dbc.HashPartitioner([distinct_suppliers.column("ps_suppkey")])
    )
    # Deduplication and string extraction revisit the received keys.
    distinct_suppliers = dbc.MaterializeNode(
        distinct_suppliers, relocate_columns=[*group_names, "ps_suppkey"]
    )
    distinct_suppliers = dbc.AggregationNode(
        input=distinct_suppliers,
        keys=[distinct_suppliers.column(name) for name in group_names + ["ps_suppkey"]],
        aggregates=[dbc.count().alias("unused_count")],
        strategy=dbc.GroupbyStrategy.GLOBAL_ONLY,
    )
    supplier_counts = dbc.AggregationNode(
        input=distinct_suppliers,
        keys=[distinct_suppliers.column(name) for name in group_names],
        aggregates=[dbc.count().alias("supplier_cnt")],
        strategy=dbc.GroupbyStrategy.GLOBAL_ONLY,
    )
    gathered = dbc.GatherNode(supplier_counts)
    supplier_counts = dbc.AggregationNode(
        input=gathered,
        keys=[gathered.column(name) for name in group_names],
        aggregates=[dbc.sum(gathered.column("supplier_cnt")).alias("supplier_cnt")],
        strategy=dbc.GroupbyStrategy.GLOBAL_ONLY,
    )
    if compressed and not builder.multi_node:
        supplier_counts = dbc.IdToStringNode(
            supplier_counts, "part", ["p_brand", "p_type"]
        )
    result = dbc.SortNode(
        supplier_counts,
        [dbc.SortKey("supplier_cnt", ascending=False), *group_names],
    )
    return builder.query(result)
