# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION is prohibited.

"""TPC-H Query 2 with explicit broadcast and gather exchanges."""

from __future__ import annotations

from typing import TYPE_CHECKING

import dbcompiler as dbc

if TYPE_CHECKING:
    import tpch


def build_query(builder: tpch.QueryBuilder) -> tpch.Query:
    """Broadcast dimensions and global minimum costs while preserving tied suppliers."""
    compressed = builder.compression == "compressed"
    part_scan = builder.scan(
        "part", ["p_partkey", "p_size", "p_type", "p_mfgr"]
    )
    brass_parts = dbc.FilterNode(
        part_scan,
        (part_scan.column("p_size") == 15)
        & part_scan.column("p_type").ends_with("BRASS"),
        preload_columns=["p_size"] if compressed else (),
    )
    brass_parts = dbc.ProjectNode(brass_parts, ["p_partkey", "p_mfgr"])

    # Compact selected part values and string bytes before broadcasting.
    brass_parts = dbc.ReusableMaterializeNode(brass_parts)
    brass_parts = dbc.BroadcastNode(brass_parts)

    region_scan = builder.scan("region", ["r_regionkey", "r_name"])
    europe = dbc.FilterNode(
        region_scan, region_scan.column("r_name") == dbc.lit_string("EUROPE")
    )
    europe = dbc.ProjectNode(europe, ["r_regionkey"])

    europe = dbc.BroadcastNode(europe)

    nation_scan = builder.scan(
        "nation", ["n_nationkey", "n_regionkey", "n_name"]
    )
    nation_region_join = dbc.InnerJoinNode(
        left=nation_scan,
        right=europe,
        left_keys=[nation_scan.column("n_regionkey")],
        right_keys=[europe.column("r_regionkey")],
        strategy=dbc.InnerJoinStrategy.DISTINCT_RIGHT_KEYS,
    )
    european_nations = dbc.ProjectNode(
        nation_region_join, ["n_nationkey", "n_name"]
    )

    european_nations = dbc.BroadcastNode(european_nations)

    supplier_scan = builder.scan(
        "supplier",
        [
            "s_suppkey",
            "s_nationkey",
            "s_acctbal",
            "s_name",
            "s_address",
            "s_phone",
            "s_comment",
        ],
    )
    supplier_nation_join = dbc.InnerJoinNode(
        left=supplier_scan,
        right=european_nations,
        left_keys=[supplier_scan.column("s_nationkey")],
        right_keys=[european_nations.column("n_nationkey")],
        strategy=dbc.InnerJoinStrategy.DISTINCT_RIGHT_KEYS,
    )
    european_suppliers = dbc.ProjectNode(
        supplier_nation_join,
        [
            "s_suppkey",
            "s_acctbal",
            "s_name",
            "s_address",
            "s_phone",
            "s_comment",
            "n_name",
        ],
    )

    # Materialize and compact supplier payload on its producer before other GPUs consume it.
    european_suppliers = dbc.ReusableMaterializeNode(european_suppliers)
    european_suppliers = dbc.BroadcastNode(european_suppliers)

    partsupp_scan = builder.scan(
        "partsupp", ["ps_partkey", "ps_suppkey", "ps_supplycost"]
    )
    partsupp_part_join = dbc.InnerJoinNode(
        left=partsupp_scan,
        right=brass_parts,
        left_keys=[partsupp_scan.column("ps_partkey")],
        right_keys=[brass_parts.column("p_partkey")],
        strategy=dbc.InnerJoinStrategy.DISTINCT_RIGHT_KEYS,
        left_preload_columns=["ps_partkey"] if compressed else (),
    )
    brass_partsupp = dbc.ProjectNode(
        partsupp_part_join,
        ["ps_partkey", "ps_suppkey", "ps_supplycost", "p_mfgr"],
    )

    partsupp_supplier_join = dbc.InnerJoinNode(
        left=brass_partsupp,
        right=european_suppliers,
        left_keys=[brass_partsupp.column("ps_suppkey")],
        right_keys=[european_suppliers.column("s_suppkey")],
        strategy=dbc.InnerJoinStrategy.DISTINCT_RIGHT_KEYS,
    )
    candidate_suppliers = dbc.ProjectNode(
        partsupp_supplier_join,
        [
            "ps_partkey",
            "ps_supplycost",
            "p_mfgr",
            "s_acctbal",
            "s_name",
            "s_address",
            "s_phone",
            "s_comment",
            "n_name",
        ],
    )
    candidate_suppliers = dbc.ReusableMaterializeNode(candidate_suppliers)

    minimum_cost_by_part = dbc.AggregationNode(
        input=candidate_suppliers,
        keys=[candidate_suppliers.column("ps_partkey").alias("p_partkey")],
        aggregates=[
            dbc.min(candidate_suppliers.column("ps_supplycost")).alias(
                "min_supplycost"
            )
        ],
        mapping_preload_columns=["ps_partkey"] if compressed else (),
        aggregate_preload_columns=["ps_supplycost"] if compressed else (),
    )

    gathered = dbc.GatherNode(minimum_cost_by_part)
    minimum_cost_by_part = dbc.AggregationNode(
        input=gathered,
        keys=[gathered.column("p_partkey")],
        aggregates=[
            dbc.min(gathered.column("min_supplycost")).alias("min_supplycost"),
        ],
        strategy=dbc.GroupbyStrategy.GLOBAL_ONLY,
    )
    minimum_cost_by_part = dbc.BroadcastNode(minimum_cost_by_part)

    minimum_cost_join = dbc.InnerJoinNode(
        left=candidate_suppliers,
        right=minimum_cost_by_part,
        left_keys=[
            candidate_suppliers.column("ps_partkey"),
            candidate_suppliers.column("ps_supplycost"),
        ],
        right_keys=[
            minimum_cost_by_part.column("p_partkey"),
            minimum_cost_by_part.column("min_supplycost"),
        ],
        strategy=dbc.InnerJoinStrategy.DISTINCT_RIGHT_KEYS,
    )
    result = dbc.ProjectNode(
        minimum_cost_join,
        [
            "s_acctbal",
            "s_name",
            "n_name",
            "p_partkey",
            "p_mfgr",
            "s_address",
            "s_phone",
            "s_comment",
        ],
    )
    result = dbc.GatherNode(result)
    result = dbc.SortNode(
        result,
        [
            dbc.SortKey("s_acctbal", ascending=False, nulls_first=True),
            dbc.SortKey("n_name", nulls_first=True),
            dbc.SortKey("s_name", nulls_first=True),
            dbc.SortKey("p_partkey", nulls_first=True),
        ],
    )
    return builder.query(result, limit=100)
