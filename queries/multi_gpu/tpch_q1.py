# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

"""TPC-H Query 1 with local aggregation and a gathered merge."""

from __future__ import annotations

import datetime
from typing import TYPE_CHECKING

import dbcompiler as dbc

if TYPE_CHECKING:
    import tpch


def build_query(builder: tpch.QueryBuilder) -> tpch.Query:
    """Build Q1 for any number of parallel instances without shuffling raw rows."""
    compressed = builder.compression == "compressed"
    scan = builder.scan(
        "lineitem",
        [
            "l_returnflag",
            "l_linestatus",
            "l_quantity",
            "l_extendedprice",
            "l_discount",
            "l_tax",
            "l_shipdate",
        ],
    )

    # disc_price has scale 4. Multiplying it by (1 + tax) produces scale 6, and dividing by
    # DECIMAL64(2) truncates charge back to scale 4 to match the TPC-H reference result.
    one = dbc.lit_decimal64(100, 2)
    disc_price = scan.column("l_extendedprice") * (one - scan.column("l_discount"))
    charge = disc_price * (one + scan.column("l_tax")) / one

    plan = dbc.AggregationNode(
        input=scan,
        predicate=(
            scan.column("l_shipdate") <= dbc.lit_date(datetime.date(1998, 9, 2))
        ),
        keys=[scan.column("l_returnflag"), scan.column("l_linestatus")],
        aggregates=[
            dbc.sum(scan.column("l_quantity")).alias("sum_qty"),
            dbc.sum(scan.column("l_extendedprice")).alias("sum_base_price"),
            dbc.sum(disc_price).alias("sum_disc_price"),
            dbc.sum(charge).alias("sum_charge"),
            dbc.sum(scan.column("l_discount")).alias("sum_discount"),
            dbc.count().alias("count_order"),
        ],
        use_dict_preagg=compressed,
        mapping_preload_columns=(
            ["l_returnflag", "l_linestatus", "l_shipdate"] if compressed else None
        ),
        aggregate_preload_columns=(
            ["l_quantity", "l_extendedprice", "l_discount", "l_tax"]
            if compressed
            else None
        ),
    )
    gathered = dbc.GatherNode(plan)
    merged = dbc.AggregationNode(
        input=gathered,
        keys=[gathered.column("l_returnflag"), gathered.column("l_linestatus")],
        aggregates=[
            dbc.sum(gathered.column(name)).alias(name)
            for name in (
                "sum_qty", "sum_base_price", "sum_disc_price", "sum_charge",
                "sum_discount", "count_order",
            )
        ],
        strategy=dbc.GroupbyStrategy.GLOBAL_ONLY,
    )

    # The inputs are non-nullable. Dividing by a scale-zero count preserves AVG's scale and
    # truncation, without rescaling the large SF1k sums or averaging per-instance averages.
    count = dbc.cast_decimal64(merged.column("count_order"), 0)
    result = dbc.ProjectNode(
        merged,
        [
            "l_returnflag", "l_linestatus",
            "sum_qty", "sum_base_price", "sum_disc_price", "sum_charge",
            (merged.column("sum_qty") / count).alias("avg_qty"),
            (merged.column("sum_base_price") / count).alias("avg_price"),
            (merged.column("sum_discount") / count).alias("avg_disc"),
            "count_order",
        ],
    )
    result = dbc.SortNode(result, ["l_returnflag", "l_linestatus"])
    return builder.query(result)
