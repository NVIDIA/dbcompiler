# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

"""TPC-H Query 1 plan for the shared Python TPC-H runner."""

from __future__ import annotations

import datetime
from typing import TYPE_CHECKING

import dbcompiler as dbc

if TYPE_CHECKING:
    import tpch


def build_query(builder: tpch.QueryBuilder) -> tpch.Query:
    """Build Q1, including its output aliases and required result ordering."""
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
            dbc.avg(scan.column("l_quantity")).alias("avg_qty"),
            dbc.avg(scan.column("l_extendedprice")).alias("avg_price"),
            dbc.avg(scan.column("l_discount")).alias("avg_disc"),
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
    plan = dbc.SortNode(plan, ["l_returnflag", "l_linestatus"])
    return builder.query(plan)
