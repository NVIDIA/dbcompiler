# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

"""TPC-H Query 6 with explicit multi-GPU exchanges."""

from __future__ import annotations

import datetime
from typing import TYPE_CHECKING

import dbcompiler as dbc

if TYPE_CHECKING:
    import tpch


def build_query(builder: tpch.QueryBuilder) -> tpch.Query:
    """Build Q6 with a local filtered sum and a gathered sum."""
    compressed = builder.compression == "compressed"
    scan = builder.scan(
        "lineitem",
        ["l_quantity", "l_extendedprice", "l_discount", "l_shipdate"],
    )

    # BETWEEN 0.06 - 0.01 AND 0.06 + 0.01 folded to the raw DECIMAL64(2) bounds, and
    # `l_quantity < 24` encoded as DECIMAL64(2) raw 2400 to match the column's strict scale.
    predicate = (
        (scan.column("l_shipdate") >= dbc.lit_date(datetime.date(1994, 1, 1)))
        & (scan.column("l_shipdate") < dbc.lit_date(datetime.date(1995, 1, 1)))
        & (scan.column("l_discount") >= dbc.lit_decimal64(5, 2))
        & (scan.column("l_discount") <= dbc.lit_decimal64(7, 2))
        & (scan.column("l_quantity") < dbc.lit_decimal64(2400, 2))
    )

    revenue = scan.column("l_extendedprice") * scan.column("l_discount")
    plan = dbc.AggregationNode(
        input=scan,
        predicate=predicate,
        aggregates=[dbc.sum(revenue).alias("revenue")],
        mapping_preload_columns=(
            ["l_discount", "l_shipdate"] if compressed else ["l_shipdate"]
        ),
        tile_rows=2048 if compressed else dbc.DEFAULT_PRELOAD_TILE_ROWS,
    )
    gathered = dbc.GatherNode(plan)
    result = dbc.AggregationNode(
        input=gathered,
        aggregates=[dbc.sum(gathered.column("revenue")).alias("revenue")],
    )
    return builder.query(result)
