# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

"""Python bindings for the DBCompiler GPU query compiler.

Build a plan from nodes such as :class:`TableScanNode`, :class:`AggregationNode`, and
:class:`SortNode`, compile it once with :meth:`Session.compile`, execute it any number of times,
and convert the GPU-resident result to a cudf DataFrame with :meth:`Table.to_cudf`. See
``docs/python_wrapper.md`` for the design.
"""

from dbcompiler._native import (
    AggregateFunction,
    BinaryOperator,
    ColumnEncoding,
    DataType,
    GroupbyHashFunction,
    GroupbyStrategy,
    UnaryOperator,
)
from dbcompiler._types import (
    TypeId,
    bool_,
    date,
    decimal64,
    float32,
    float64,
    int32,
    int64,
    string,
)
from dbcompiler.expression import (
    Expression,
    cast_decimal64,
    if_then_else,
    lit,
    lit_date,
    lit_decimal64,
    lit_int64,
    lit_string,
    year,
)
from dbcompiler.plan import (
    DEFAULT_PRELOAD_TILE_ROWS,
    Aggregate,
    AggregationNode,
    AntiJoinNode,
    DistinctBuildKeyGroupJoinNode,
    FilterNode,
    GroupJoinStrategy,
    InnerJoinNode,
    InnerJoinStrategy,
    JoinBuildStrategy,
    MaterializeNode,
    OuterJoinNode,
    OuterJoinStrategy,
    OuterJoinType,
    OutputColumn,
    PlanNode,
    ProjectNode,
    ReusableMaterializeNode,
    SemiJoinNode,
    SingletonJoinNode,
    SortKey,
    SortNode,
    TableScanNode,
    avg,
    count,
    max,
    min,
    sum,
)
from dbcompiler.session import (
    ColumnStorageStats,
    CompiledQuery,
    SchemaEntry,
    Session,
    Table,
    TableStorageStats,
)

__all__ = [
    "Aggregate",
    "AggregateFunction",
    "AggregationNode",
    "AntiJoinNode",
    "BinaryOperator",
    "ColumnEncoding",
    "ColumnStorageStats",
    "DEFAULT_PRELOAD_TILE_ROWS",
    "CompiledQuery",
    "DataType",
    "DistinctBuildKeyGroupJoinNode",
    "Expression",
    "FilterNode",
    "GroupbyHashFunction",
    "GroupbyStrategy",
    "GroupJoinStrategy",
    "InnerJoinNode",
    "InnerJoinStrategy",
    "JoinBuildStrategy",
    "MaterializeNode",
    "OuterJoinNode",
    "OuterJoinStrategy",
    "OuterJoinType",
    "OutputColumn",
    "PlanNode",
    "ProjectNode",
    "ReusableMaterializeNode",
    "SchemaEntry",
    "SemiJoinNode",
    "Session",
    "SingletonJoinNode",
    "SortKey",
    "SortNode",
    "Table",
    "TableStorageStats",
    "TableScanNode",
    "TypeId",
    "UnaryOperator",
    "avg",
    "bool_",
    "cast_decimal64",
    "count",
    "date",
    "decimal64",
    "float32",
    "float64",
    "if_then_else",
    "int32",
    "int64",
    "lit",
    "lit_date",
    "lit_decimal64",
    "lit_int64",
    "lit_string",
    "max",
    "min",
    "string",
    "sum",
    "year",
]
