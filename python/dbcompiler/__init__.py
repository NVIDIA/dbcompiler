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

Build a plan from :class:`TableScanNode` and :class:`AggregationNode`, compile it once with
:meth:`Session.compile`, execute it any number of times, and convert the GPU-resident result to a
cudf DataFrame with :meth:`Table.to_cudf`. See ``docs/python_wrapper.md`` for the design.
"""

from dbcompiler._dbcompiler import (
    AggregateFunction,
    BinaryOperator,
    DataType,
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
    lit,
    lit_date,
    lit_decimal64,
    lit_int64,
)
from dbcompiler.plan import (
    Aggregate,
    AggregationNode,
    OutputColumn,
    PlanNode,
    TableScanNode,
    avg,
    count,
    max,
    min,
    sum,
)
from dbcompiler.session import CompiledQuery, Session, Table

__all__ = [
    "Aggregate",
    "AggregateFunction",
    "AggregationNode",
    "BinaryOperator",
    "CompiledQuery",
    "DataType",
    "Expression",
    "GroupbyStrategy",
    "OutputColumn",
    "PlanNode",
    "Session",
    "Table",
    "TableScanNode",
    "TypeId",
    "UnaryOperator",
    "avg",
    "bool_",
    "count",
    "date",
    "decimal64",
    "float32",
    "float64",
    "int32",
    "int64",
    "lit",
    "lit_date",
    "lit_decimal64",
    "lit_int64",
    "max",
    "min",
    "string",
    "sum",
]
