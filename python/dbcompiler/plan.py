# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

"""Plan-node wrappers, named output schemas, and aggregate helpers."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from dbcompiler import _dbcompiler as _core
from dbcompiler.expression import Expression, _validate_alias


@dataclass(frozen=True)
class OutputColumn:
    """One position in a plan node's ordered output schema."""

    name: str | None
    data_type: object


class PlanNode:
    """Base wrapper around a bound plan node and its Python-visible output schema."""

    __slots__ = ("_core", "_output_columns")

    def __init__(self, core, output_columns: Iterable[OutputColumn]):
        self._core = core
        self._output_columns = tuple(output_columns)

    @property
    def output_columns(self) -> tuple[OutputColumn, ...]:
        return self._output_columns

    @property
    def column_names(self) -> tuple[str | None, ...]:
        return tuple(column.name for column in self.output_columns)

    @property
    def result_column_names(self) -> tuple[str, ...]:
        """Return unique materialization names, filling unnamed or duplicate positions."""
        name_counts = Counter(
            column.name for column in self.output_columns if column.name is not None
        )
        reserved_names = {name for name, count in name_counts.items() if count == 1}
        result_names: list[str] = []
        used_names: set[str] = set()
        for column_idx, column in enumerate(self.output_columns):
            if column.name is not None and name_counts[column.name] == 1:
                result_name = column.name
            else:
                result_name = f"column{column_idx}"
                suffix = 1
                while result_name in reserved_names or result_name in used_names:
                    result_name = f"column{column_idx}_{suffix}"
                    suffix += 1
            result_names.append(result_name)
            used_names.add(result_name)
        return tuple(result_names)

    def column_index(self, identifier: str | int) -> int:
        """Resolve a name or zero-based position against this node's output schema."""
        if isinstance(identifier, bool):
            raise TypeError("column identifier must be a name or zero-based integer position")
        if isinstance(identifier, int):
            if identifier < 0 or identifier >= len(self.output_columns):
                raise IndexError(
                    f"column position {identifier} is outside the output schema with "
                    f"{len(self.output_columns)} columns"
                )
            return identifier
        if not isinstance(identifier, str):
            raise TypeError("column identifier must be a name or zero-based integer position")

        matching_indices = [
            column_idx
            for column_idx, column in enumerate(self.output_columns)
            if column.name == identifier
        ]
        if not matching_indices:
            raise KeyError(
                f"column {identifier!r} is not in this node's output schema: {self.column_names}"
            )
        if len(matching_indices) > 1:
            raise ValueError(
                f"column name {identifier!r} is ambiguous at positions {matching_indices}; "
                "refer to it by position or assign unique aliases"
            )
        return matching_indices[0]

    def column(self, identifier: str | int) -> Expression:
        """Return a typed positional reference owned by this plan node."""
        column_idx = self.column_index(identifier)
        output_column = self.output_columns[column_idx]
        return Expression(
            _core.column_ref(column_idx, output_column.data_type),
            name=output_column.name,
            source_nodes=frozenset({self}),
        )


class TableScanNode(PlanNode):
    """Scan of a catalog table with a typed, ordered column projection."""

    __slots__ = ("table_name",)

    def __init__(self, table_name: str, schema: Sequence[tuple[str, object]]):
        projected_schema = tuple(schema)
        column_names = [column_name for column_name, _data_type in projected_schema]
        self.table_name = table_name
        super().__init__(
            _core.table_scan_node(table_name, column_names),
            [
                OutputColumn(column_name, data_type)
                for column_name, data_type in projected_schema
            ],
        )


class Aggregate:
    """One aggregate descriptor with an optional output alias."""

    __slots__ = ("_core", "_data_type", "_expression", "_function", "_name", "_source_nodes")

    def __init__(
        self,
        function,
        expression: Expression | None = None,
        name: str | None = None,
    ):
        if name is not None:
            _validate_alias(name)
        self._function = function
        self._expression = expression
        self._name = name
        self._source_nodes = (
            expression._source_nodes if expression is not None else frozenset()
        )
        self._core = _core.Aggregate(
            expression._core if expression is not None else None, function
        )
        self._data_type = self._core.data_type

    @property
    def data_type(self):
        return self._data_type

    @property
    def name(self) -> str | None:
        return self._name

    def alias(self, name: str) -> Aggregate:
        """Return this aggregate with an output name."""
        return Aggregate(self._function, self._expression, name)


def sum(expression: Expression) -> Aggregate:  # noqa: A001 - mirrors SQL SUM
    return Aggregate(_core.AggregateFunction.SUM, expression)


def avg(expression: Expression) -> Aggregate:
    return Aggregate(_core.AggregateFunction.AVG, expression)


def min(expression: Expression) -> Aggregate:  # noqa: A001 - mirrors SQL MIN
    return Aggregate(_core.AggregateFunction.MIN, expression)


def max(expression: Expression) -> Aggregate:  # noqa: A001 - mirrors SQL MAX
    return Aggregate(_core.AggregateFunction.MAX, expression)


def count() -> Aggregate:
    """COUNT(*): counts rows in the group."""
    return Aggregate(_core.AggregateFunction.COUNT)


def _validate_immediate_input(
    source_nodes: frozenset[object],
    input_node: PlanNode,
    description: str,
) -> None:
    if any(source_node is not input_node for source_node in source_nodes):
        raise ValueError(
            f"{description} references a column that does not belong to the aggregation's "
            "immediate input"
        )


class AggregationNode(PlanNode):
    """Aggregation over an input plan node, with optional group-by keys and fused predicate.

    ``strategy`` and ``use_dict_preagg`` choose how a grouped aggregation is carried out. They
    affect only cost, never the result. A keyless aggregation lowers to a single reduce and
    ignores both.
    """

    __slots__ = ()

    def __init__(
        self,
        input: PlanNode,  # noqa: A002 - mirrors the C++ parameter name
        aggregates: Iterable[Aggregate],
        keys: Iterable[Expression] = (),
        predicate: Expression | None = None,
        strategy: _core.GroupbyStrategy = _core.GroupbyStrategy.LOCAL_PREAGG_THEN_GLOBAL,
        use_dict_preagg: bool = False,
    ):
        aggregate_list = list(aggregates)
        key_list = list(keys)
        if predicate is not None:
            _validate_immediate_input(predicate._source_nodes, input, "aggregation predicate")
        for key_idx, key in enumerate(key_list):
            _validate_immediate_input(
                key._source_nodes, input, f"aggregation key at position {key_idx}"
            )
        for aggregate_idx, aggregate in enumerate(aggregate_list):
            _validate_immediate_input(
                aggregate._source_nodes,
                input,
                f"aggregate at position {aggregate_idx}",
            )

        super().__init__(
            _core.aggregation_node(
                input._core,
                predicate._core if predicate is not None else None,
                [aggregate._core for aggregate in aggregate_list],
                [key._core for key in key_list],
                strategy,
                use_dict_preagg,
            ),
            [OutputColumn(key.name, key.data_type) for key in key_list]
            + [
                OutputColumn(aggregate.name, aggregate.data_type)
                for aggregate in aggregate_list
            ],
        )
