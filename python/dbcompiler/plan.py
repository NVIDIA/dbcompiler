# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Plan-node wrappers, named output schemas, and aggregate helpers."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import dbcompiler._native
from dbcompiler.expression import (
    Expression,
    _NativeExpressionBuilder,
    _column_ref,
    _validate_alias,
)

JoinBuildStrategy = dbcompiler._native.JoinBuildStrategy
InnerJoinStrategy = dbcompiler._native.InnerJoinStrategy
OuterJoinStrategy = dbcompiler._native.OuterJoinStrategy
GroupJoinStrategy = dbcompiler._native.GroupJoinStrategy
GroupbyHashFunction = dbcompiler._native.GroupbyHashFunction
AggregateAlgorithm = dbcompiler._native.AggregateAlgorithm

#: Rows a node stages per bulk copy when it does not ask for a different tile size.
DEFAULT_PRELOAD_TILE_ROWS = dbcompiler._native.default_preload_tile_rows


@dataclass(frozen=True)
class OutputColumn:
    """One position in a plan node's ordered output schema."""

    name: str | None
    data_type: object


class PlanNode:
    """Base wrapper around a native plan node and its Python-visible output schema."""

    __slots__ = ("_native", "_output_columns")

    def __init__(self, native, output_columns: Iterable[OutputColumn]):
        self._native = native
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
        return _column_ref(
            self,
            column_idx,
            output_column.data_type,
            name=output_column.name,
        )


class TableScanNode(PlanNode):
    """Scan of a catalog table with a typed, ordered column projection."""

    __slots__ = ("table_name", "cached_columns")

    def __init__(
        self,
        table_name: str,
        schema: Sequence[tuple[str, object]],
        cached_columns: Sequence[str] = (),
    ):
        """Construct a scan of selected columns from a catalog table.

        Caching is a performance hint. If no device cache is configured or a buffer cannot be
        admitted, the scan reads that buffer from its existing storage.

        Args:
            table_name: Name of the catalog table to scan.
            schema: Ordered ``(name, data_type)`` pairs for the columns to project.
            cached_columns: Duplicate-free subset of projected column names to prefer in the device
                cache.

        Raises:
            RuntimeError: If ``table_name`` or ``schema`` is empty, projected names are not unique,
                or ``cached_columns`` is not a duplicate-free subset of projected names.
        """
        projected_schema = tuple(schema)
        column_names = [column_name for column_name, _data_type in projected_schema]
        self.table_name = table_name
        self.cached_columns = tuple(cached_columns)
        super().__init__(
            dbcompiler._native.table_scan_node(
                table_name, column_names, list(self.cached_columns)
            ),
            [
                OutputColumn(column_name, data_type)
                for column_name, data_type in projected_schema
            ],
        )


class StringToIdNode(PlanNode):
    """Expose global dictionary codes as INT32 after a scan/filter/index projection.

    Each selected output keeps its name. ``table_name`` and those names must identify its
    source dictionary in the catalog. Maintenance must finish before compilation. A session that
    joined a cluster rejects this node, because each rank maintains its own dictionaries.
    """

    def __init__(self, input: PlanNode, table_name: str, columns: Sequence[str]):
        from dbcompiler._types import int32
        indices = [input.column_index(name) for name in columns]
        super().__init__(
            dbcompiler._native.string_to_id_node(input._native, indices, table_name, list(columns)),
            [OutputColumn(column.name, int32() if column_idx in indices else column.data_type)
             for column_idx, column in enumerate(input.output_columns)],
        )


class IdToStringNode(PlanNode):
    """Restore a dictionary string column from INT32 IDs using the named global dictionary.

    Codes must belong to this dictionary. Out-of-range indices are rejected at execution. A session
    that joined a cluster rejects this node, because each rank maintains its own dictionaries.
    """

    def __init__(self, input: PlanNode, table_name: str, columns: Sequence[str]):
        from dbcompiler._types import string
        indices = [input.column_index(name) for name in columns]
        super().__init__(
            dbcompiler._native.id_to_string_node(input._native, indices, table_name, list(columns)),
            [OutputColumn(column.name, string() if column_idx in indices else column.data_type)
             for column_idx, column in enumerate(input.output_columns)],
        )


class Aggregate:
    """One aggregate descriptor with an optional output alias."""

    __slots__ = ("_data_type", "_expression", "_function", "_name")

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
        self._data_type = dbcompiler._native.aggregate_output_type(
            function, expression.data_type if expression is not None else None
        )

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
    return Aggregate(dbcompiler._native.AggregateFunction.SUM, expression)


def avg(expression: Expression) -> Aggregate:
    return Aggregate(dbcompiler._native.AggregateFunction.AVG, expression)


def min(expression: Expression) -> Aggregate:  # noqa: A001 - mirrors SQL MIN
    return Aggregate(dbcompiler._native.AggregateFunction.MIN, expression)


def max(expression: Expression) -> Aggregate:  # noqa: A001 - mirrors SQL MAX
    return Aggregate(dbcompiler._native.AggregateFunction.MAX, expression)


def count(expression: Expression | None = None) -> Aggregate:
    """Count rows for ``COUNT(*)`` or non-NULL values for ``COUNT(column)``."""
    return Aggregate(dbcompiler._native.AggregateFunction.COUNT, expression)


def _resolve_preload_columns(
    node: PlanNode,
    columns: Iterable[str | int] | None,
    argument_name: str,
) -> list[int]:
    if columns is None:
        return []
    column_indices = [node.column_index(column) for column in columns]
    repeated = sorted(
        column_idx for column_idx, count in Counter(column_indices).items() if count > 1
    )
    if repeated:
        raise ValueError(
            f"{argument_name} names input column positions {repeated} more than once"
        )
    return column_indices


def _validate_tile_rows(tile_rows: int) -> int:
    if isinstance(tile_rows, bool) or not isinstance(tile_rows, int):
        raise TypeError("tile_rows must be an integer")
    alignment = dbcompiler._native.preload_tile_row_alignment
    if tile_rows <= 0 or tile_rows % alignment != 0:
        raise ValueError(
            f"tile_rows must be a positive multiple of {alignment}, got {tile_rows}"
        )
    return tile_rows


class FilterNode(PlanNode):
    """Row filter that preserves its input schema and order.

    ``preload_columns`` names input columns the predicate should read from a shared-memory tile
    instead of from global memory, and ``tile_rows`` sets how many rows one such tile holds. Both
    are performance tuning only and never change which rows survive the filter.
    """

    __slots__ = ()

    def __init__(
        self,
        input: PlanNode,  # noqa: A002 - mirrors the C++ parameter name
        predicate: Expression,
        preload_columns: Iterable[str | int] | None = None,
        tile_rows: int = DEFAULT_PRELOAD_TILE_ROWS,
    ):
        expression_builder = _NativeExpressionBuilder(
            {input: dbcompiler._native.ExpressionInputSide.UNSCOPED}
        )
        native_predicate = expression_builder.build(predicate, "filter predicate")
        super().__init__(
            dbcompiler._native.filter_node(
                input._native,
                native_predicate,
                _resolve_preload_columns(input, preload_columns, "preload_columns"),
                _validate_tile_rows(tile_rows),
            ),
            input.output_columns,
        )


class MaterializeNode(PlanNode):
    """Relocate and materialize columns while preserving rows, order, values, and schema.

    ``relocate_columns`` first fetches all buffers of its selected columns, including string
    character storage, into device memory. It preserves their encodings and position lists and
    reuses buffers already in the execution memory resource.

    ``columns`` then selects columns to make dense and plain by resolving position lists and
    decoding values. For STRING columns, ``compact_columns`` copies into new storage only the
    characters their rows reference. A compacted column need not also appear in ``columns``. Any
    selection can be empty, and the selections may overlap. Every argument accepts column names or
    zero-based input positions.
    """

    __slots__ = ()

    def __init__(
        self,
        input: PlanNode,  # noqa: A002 - mirrors the C++ parameter name
        columns: Iterable[str | int] = (),
        *,
        relocate_columns: Iterable[str | int] = (),
        compact_columns: Iterable[str | int] = (),
    ):
        column_indices = [input.column_index(column) for column in columns]
        relocate_column_indices = [input.column_index(column) for column in relocate_columns]
        compact_column_indices = [input.column_index(column) for column in compact_columns]
        if not column_indices and not relocate_column_indices and not compact_column_indices:
            raise ValueError("MaterializeNode must select at least one column")
        for argument_name, indices in (
            ("columns", column_indices),
            ("relocate_columns", relocate_column_indices),
            ("compact_columns", compact_column_indices),
        ):
            if len(set(indices)) != len(indices):
                raise ValueError(f"MaterializeNode {argument_name} must be unique")
        for column_idx in compact_column_indices:
            column = input.output_columns[column_idx]
            if column.data_type.type_id != dbcompiler._native.DataType.TypeId.STRING:
                raise TypeError(
                    "MaterializeNode compact_columns must name STRING columns, but column "
                    f"{column_idx} ({column.name!r}) is {column.data_type.type_id.name}"
                )
        super().__init__(
            dbcompiler._native.materialize_node(
                input._native,
                column_indices,
                relocate_column_indices,
                compact_column_indices,
            ),
            input.output_columns,
        )


class BroadcastNode(PlanNode):
    """Send every input chunk to every parallel instance.

    The run configuration chooses the instance count and GPUs. Each receiver sees all producer
    chunks once. This node preserves the input schema and does not concatenate chunks.
    """

    __slots__ = ()

    def __init__(self, input: PlanNode):  # noqa: A002
        super().__init__(
            dbcompiler._native.broadcast_node(input._native), input.output_columns
        )


class HashPartitioner:
    """Partition rows by one or more non-NULL key expressions.

    ``num_hash_partitions`` comes from the execution options. Logical partition ``p`` is delivered
    to instance ``p % num_instances``. Preloading is a performance tuning choice only.
    """

    __slots__ = ("keys", "preload_columns", "tile_rows")

    def __init__(
        self,
        keys: Iterable[Expression],
        preload_columns: Iterable[str | int] | None = None,
        tile_rows: int = DEFAULT_PRELOAD_TILE_ROWS,
    ):
        key_list = tuple(keys)
        if not key_list:
            raise ValueError("HashPartitioner requires at least one key")
        if any(not isinstance(key, Expression) for key in key_list):
            raise TypeError("HashPartitioner keys must be expressions")
        self.keys = key_list
        self.preload_columns = (
            None if preload_columns is None else tuple(preload_columns)
        )
        self.tile_rows = _validate_tile_rows(tile_rows)


class SplitPartitioner:
    """Split every producer's input into approximately equal contiguous pieces.

    Cuts within an input chunk round up to multiples of 16 rows to preserve alignment
    for borrowed dense buffers. Chunk tails remain intact; small inputs may leave receivers empty.
    """

    __slots__ = ()


class ShuffleNode(PlanNode):
    """Redistribute rows many-to-many, delivering each row to exactly one instance.

    Hash partitioning uses key values and the run-time hash partition count. Split partitioning
    ignores values and divides each producer's rows into contiguous, near-equal pieces. Output
    chunks are dense and self-contained. Order across producers and chunks is unspecified.
    """

    __slots__ = ()

    def __init__(
        self,
        input: PlanNode,  # noqa: A002
        partitioner: HashPartitioner | SplitPartitioner,
    ):
        if isinstance(partitioner, HashPartitioner):
            expression_builder = _NativeExpressionBuilder(
                {input: dbcompiler._native.ExpressionInputSide.UNSCOPED}
            )
            native_keys = [
                expression_builder.build(
                    key, f"shuffle hash key at position {key_idx}"
                )
                for key_idx, key in enumerate(partitioner.keys)
            ]
            native = dbcompiler._native.hash_shuffle_node(
                input._native,
                native_keys,
                _resolve_preload_columns(
                    input, partitioner.preload_columns, "preload_columns"
                ),
                partitioner.tile_rows,
            )
        elif isinstance(partitioner, SplitPartitioner):
            native = dbcompiler._native.split_shuffle_node(input._native)
        else:
            raise TypeError(
                "ShuffleNode partitioner must be HashPartitioner or SplitPartitioner"
            )
        super().__init__(native, input.output_columns)


class GatherNode(PlanNode):
    """Send every input chunk to instance 0, on the first selected GPU.

    Row order across producers is unspecified. A gather preserves the input schema and streams the
    chunks it receives without sorting, deduplicating, aggregating, or combining them.
    """

    __slots__ = ()

    def __init__(self, input: PlanNode):  # noqa: A002
        super().__init__(dbcompiler._native.gather_node(input._native), input.output_columns)


class ConcatenateNode(PlanNode):
    """Combine all chunks from an input plan into one owning table on each execution instance.

    Placing this node at the root turns a streaming plan, such as a scan, filter, or projection,
    into a valid query result. Placing it inside a plan consolidates each instance's chunks into
    one self-contained table before downstream operators read it.

    The output preserves the input's schema and rows, with every column contiguous, uncompressed,
    and owning its storage. Row order is preserved within each input chunk. Across chunks, rows are
    appended in arrival order, which is unspecified when multiple workers produce them concurrently.

    This node runs with as many execution instances as its input and moves no rows between them, so
    each instance builds a table from its own chunks only. In contrast, :class:`GatherNode` sends
    every instance's chunks to instance 0 and narrows downstream execution to that single instance.
    """

    __slots__ = ()

    def __init__(self, input: PlanNode):  # noqa: A002
        super().__init__(
            dbcompiler._native.concatenate_node(input._native), input.output_columns
        )


class ReusableMaterializeNode(PlanNode):
    """Evaluate and materialize one input once for reuse by multiple consumers.

    Reusing this exact node object in a plan creates independent borrowing pipelines over one
    per-execution result. It preserves the input's chunks, rows, order, values, and schema; it is
    not a cache across executions.
    """

    __slots__ = ()

    def __init__(self, input: PlanNode):  # noqa: A002 - mirrors the C++ parameter name
        super().__init__(
            dbcompiler._native.reusable_materialize_node(input._native),
            input.output_columns,
        )


class ProjectNode(PlanNode):
    """Select, reorder, and compute columns.

    Names and integer positions move existing input columns without copying them. Expressions are
    evaluated into new dense columns and use their alias, if any, as the output name. The two forms
    may be freely interleaved. Lowering may push an index-only project into a join so unused build
    outputs are never produced.

    ``preload_columns`` names input columns the output expressions should read from a shared-memory
    tile of ``tile_rows`` rows. Only a project that computes something runs a per-row kernel, so a
    project that merely selects columns rejects a non-empty set.
    """

    __slots__ = ()

    def __init__(
        self,
        input: PlanNode,  # noqa: A002 - mirrors the C++ parameter name
        columns: Iterable[str | int | Expression],
        preload_columns: Iterable[str | int] | None = None,
        tile_rows: int = DEFAULT_PRELOAD_TILE_ROWS,
    ):
        requested_columns = list(columns)
        if not requested_columns:
            raise ValueError("ProjectNode must produce at least one column")

        expression_builder = _NativeExpressionBuilder(
            {input: dbcompiler._native.ExpressionInputSide.UNSCOPED}
        )
        native_projections: list[object] = []
        output_columns: list[OutputColumn] = []
        selected_indices: set[int] = set()
        for output_idx, column in enumerate(requested_columns):
            if isinstance(column, Expression):
                native_projections.append(
                    expression_builder.build(
                        column, f"project expression at output position {output_idx}"
                    )
                )
                output_columns.append(OutputColumn(column.name, column.data_type))
                continue

            column_idx = input.column_index(column)
            if column_idx in selected_indices:
                raise ValueError("ProjectNode input columns must be unique")
            selected_indices.add(column_idx)
            native_projections.append(column_idx)
            output_columns.append(input.output_columns[column_idx])

        super().__init__(
            dbcompiler._native.project_node(
                input._native,
                native_projections,
                _resolve_preload_columns(input, preload_columns, "preload_columns"),
                _validate_tile_rows(tile_rows),
            ),
            output_columns,
        )


def _build_join_expressions(
    node_name: str,
    left: PlanNode,
    right: PlanNode,
    left_keys: Iterable[Expression],
    right_keys: Iterable[Expression],
    residual_predicate: Expression | None,
) -> tuple[list[object], list[object], object | None]:
    description = node_name.removesuffix("Node").replace("Join", "-join").lower()
    if left is right:
        raise ValueError(
            f"{description} left and right inputs must be different PlanNode objects; "
            "create separate input nodes for a self-join"
        )
    left_key_list = list(left_keys)
    right_key_list = list(right_keys)
    if not left_key_list:
        raise ValueError(f"{node_name} must have at least one key")
    if len(left_key_list) != len(right_key_list):
        raise ValueError(f"{node_name} left and right key counts must match")

    left_builder = _NativeExpressionBuilder(
        {left: dbcompiler._native.ExpressionInputSide.UNSCOPED}
    )
    right_builder = _NativeExpressionBuilder(
        {right: dbcompiler._native.ExpressionInputSide.UNSCOPED}
    )
    native_left_keys = [
        left_builder.build(key, f"{description} left key at position {key_idx}")
        for key_idx, key in enumerate(left_key_list)
    ]
    native_right_keys = [
        right_builder.build(key, f"{description} right key at position {key_idx}")
        for key_idx, key in enumerate(right_key_list)
    ]

    native_predicate = None
    if residual_predicate is not None:
        residual_builder = _NativeExpressionBuilder(
            {
                left: dbcompiler._native.ExpressionInputSide.LEFT,
                right: dbcompiler._native.ExpressionInputSide.RIGHT,
            }
        )
        native_predicate = residual_builder.build(
            residual_predicate, f"{description} residual predicate"
        )
    return native_left_keys, native_right_keys, native_predicate


class SemiJoinNode(PlanNode):
    """Keep left rows with an equality-key match on the right.

    The output schema is the left schema. ``residual_predicate`` may reference columns from both
    immediate inputs. The current physical implementation supports either build side.
    ``build_strategy`` is a physical tuning choice and does not change the result.

    ``BUILD_RIGHT`` may stage ``left_preload_columns``; ``BUILD_LEFT`` may stage
    ``right_preload_columns``. Columns from the build side are rejected.

    ``replicated_build`` requires a broadcast left input and ``BUILD_LEFT``. When enabled,
    it combines per-row match masks across instances and emits each matched left row once.
    """

    __slots__ = ()

    def __init__(
        self,
        left: PlanNode,
        right: PlanNode,
        left_keys: Iterable[Expression],
        right_keys: Iterable[Expression],
        residual_predicate: Expression | None = None,
        build_strategy: JoinBuildStrategy = JoinBuildStrategy.BUILD_LEFT,
        left_preload_columns: Iterable[str | int] | None = None,
        right_preload_columns: Iterable[str | int] | None = None,
        tile_rows: int = DEFAULT_PRELOAD_TILE_ROWS,
        replicated_build: bool = False,
    ):
        native_left_keys, native_right_keys, native_predicate = _build_join_expressions(
            "SemiJoinNode",
            left,
            right,
            left_keys,
            right_keys,
            residual_predicate,
        )

        super().__init__(
            dbcompiler._native.semi_join_node(
                left._native,
                right._native,
                native_left_keys,
                native_right_keys,
                native_predicate,
                build_strategy,
                _resolve_preload_columns(left, left_preload_columns, "left_preload_columns"),
                _resolve_preload_columns(right, right_preload_columns, "right_preload_columns"),
                _validate_tile_rows(tile_rows),
                replicated_build,
            ),
            left.output_columns,
        )


class AntiJoinNode(PlanNode):
    """Keep left rows with no equality-key match on the right.

    The output schema is the left schema. ``residual_predicate`` may compare both immediate inputs.
    ``build_strategy`` selects between direct build-right probing and build-left match marking
    followed by unmatched-row emission.

    ``replicated_build`` combines match masks across instances and emits each globally
    unmatched left row once. The left input must be an immediate ``BroadcastNode``, and
    ``build_strategy`` must be ``BUILD_LEFT``.

    ``BUILD_RIGHT`` may stage ``left_preload_columns``; ``BUILD_LEFT`` may stage
    ``right_preload_columns``. Columns from the build side are rejected.
    """

    __slots__ = ()

    def __init__(
        self,
        left: PlanNode,
        right: PlanNode,
        left_keys: Iterable[Expression],
        right_keys: Iterable[Expression],
        residual_predicate: Expression | None = None,
        build_strategy: JoinBuildStrategy = JoinBuildStrategy.BUILD_RIGHT,
        left_preload_columns: Iterable[str | int] | None = None,
        right_preload_columns: Iterable[str | int] | None = None,
        tile_rows: int = DEFAULT_PRELOAD_TILE_ROWS,
        replicated_build: bool = False,
    ):
        native_left_keys, native_right_keys, native_predicate = _build_join_expressions(
            "AntiJoinNode",
            left,
            right,
            left_keys,
            right_keys,
            residual_predicate,
        )
        super().__init__(
            dbcompiler._native.anti_join_node(
                left._native,
                right._native,
                native_left_keys,
                native_right_keys,
                native_predicate,
                build_strategy,
                _resolve_preload_columns(left, left_preload_columns, "left_preload_columns"),
                _resolve_preload_columns(right, right_preload_columns, "right_preload_columns"),
                _validate_tile_rows(tile_rows),
                replicated_build,
            ),
            left.output_columns,
        )


class InnerJoinNode(PlanNode):
    """Emit matching row pairs with left columns followed by right columns.

    ``GENERIC`` preserves every duplicate match. ``DISTINCT_RIGHT_KEYS`` is an optimization that
    the caller may select only when the right equality keys are unique. ``residual_predicate`` may
    compare both immediate inputs.

    ``left_preload_columns`` names left-input columns to stage in the probe kernel.
    """

    __slots__ = ()

    def __init__(
        self,
        left: PlanNode,
        right: PlanNode,
        left_keys: Iterable[Expression],
        right_keys: Iterable[Expression],
        residual_predicate: Expression | None = None,
        strategy: InnerJoinStrategy = InnerJoinStrategy.GENERIC,
        left_preload_columns: Iterable[str | int] | None = None,
        tile_rows: int = DEFAULT_PRELOAD_TILE_ROWS,
    ):
        native_left_keys, native_right_keys, native_predicate = _build_join_expressions(
            "InnerJoinNode",
            left,
            right,
            left_keys,
            right_keys,
            residual_predicate,
        )
        super().__init__(
            dbcompiler._native.inner_join_node(
                left._native,
                right._native,
                native_left_keys,
                native_right_keys,
                native_predicate,
                strategy,
                _resolve_preload_columns(left, left_preload_columns, "left_preload_columns"),
                _validate_tile_rows(tile_rows),
            ),
            left.output_columns + right.output_columns,
        )


class LeftOuterJoinNode(PlanNode):
    """Emit matches plus NULL-extended rows for every unmatched left row.

    ``build_strategy`` is an optional physical override; ``None`` builds the non-preserved right
    side. ``DISTINCT_BUILD_KEYS`` is a faster strategy that requires unique equality keys on the
    resolved build side. Both build strategies preserve the same output schema and row set.
    """

    __slots__ = ()

    def __init__(
        self,
        left: PlanNode,
        right: PlanNode,
        left_keys: Iterable[Expression],
        right_keys: Iterable[Expression],
        residual_predicate: Expression | None = None,
        build_strategy: JoinBuildStrategy | None = None,
        strategy: OuterJoinStrategy = OuterJoinStrategy.GENERIC,
        left_preload_columns: Iterable[str | int] | None = None,
        right_preload_columns: Iterable[str | int] | None = None,
        tile_rows: int = DEFAULT_PRELOAD_TILE_ROWS,
    ):
        native_left_keys, native_right_keys, native_predicate = _build_join_expressions(
            "LeftOuterJoinNode",
            left,
            right,
            left_keys,
            right_keys,
            residual_predicate,
        )
        super().__init__(
            dbcompiler._native.left_outer_join_node(
                left._native,
                right._native,
                native_left_keys,
                native_right_keys,
                native_predicate,
                build_strategy,
                strategy,
                _resolve_preload_columns(left, left_preload_columns, "left_preload_columns"),
                _resolve_preload_columns(right, right_preload_columns, "right_preload_columns"),
                _validate_tile_rows(tile_rows),
            ),
            left.output_columns
            + tuple(
                OutputColumn(
                    column.name,
                    dbcompiler._native.make_data_type(
                        column.data_type.type_id,
                        scale=column.data_type.scale,
                        nullable=True,
                    ),
                )
                for column in right.output_columns
            ),
        )


class DistinctBuildKeyGroupJoinNode(PlanNode):
    """Group matching right rows directly by unique keys on the left side.

    This physical node combines a left outer join with grouped COUNT aggregates. The left equality
    keys must be unique, and ``group_keys`` must name those same columns in the same order.
    Aggregates may be ``COUNT(*)`` or reference bare columns from the right side. ``COUNT(*)``
    counts actual matching rows and produces zero for an unmatched left row. Value aggregates are
    not supported.

    ``PREAGGREGATE`` first aggregates the right input into a packed hash table and probes that table
    directly with unique left keys. Its hash function and optional cardinality upper bound
    configure only that strategy.
    """

    __slots__ = ()

    def __init__(
        self,
        left: PlanNode,
        right: PlanNode,
        left_keys: Iterable[Expression],
        right_keys: Iterable[Expression],
        group_keys: Iterable[Expression],
        aggregates: Iterable[Aggregate],
        residual_predicate: Expression | None = None,
        left_preload_columns: Iterable[str | int] | None = None,
        right_preload_columns: Iterable[str | int] | None = None,
        tile_rows: int = DEFAULT_PRELOAD_TILE_ROWS,
        strategy: GroupJoinStrategy = GroupJoinStrategy.GENERIC,
        preaggregate_hash_function: GroupbyHashFunction = (
            GroupbyHashFunction.XXHASH32
        ),
        preaggregate_cardinality_upper_bound: TableScanNode | None = None,
    ):
        if preaggregate_cardinality_upper_bound is not None and not isinstance(
            preaggregate_cardinality_upper_bound, TableScanNode
        ):
            raise TypeError(
                "preaggregate_cardinality_upper_bound must be a TableScanNode or None"
            )
        native_left_keys, native_right_keys, native_predicate = _build_join_expressions(
            "DistinctBuildKeyGroupJoinNode",
            left,
            right,
            left_keys,
            right_keys,
            residual_predicate,
        )
        group_key_list = list(group_keys)
        aggregate_list = list(aggregates)
        group_builder = _NativeExpressionBuilder(
            {left: dbcompiler._native.ExpressionInputSide.UNSCOPED}
        )
        probe_builder = _NativeExpressionBuilder(
            {right: dbcompiler._native.ExpressionInputSide.UNSCOPED}
        )
        native_group_keys = [
            group_builder.build(key, f"group-join key at position {key_idx}")
            for key_idx, key in enumerate(group_key_list)
        ]
        native_aggregates = []
        for aggregate_idx, aggregate in enumerate(aggregate_list):
            native_expression = None
            if aggregate._expression is not None:
                native_expression = probe_builder.build(
                    aggregate._expression,
                    f"group-join aggregate at position {aggregate_idx}",
                )
            native_aggregates.append(
                dbcompiler._native.Aggregate(native_expression, aggregate._function)
            )

        super().__init__(
            dbcompiler._native.distinct_build_key_group_join_node(
                left._native,
                right._native,
                native_left_keys,
                native_right_keys,
                native_group_keys,
                native_aggregates,
                native_predicate,
                _resolve_preload_columns(left, left_preload_columns, "left_preload_columns"),
                _resolve_preload_columns(right, right_preload_columns, "right_preload_columns"),
                _validate_tile_rows(tile_rows),
                strategy,
                preaggregate_hash_function,
                (
                    preaggregate_cardinality_upper_bound.table_name
                    if preaggregate_cardinality_upper_bound is not None
                    else None
                ),
            ),
            [OutputColumn(key.name, key.data_type) for key in group_key_list]
            + [
                OutputColumn(aggregate.name, aggregate.data_type)
                for aggregate in aggregate_list
            ],
        )


class SingletonJoinNode(PlanNode):
    """Keep left rows whose predicate holds against the single right row.

    The right input supplies the scalar and must produce exactly one row, which the plan must
    guarantee. ``predicate`` may reference columns from both inputs; every right-side reference
    reads the one right row. The output schema is the left schema. Execution fails if the right
    input produces any other number of rows.

    ``left_preload_columns`` names left-input columns to stage in the probe kernel.
    """

    __slots__ = ()

    def __init__(
        self,
        left: PlanNode,
        right: PlanNode,
        predicate: Expression,
        left_preload_columns: Iterable[str | int] | None = None,
        tile_rows: int = DEFAULT_PRELOAD_TILE_ROWS,
    ):
        if left is right:
            raise ValueError(
                "singleton-join left and right inputs must be different PlanNode objects"
            )
        predicate_builder = _NativeExpressionBuilder(
            {
                left: dbcompiler._native.ExpressionInputSide.LEFT,
                right: dbcompiler._native.ExpressionInputSide.RIGHT,
            }
        )
        native_predicate = predicate_builder.build(predicate, "singleton-join predicate")
        super().__init__(
            dbcompiler._native.singleton_join_node(
                left._native,
                right._native,
                native_predicate,
                _resolve_preload_columns(left, left_preload_columns, "left_preload_columns"),
                _validate_tile_rows(tile_rows),
            ),
            left.output_columns,
        )


class AggregationNode(PlanNode):
    """Aggregation over an input plan node, with optional group-by keys and fused predicate.

    ``HASH`` is the default and performs complete aggregation within an instance.
    With ``HASH``, pass ``aggregates=[]`` to return only distinct key tuples.
    Each input column can appear only once as a direct key. Derived key expressions
    may read the same input column.
    ``RLE_RUN`` emits one SUM/COUNT/MIN/MAX value per run and may repeat keys.
    A consumer must merge partial values before treating them as complete groups.
    RLE run AVG is not implemented.

    ``strategy``, ``use_dict_preagg``, and ``hash_function`` choose how a grouped aggregation is
    carried out when ``algorithm=HASH``. ``cardinality_upper_bound`` may name a table scan whose catalog row count bounds
    the number of final groups. These settings affect only cost, never the result. A keyless
    aggregation lowers to a single reduce and ignores all of them. ``strategy`` is ignored
    for ``RLE_RUN``. In a session that spans several nodes, each rank takes the row count from its
    own catalog: all of a file table's rows, or only the rank's own rows of an in-memory table,
    which must then bound the groups its instances see.

    ``mapping_preload_columns`` stages keys and predicate inputs;
    ``aggregate_preload_columns`` stages aggregate inputs.
    """

    __slots__ = ("_algorithm",)

    @property
    def algorithm(self) -> AggregateAlgorithm:
        return self._algorithm

    def __init__(
        self,
        input: PlanNode,  # noqa: A002 - mirrors the C++ parameter name
        aggregates: Iterable[Aggregate],
        keys: Iterable[Expression] = (),
        predicate: Expression | None = None,
        strategy: dbcompiler._native.GroupbyStrategy = (
            dbcompiler._native.GroupbyStrategy.LOCAL_PREAGG_THEN_GLOBAL
        ),
        use_dict_preagg: bool = False,
        hash_function: GroupbyHashFunction = GroupbyHashFunction.XXHASH32,
        cardinality_upper_bound: TableScanNode | None = None,
        mapping_preload_columns: Iterable[str | int] | None = None,
        aggregate_preload_columns: Iterable[str | int] | None = None,
        tile_rows: int = DEFAULT_PRELOAD_TILE_ROWS,
        algorithm: AggregateAlgorithm = AggregateAlgorithm.HASH,
    ):
        self._algorithm = algorithm
        aggregate_list = list(aggregates)
        key_list = list(keys)
        if cardinality_upper_bound is not None and not isinstance(
            cardinality_upper_bound, TableScanNode
        ):
            raise TypeError(
                "aggregation cardinality_upper_bound must be a TableScanNode or None"
            )
        expression_builder = _NativeExpressionBuilder(
            {input: dbcompiler._native.ExpressionInputSide.UNSCOPED}
        )

        native_predicate = None
        if predicate is not None:
            native_predicate = expression_builder.build(predicate, "aggregation predicate")
        native_keys = [
            expression_builder.build(key, f"aggregation key at position {key_idx}")
            for key_idx, key in enumerate(key_list)
        ]
        native_aggregates = []
        for aggregate_idx, aggregate in enumerate(aggregate_list):
            native_expression = None
            if aggregate._expression is not None:
                native_expression = expression_builder.build(
                    aggregate._expression,
                    f"aggregate at position {aggregate_idx}",
                )
            native_aggregates.append(
                dbcompiler._native.Aggregate(native_expression, aggregate._function)
            )

        super().__init__(
            dbcompiler._native.aggregation_node(
                input._native,
                native_predicate,
                native_aggregates,
                native_keys,
                strategy,
                use_dict_preagg,
                hash_function,
                (
                    cardinality_upper_bound.table_name
                    if cardinality_upper_bound is not None
                    else None
                ),
                _resolve_preload_columns(
                    input, mapping_preload_columns, "mapping_preload_columns"
                ),
                _resolve_preload_columns(
                    input, aggregate_preload_columns, "aggregate_preload_columns"
                ),
                _validate_tile_rows(tile_rows),
                algorithm,
            ),
            [OutputColumn(key.name, key.data_type) for key in key_list]
            + [
                OutputColumn(aggregate.name, aggregate.data_type)
                for aggregate in aggregate_list
            ],
        )


@dataclass(frozen=True)
class SortKey:
    """One input column and its ordering within a lexicographic sort."""

    column: str | int
    ascending: bool = True
    nulls_first: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.ascending, bool):
            raise TypeError("sort-key ascending must be a bool")
        if not isinstance(self.nulls_first, bool):
            raise TypeError("sort-key nulls_first must be a bool")


class SortNode(PlanNode):
    """Global ordering over all rows produced by an input plan node.

    A bare column name or index is shorthand for an ascending key with nulls last. Use
    :class:`SortKey` to request descending order or nulls first. An optional ``limit``
    returns at most that many ordered rows using bounded Top-K selection. A limit of
    zero returns no rows. Limits above 128 are currently unsupported. Equal-key rows
    have unspecified relative order. For distributed Top-K, apply a limited sort
    locally, gather, then apply a second limited sort.
    """

    __slots__ = ("_sort_key_indices",)

    def __init__(
        self,
        input: PlanNode,  # noqa: A002 - mirrors the C++ parameter name
        keys: Iterable[SortKey | str | int],
        *,
        limit: int | None = None,
    ):
        if limit is not None:
            if isinstance(limit, bool) or not isinstance(limit, int):
                raise TypeError("SortNode limit must be an integer or None")
            if limit < 0:
                raise ValueError("SortNode limit must be nonnegative")

        normalized_keys = [
            key if isinstance(key, SortKey) else SortKey(key) for key in keys
        ]
        if not normalized_keys:
            raise ValueError("SortNode must have at least one sort key")

        native_keys = []
        sort_key_indices = []
        for key in normalized_keys:
            column_idx = input.column_index(key.column)
            sort_key_indices.append(column_idx)
            native_keys.append(
                dbcompiler._native._SortKey(column_idx, key.ascending, key.nulls_first)
            )

        super().__init__(
            dbcompiler._native.sort_node(input._native, native_keys, limit), input.output_columns
        )
        self._sort_key_indices = tuple(sort_key_indices)

    @property
    def sort_key_indices(self) -> tuple[int, ...]:
        """Output column indices defining this node's ORDER BY keys, in key order."""
        return self._sort_key_indices
