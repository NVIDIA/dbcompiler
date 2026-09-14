# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

"""Typed Python expression AST and conversion to bound C++ expressions.

Expression operators ask the C++ type rules for their result immediately, so invalid expressions
still fail where they are written. The corresponding native AST is built when a plan node consumes
the expression, once the input side of every column reference is known for joins.
"""

from __future__ import annotations

import datetime

import dbcompiler._native

_unix_epoch = datetime.date(1970, 1, 1)


def _validate_alias(name: str) -> None:
    if not isinstance(name, str):
        raise TypeError(f"column alias must be a string, got {type(name).__name__}")
    if not name:
        raise ValueError("column alias must not be empty")


class _ExpressionNode:
    """Base for implementation nodes shared by expression aliases."""

    __slots__ = ("data_type",)

    def __init__(self, data_type):
        self.data_type = data_type


class _LiteralNode(_ExpressionNode):
    __slots__ = ("native",)

    def __init__(self, native):
        super().__init__(native.data_type)
        self.native = native


class _ColumnRefNode(_ExpressionNode):
    __slots__ = ("column_idx", "owner")

    def __init__(self, owner: object, column_idx: int, data_type):
        super().__init__(data_type)
        self.owner = owner
        self.column_idx = column_idx


class _BinaryNode(_ExpressionNode):
    __slots__ = ("left", "op", "right")

    def __init__(self, op, left: _ExpressionNode, right: _ExpressionNode, data_type):
        super().__init__(data_type)
        self.op = op
        self.left = left
        self.right = right


class _UnaryNode(_ExpressionNode):
    __slots__ = ("child", "op")

    def __init__(self, op, child: _ExpressionNode, data_type):
        super().__init__(data_type)
        self.op = op
        self.child = child


class _CastNode(_ExpressionNode):
    __slots__ = ("child", "target_type")

    def __init__(self, child: _ExpressionNode, target_type, data_type):
        super().__init__(data_type)
        self.child = child
        self.target_type = target_type


class _SubstringNode(_ExpressionNode):
    __slots__ = ("child", "length", "start")

    def __init__(self, child: _ExpressionNode, start: int, length: int, data_type):
        super().__init__(data_type)
        self.child = child
        self.start = start
        self.length = length


class _StringMatchNode(_ExpressionNode):
    __slots__ = ("child", "segments")

    def __init__(self, child: _ExpressionNode, segments: tuple[str, ...], data_type):
        super().__init__(data_type)
        self.child = child
        self.segments = segments


class _IfThenElseNode(_ExpressionNode):
    __slots__ = ("condition", "else_node", "then_node")

    def __init__(
        self,
        condition: _ExpressionNode,
        then_node: _ExpressionNode,
        else_node: _ExpressionNode,
        data_type,
    ):
        super().__init__(data_type)
        self.condition = condition
        self.then_node = then_node
        self.else_node = else_node


class _NativeExpressionBuilder:
    """Build native expressions for one plan-node input scope, preserving AST sharing."""

    __slots__ = ("_input_side_by_node", "_native_by_node")

    def __init__(self, input_side_by_node: dict[object, object]):
        self._input_side_by_node = dict(input_side_by_node)
        self._native_by_node: dict[_ExpressionNode, object] = {}

    def build(self, expression: Expression, description: str):
        """Convert ``expression`` and identify an out-of-scope column using ``description``."""
        if not isinstance(expression, Expression):
            raise TypeError(
                f"{description} must be an Expression, got {type(expression).__name__}"
            )
        return self._build_node(expression._node, description)

    def _build_node(self, node: _ExpressionNode, description: str):
        cached_native = self._native_by_node.get(node)
        if cached_native is not None:
            return cached_native

        if isinstance(node, _LiteralNode):
            native = node.native
        elif isinstance(node, _ColumnRefNode):
            input_side = self._input_side_by_node.get(node.owner)
            if input_side is None:
                allowed_inputs = (
                    "its immediate input"
                    if len(self._input_side_by_node) == 1
                    else "either immediate input"
                )
                raise ValueError(
                    f"{description} references a column that does not belong to {allowed_inputs}"
                )
            native = dbcompiler._native.column_ref(
                node.column_idx, node.data_type, input_side
            )
        elif isinstance(node, _BinaryNode):
            native = dbcompiler._native.binary_expression(
                node.op,
                self._build_node(node.left, description),
                self._build_node(node.right, description),
            )
        elif isinstance(node, _UnaryNode):
            native = dbcompiler._native.unary_expression(
                node.op, self._build_node(node.child, description)
            )
        elif isinstance(node, _CastNode):
            native = dbcompiler._native.cast_decimal64_expression(
                self._build_node(node.child, description), node.target_type.scale
            )
        elif isinstance(node, _SubstringNode):
            native = dbcompiler._native.substring_expression(
                self._build_node(node.child, description), node.start, node.length
            )
        elif isinstance(node, _StringMatchNode):
            native = dbcompiler._native.string_match_expression(
                self._build_node(node.child, description), node.segments
            )
        elif isinstance(node, _IfThenElseNode):
            native = dbcompiler._native.if_then_else_expression(
                self._build_node(node.condition, description),
                self._build_node(node.then_node, description),
                self._build_node(node.else_node, description),
            )
        else:
            raise TypeError(f"unsupported expression node {type(node).__name__}")

        self._native_by_node[node] = native
        return native


class Expression:
    """Typed expression description with Python operator sugar and an optional output name."""

    __slots__ = ("_name", "_node")

    def __init__(self, node: _ExpressionNode, *, name: str | None = None):
        self._node = node
        self._name = name

    @property
    def data_type(self):
        return self._node.data_type

    @property
    def name(self) -> str | None:
        """Optional output name carried by this expression."""
        return self._name

    def alias(self, name: str) -> Expression:
        """Return this expression with an output name; the underlying AST remains shared."""
        _validate_alias(name)
        return Expression(self._node, name=name)

    def _binary(self, op, other, reflected: bool = False) -> Expression:
        other = _as_expression(other)
        left, right = (other, self) if reflected else (self, other)
        data_type = dbcompiler._native.binary_expression_result_type(
            op, left.data_type, right.data_type
        )
        return Expression(_BinaryNode(op, left._node, right._node, data_type))

    def _unary(self, op) -> Expression:
        data_type = dbcompiler._native.unary_expression_result_type(op, self.data_type)
        return Expression(_UnaryNode(op, self._node, data_type))

    def __add__(self, other) -> Expression:
        return self._binary(dbcompiler._native.BinaryOperator.ADD, other)

    def __radd__(self, other) -> Expression:
        return self._binary(dbcompiler._native.BinaryOperator.ADD, other, reflected=True)

    def __sub__(self, other) -> Expression:
        return self._binary(dbcompiler._native.BinaryOperator.SUB, other)

    def __rsub__(self, other) -> Expression:
        return self._binary(dbcompiler._native.BinaryOperator.SUB, other, reflected=True)

    def __mul__(self, other) -> Expression:
        return self._binary(dbcompiler._native.BinaryOperator.MUL, other)

    def __rmul__(self, other) -> Expression:
        return self._binary(dbcompiler._native.BinaryOperator.MUL, other, reflected=True)

    def __truediv__(self, other) -> Expression:
        return self._binary(dbcompiler._native.BinaryOperator.DIV, other)

    def __rtruediv__(self, other) -> Expression:
        return self._binary(dbcompiler._native.BinaryOperator.DIV, other, reflected=True)

    def __lt__(self, other) -> Expression:
        return self._binary(dbcompiler._native.BinaryOperator.LESS, other)

    def __le__(self, other) -> Expression:
        return self._binary(dbcompiler._native.BinaryOperator.LESS_EQUAL, other)

    def __gt__(self, other) -> Expression:
        return self._binary(dbcompiler._native.BinaryOperator.GREATER, other)

    def __ge__(self, other) -> Expression:
        return self._binary(dbcompiler._native.BinaryOperator.GREATER_EQUAL, other)

    def __eq__(self, other) -> Expression:  # type: ignore[override]
        return self._binary(dbcompiler._native.BinaryOperator.EQUAL, other)

    def __ne__(self, other) -> Expression:  # type: ignore[override]
        return self._binary(dbcompiler._native.BinaryOperator.NOT_EQUAL, other)

    def __and__(self, other) -> Expression:
        return self._binary(dbcompiler._native.BinaryOperator.LOGICAL_AND, other)

    def __or__(self, other) -> Expression:
        return self._binary(dbcompiler._native.BinaryOperator.LOGICAL_OR, other)

    def __invert__(self) -> Expression:
        """Negate a BOOL expression, preserving its nullability as in SQL NOT.

        Compilation of nullable NOT expressions is not yet implemented.
        """
        return self._unary(dbcompiler._native.UnaryOperator.LOGICAL_NOT)

    def string_match(self, *segments: str) -> Expression:
        """Match case-sensitive literal byte sequences in order, without overlap.

        Any bytes may appear before, between, or after the segments. Percent signs and underscores
        within the segments are literal bytes. Empty segments consume no bytes, and zero segments
        match every non-null string. The BOOL result preserves the input's nullability.
        """
        if any(not isinstance(segment, str) for segment in segments):
            raise TypeError("string_match segments must be string literals")
        data_type = dbcompiler._native.string_match_expression_result_type(self.data_type)
        return Expression(_StringMatchNode(self._node, segments, data_type))

    def contains(self, pattern: str) -> Expression:
        """Return whether this STRING expression contains the literal byte sequence ``pattern``."""
        if not isinstance(pattern, str):
            raise TypeError("contains pattern must be a string literal")
        return self.string_match(pattern)

    def starts_with(self, prefix: str) -> Expression:
        """Return whether this STRING expression starts with literal bytes ``prefix``."""
        if not isinstance(prefix, str):
            raise TypeError("starts_with prefix must be a string literal")
        return self._binary(dbcompiler._native.BinaryOperator.STARTS_WITH, lit_string(prefix))

    def ends_with(self, suffix: str) -> Expression:
        """Return whether this STRING expression ends with the literal byte sequence ``suffix``."""
        if not isinstance(suffix, str):
            raise TypeError("ends_with suffix must be a string literal")
        return self._binary(dbcompiler._native.BinaryOperator.ENDS_WITH, lit_string(suffix))

    def substring(self, start: int, length: int) -> Expression:
        """Return up to ``length`` bytes of this STRING expression from one-based ``start``.

        This is SQL's ``substring(s from start for length)``. A start past the end yields the empty
        string and a length past the end is clipped. Bytes are counted, not characters. A result of
        at most six bytes is a complete string usable anywhere; a longer one can currently only be
        produced by a :class:`~dbcompiler.ProjectNode`, which stores its bytes in the new column.
        """
        for name, value in (("start", start), ("length", length)):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"substring {name} must be an int")
        data_type = dbcompiler._native.substring_expression_result_type(
            self.data_type, start, length
        )
        return Expression(_SubstringNode(self._node, start, length, data_type))

    def __bool__(self) -> bool:
        """Always raises because an expression describes a computation, not a truth value.

        Python cannot overload ``and``, ``or``, ``not``, or chained comparisons; it asks the operand
        whether it is true and then discards it. Without this method every expression would answer
        "true", so ``a and b`` would quietly evaluate to ``b`` and drop half of a predicate, and
        ``a < b < c`` would keep only ``b < c``. Failing here turns those silent wrong answers into
        an error at the line that wrote them.
        """
        raise TypeError(
            "an Expression has no truth value; combine predicates with & and | rather than and / "
            "or / not, and write a < b and b < c as (a < b) & (b < c)"
        )

    def is_null(self) -> Expression:
        return self._unary(dbcompiler._native.UnaryOperator.IS_NULL)

    def is_not_null(self) -> Expression:
        return self._unary(dbcompiler._native.UnaryOperator.IS_NOT_NULL)

    def year(self) -> Expression:
        """Return the Gregorian year of this non-nullable DATE expression as INT64."""
        return self._unary(dbcompiler._native.UnaryOperator.YEAR)

    def __repr__(self) -> str:
        name = f", name={self.name!r}" if self.name is not None else ""
        return f"Expression({self.data_type!r}{name})"


def _column_ref(
    owner: object,
    column_idx: int,
    data_type,
    *,
    name: str | None = None,
) -> Expression:
    return Expression(_ColumnRefNode(owner, column_idx, data_type), name=name)


def _literal(native) -> Expression:
    return Expression(_LiteralNode(native))


def _as_expression(value) -> Expression:
    if isinstance(value, Expression):
        return value
    if isinstance(value, bool):
        raise TypeError("bool literals are not supported; build a BOOL expression instead")
    if isinstance(value, int):
        return lit(value)
    if isinstance(value, str):
        return lit_string(value)
    raise TypeError(
        f"cannot use {type(value).__name__!r} in an expression; wrap it with lit_int64 / "
        "lit_date / lit_decimal64 / lit_string to pick an explicit literal type"
    )


def lit(value: int) -> Expression:
    """INT32 literal. Use the ``lit_*`` variants for other literal types."""
    return _literal(dbcompiler._native.literal_int32(value))


def lit_int64(value: int) -> Expression:
    return _literal(dbcompiler._native.literal_int64(value))


def lit_date(value: int | datetime.date) -> Expression:
    """DATE literal from days since the Unix epoch or a :class:`datetime.date`."""
    if isinstance(value, datetime.date):
        value = (value - _unix_epoch).days
    return _literal(dbcompiler._native.literal_date(value))


def lit_decimal64(raw_value: int, scale: int) -> Expression:
    """DECIMAL64 literal representing ``raw_value * 10**-scale`` (e.g. 1.00 is ``(100, 2)``)."""
    return _literal(dbcompiler._native.literal_decimal64(raw_value, scale))


def lit_string(value: str) -> Expression:
    """STRING literal used by equality, substring, and suffix predicates."""
    if not isinstance(value, str):
        raise TypeError(f"STRING literal must be str, got {type(value).__name__}")
    return _literal(dbcompiler._native.literal_string(value))


def cast_decimal64(expression: Expression, scale: int) -> Expression:
    """Convert an integer-like expression to DECIMAL64 with an explicit target scale.

    INT32 and INT64 inputs start at scale zero. DECIMAL64 inputs are rescaled while preserving
    their represented value, with downscaling truncated toward zero.
    """
    if not isinstance(expression, Expression):
        raise TypeError(
            f"cast_decimal64 operand must be an Expression, got {type(expression).__name__}"
        )
    if isinstance(scale, bool) or not isinstance(scale, int):
        raise TypeError("cast_decimal64 scale must be an int")
    target_type = dbcompiler._native.make_data_type(
        dbcompiler._native.DataType.TypeId.DECIMAL64, scale=scale
    )
    data_type = dbcompiler._native.cast_expression_result_type(
        expression.data_type, target_type
    )
    return Expression(_CastNode(expression._node, target_type, data_type))


def if_then_else(condition: Expression, then_value, else_value) -> Expression:
    """Return ``then_value`` when ``condition`` is true and ``else_value`` otherwise.

    Only the selected branch is evaluated. Both branches must have the same supported fixed-width
    type; use an explicit ``lit_*`` helper when Python's default INT32 literal is not appropriate.
    """
    if not isinstance(condition, Expression):
        raise TypeError(
            f"if_then_else condition must be an Expression, got {type(condition).__name__}"
        )
    then_expression = _as_expression(then_value)
    else_expression = _as_expression(else_value)
    data_type = dbcompiler._native.if_then_else_expression_result_type(
        condition.data_type,
        then_expression.data_type,
        else_expression.data_type,
    )
    return Expression(
        _IfThenElseNode(
            condition._node,
            then_expression._node,
            else_expression._node,
            data_type,
        )
    )


def year(expression: Expression) -> Expression:
    """Return the Gregorian year of a non-nullable DATE expression as INT64."""
    if not isinstance(expression, Expression):
        raise TypeError(f"year operand must be an Expression, got {type(expression).__name__}")
    return expression.year()
