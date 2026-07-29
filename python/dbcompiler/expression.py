# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

"""Operator-overloading wrappers over the bound expression AST.

An :class:`Expression` wraps a bound ``_dbcompiler.Expression`` node. Arithmetic and comparison
operators build :class:`BinaryExpression` nodes; type checking happens eagerly in C++ at node
construction, so type mismatches surface where the expression is written, not at compile time.
Python additionally tracks the immediate plan inputs referenced by each expression so an operator
cannot accidentally consume a positional reference belonging to an ancestor or unrelated input.
"""

from __future__ import annotations

import datetime

from dbcompiler import _dbcompiler as _core

_unix_epoch = datetime.date(1970, 1, 1)


def _validate_alias(name: str) -> None:
    if not isinstance(name, str):
        raise TypeError(f"column alias must be a string, got {type(name).__name__}")
    if not name:
        raise ValueError("column alias must not be empty")


class Expression:
    """Wrapper around a bound expression node with Python operator sugar and plan provenance."""

    __slots__ = ("_core", "_name", "_source_nodes")

    def __init__(
        self,
        core,
        *,
        name: str | None = None,
        source_nodes: frozenset[object] = frozenset(),
    ):
        self._core = core
        self._name = name
        self._source_nodes = source_nodes

    @property
    def data_type(self):
        return self._core.data_type

    @property
    def name(self) -> str | None:
        """Optional output name carried by this expression."""
        return self._name

    def alias(self, name: str) -> Expression:
        """Return this expression with an output name; computation and provenance are unchanged."""
        _validate_alias(name)
        return Expression(
            self._core,
            name=name,
            source_nodes=self._source_nodes,
        )

    def _binary(self, op, other, reflected: bool = False) -> Expression:
        other = _as_expression(other)
        left, right = (other, self) if reflected else (self, other)
        return Expression(
            _core.binary_expression(op, left._core, right._core),
            source_nodes=left._source_nodes | right._source_nodes,
        )

    def __add__(self, other) -> Expression:
        return self._binary(_core.BinaryOperator.ADD, other)

    def __radd__(self, other) -> Expression:
        return self._binary(_core.BinaryOperator.ADD, other, reflected=True)

    def __sub__(self, other) -> Expression:
        return self._binary(_core.BinaryOperator.SUB, other)

    def __rsub__(self, other) -> Expression:
        return self._binary(_core.BinaryOperator.SUB, other, reflected=True)

    def __mul__(self, other) -> Expression:
        return self._binary(_core.BinaryOperator.MUL, other)

    def __rmul__(self, other) -> Expression:
        return self._binary(_core.BinaryOperator.MUL, other, reflected=True)

    def __truediv__(self, other) -> Expression:
        return self._binary(_core.BinaryOperator.DIV, other)

    def __rtruediv__(self, other) -> Expression:
        return self._binary(_core.BinaryOperator.DIV, other, reflected=True)

    def __lt__(self, other) -> Expression:
        return self._binary(_core.BinaryOperator.LESS, other)

    def __le__(self, other) -> Expression:
        return self._binary(_core.BinaryOperator.LESS_EQUAL, other)

    def __gt__(self, other) -> Expression:
        return self._binary(_core.BinaryOperator.GREATER, other)

    def __ge__(self, other) -> Expression:
        return self._binary(_core.BinaryOperator.GREATER_EQUAL, other)

    def __eq__(self, other) -> Expression:  # type: ignore[override]
        return self._binary(_core.BinaryOperator.EQUAL, other)

    def __ne__(self, other) -> Expression:  # type: ignore[override]
        return self._binary(_core.BinaryOperator.NOT_EQUAL, other)

    def __and__(self, other) -> Expression:
        return self._binary(_core.BinaryOperator.LOGICAL_AND, other)

    def __or__(self, other) -> Expression:
        return self._binary(_core.BinaryOperator.LOGICAL_OR, other)

    def __bool__(self) -> bool:
        """Always raises: an expression describes a computation, not a value that is true or false.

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
        return Expression(
            _core.unary_expression(_core.UnaryOperator.IS_NULL, self._core),
            source_nodes=self._source_nodes,
        )

    def is_not_null(self) -> Expression:
        return Expression(
            _core.unary_expression(_core.UnaryOperator.IS_NOT_NULL, self._core),
            source_nodes=self._source_nodes,
        )

    def __repr__(self) -> str:
        name = f", name={self.name!r}" if self.name is not None else ""
        return f"Expression({self.data_type!r}{name})"


def _as_expression(value) -> Expression:
    if isinstance(value, Expression):
        return value
    if isinstance(value, bool):
        raise TypeError("bool literals are not supported; build a BOOL expression instead")
    if isinstance(value, int):
        return lit(value)
    raise TypeError(
        f"cannot use {type(value).__name__!r} in an expression; wrap it with lit_int64 / "
        "lit_date / lit_decimal64 to pick an explicit literal type"
    )


def lit(value: int) -> Expression:
    """INT32 literal. Use the ``lit_*`` variants for other literal types."""
    return Expression(_core.literal_int32(value))


def lit_int64(value: int) -> Expression:
    return Expression(_core.literal_int64(value))


def lit_date(value: int | datetime.date) -> Expression:
    """DATE literal from days since the Unix epoch or a :class:`datetime.date`."""
    if isinstance(value, datetime.date):
        value = (value - _unix_epoch).days
    return Expression(_core.literal_date(value))


def lit_decimal64(raw_value: int, scale: int) -> Expression:
    """DECIMAL64 literal representing ``raw_value * 10**-scale`` (e.g. 1.00 is ``(100, 2)``)."""
    return Expression(_core.literal_decimal64(raw_value, scale))
