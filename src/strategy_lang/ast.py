"""Typed, immutable AST for the strategy language.

Every node records the 1-based ``line`` / ``col`` of the token that started it,
so later stages can report errors at the right place. Nodes are frozen
dataclasses; nothing in the package hashes them (deduplication in the compiler
uses integer ids), so deep left-associative chains never cause recursive
hashing.
"""

from __future__ import annotations

from dataclasses import dataclass

FIELDS = {
    "open": "Open",
    "high": "High",
    "low": "Low",
    "close": "Close",
    "volume": "Volume",
}

ARITH_OPS = ("+", "-", "*", "/")
COMPARE_OPS = ("<", "<=", ">", ">=", "==", "!=")
BOOL_OPS = ("and", "or")


@dataclass(frozen=True)
class Number:
    value: float
    is_int: bool
    line: int
    col: int


@dataclass(frozen=True)
class Field:
    name: str  # one of FIELDS
    line: int
    col: int


@dataclass(frozen=True)
class Name:
    name: str  # a previously defined `let`
    line: int
    col: int


@dataclass(frozen=True)
class Call:
    func: str
    args: tuple[Expr, ...]
    line: int
    col: int


@dataclass(frozen=True)
class Neg:
    operand: Expr
    line: int
    col: int


@dataclass(frozen=True)
class Not:
    operand: Expr
    line: int
    col: int


@dataclass(frozen=True)
class BinOp:
    op: str  # one of ARITH_OPS
    left: Expr
    right: Expr
    line: int
    col: int


@dataclass(frozen=True)
class Compare:
    op: str  # one of COMPARE_OPS
    left: Expr
    right: Expr
    line: int
    col: int


@dataclass(frozen=True)
class BoolOp:
    op: str  # one of BOOL_OPS
    left: Expr
    right: Expr
    line: int
    col: int


Expr = Number | Field | Name | Call | Neg | Not | BinOp | Compare | BoolOp


@dataclass(frozen=True)
class Let:
    name: str
    value: Expr
    line: int
    col: int


@dataclass(frozen=True)
class Rule:
    kind: str  # "entry" or "exit"
    condition: Expr
    line: int
    col: int


Statement = Let | Rule


@dataclass(frozen=True)
class Program:
    statements: tuple[Statement, ...]
    node_count: int
    call_count: int


def children(node: Expr) -> tuple[Expr, ...]:
    """Direct sub-expressions of ``node`` (used by iterative traversals)."""
    if isinstance(node, (Number, Field, Name)):
        return ()
    if isinstance(node, Call):
        return node.args
    if isinstance(node, (Neg, Not)):
        return (node.operand,)
    if isinstance(node, (BinOp, Compare, BoolOp)):
        return (node.left, node.right)
    raise AssertionError(f"unknown node {type(node).__name__}")
