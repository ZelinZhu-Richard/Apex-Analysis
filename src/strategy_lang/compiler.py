"""Type checker and compiler: AST -> topologically ordered DAG of operations.

Two value types exist:

* ``num``  - a numeric series (price fields, indicators, arithmetic, literals)
* ``bool`` - a boolean series (comparisons, crossover/crossunder, and/or/not)

Window arguments must be integer literals in ``MIN_WINDOW..MAX_WINDOW``; the
``k`` argument of the Bollinger functions must be a numeric literal. ``let``
names are inlined, and structurally identical sub-expressions are merged, so
every distinct computation appears exactly once in :attr:`Plan.ops`. The
traversal is iterative (explicit stack), never recursive.
"""

from __future__ import annotations

from dataclasses import dataclass

from . import ast as A
from .errors import LimitExceeded, TypeError_
from .limits import MAX_WINDOW, MIN_WINDOW

NUM = "num"
BOOL = "bool"

# Parameter kinds: "series" (any numeric expression), "window" (integer
# literal in MIN_WINDOW..MAX_WINDOW), "number" (numeric literal).
SIGNATURES: dict[str, tuple[tuple[str, ...], str]] = {
    "sma": (("series", "window"), NUM),
    "ema": (("series", "window"), NUM),
    "rsi": (("series", "window"), NUM),
    "highest": (("series", "window"), NUM),
    "lowest": (("series", "window"), NUM),
    "shift": (("series", "window"), NUM),
    "atr": (("window",), NUM),
    "macd_line": (("series", "window", "window"), NUM),
    "macd_signal": (("series", "window", "window", "window"), NUM),
    "macd_hist": (("series", "window", "window", "window"), NUM),
    "bbands_upper": (("series", "window", "number"), NUM),
    "bbands_mid": (("series", "window", "number"), NUM),
    "bbands_lower": (("series", "window", "number"), NUM),
    "crossover": (("series", "series"), BOOL),
    "crossunder": (("series", "series"), BOOL),
}

_ARITH_KIND = {"+": "add", "-": "sub", "*": "mul", "/": "div"}
_COMPARE_KIND = {"<": "lt", "<=": "le", ">": "gt", ">=": "ge", "==": "eq", "!=": "ne"}

Param = float | int | str


@dataclass(frozen=True)
class Op:
    """One node of the compiled DAG. ``args`` index earlier ops in the plan."""

    kind: str
    args: tuple[int, ...]
    params: tuple[Param, ...]
    type: str


@dataclass(frozen=True)
class Plan:
    ops: tuple[Op, ...]
    entries: tuple[int, ...]
    exits: tuple[int, ...]
    fields: tuple[str, ...]  # DataFrame columns the plan reads
    source_nodes: int
    source_calls: int


def _type_name(t: str) -> str:
    return "a number series" if t == NUM else "a true/false condition"


class _Compiler:
    def __init__(self) -> None:
        self.ops: list[Op] = []
        self.index: dict[tuple[str, tuple[int, ...], tuple[Param, ...]], int] = {}
        self.env: dict[str, int] = {}

    def emit(self, kind: str, args: tuple[int, ...], params: tuple[Param, ...], typ: str) -> int:
        key = (kind, args, params)
        found = self.index.get(key)
        if found is not None:
            return found
        self.ops.append(Op(kind, args, params, typ))
        self.index[key] = len(self.ops) - 1
        return len(self.ops) - 1

    def type_of(self, op_id: int) -> str:
        return self.ops[op_id].type

    # -- calls ---------------------------------------------------------------
    @staticmethod
    def call_series_args(node: A.Call) -> tuple[A.Expr, ...]:
        params, _ = SIGNATURES[node.func]
        if len(node.args) != len(params):
            raise TypeError_(
                f"{node.func}() takes {len(params)} argument(s) ({', '.join(params)}), "
                f"got {len(node.args)}",
                node.line,
                node.col,
            )
        return tuple(arg for arg, kind in zip(node.args, params) if kind == "series")

    @staticmethod
    def literal_params(node: A.Call) -> tuple[Param, ...]:
        params, _ = SIGNATURES[node.func]
        out: list[Param] = []
        for pos, (arg, kind) in enumerate(zip(node.args, params), start=1):
            if kind == "window":
                if not (isinstance(arg, A.Number) and arg.is_int):
                    raise TypeError_(
                        f"argument {pos} of {node.func}() must be a whole-number literal "
                        f"between {MIN_WINDOW} and {MAX_WINDOW}",
                        arg.line,
                        arg.col,
                    )
                if not MIN_WINDOW <= arg.value <= MAX_WINDOW:
                    raise LimitExceeded(
                        f"argument {pos} of {node.func}() is {arg.value:g}; windows must be "
                        f"between {MIN_WINDOW} and {MAX_WINDOW}",
                        arg.line,
                        arg.col,
                    )
                out.append(int(arg.value))
            elif kind == "number":
                if not isinstance(arg, A.Number):
                    raise TypeError_(
                        f"argument {pos} of {node.func}() must be a numeric literal",
                        arg.line,
                        arg.col,
                    )
                out.append(float(arg.value))
        return tuple(out)

    # -- expressions ---------------------------------------------------------
    def child_exprs(self, node: A.Expr) -> tuple[A.Expr, ...]:
        if isinstance(node, A.Call):
            return self.call_series_args(node)
        return A.children(node)

    def expect_type(self, op_id: int, want: str, node: A.Expr, role: str) -> None:
        got = self.type_of(op_id)
        if got != want:
            raise TypeError_(
                f"{role} must be {_type_name(want)}, but this is {_type_name(got)}",
                node.line,
                node.col,
            )

    def build(self, node: A.Expr, kids: list[int], kid_nodes: tuple[A.Expr, ...]) -> int:
        if isinstance(node, A.Number):
            return self.emit("const", (), (float(node.value),), NUM)
        if isinstance(node, A.Field):
            return self.emit("field", (), (A.FIELDS[node.name],), NUM)
        if isinstance(node, A.Name):
            return self.env[node.name]
        if isinstance(node, A.Neg):
            self.expect_type(kids[0], NUM, kid_nodes[0], "the operand of unary '-'")
            return self.emit("neg", (kids[0],), (), NUM)
        if isinstance(node, A.Not):
            self.expect_type(kids[0], BOOL, kid_nodes[0], "the operand of 'not'")
            return self.emit("not", (kids[0],), (), BOOL)
        if isinstance(node, A.BinOp):
            for k, kn, side in zip(kids, kid_nodes, ("left", "right")):
                self.expect_type(k, NUM, kn, f"the {side} operand of '{node.op}'")
            return self.emit(_ARITH_KIND[node.op], tuple(kids), (), NUM)
        if isinstance(node, A.Compare):
            for k, kn, side in zip(kids, kid_nodes, ("left", "right")):
                self.expect_type(k, NUM, kn, f"the {side} side of '{node.op}'")
            return self.emit(_COMPARE_KIND[node.op], tuple(kids), (), BOOL)
        if isinstance(node, A.BoolOp):
            for k, kn, side in zip(kids, kid_nodes, ("left", "right")):
                self.expect_type(k, BOOL, kn, f"the {side} side of '{node.op}'")
            return self.emit(node.op, tuple(kids), (), BOOL)
        if isinstance(node, A.Call):
            _, result_type = SIGNATURES[node.func]
            for pos, (k, kn) in enumerate(zip(kids, kid_nodes), start=1):
                self.expect_type(k, NUM, kn, f"series argument {pos} of {node.func}()")
            params = self.literal_params(node)
            args = tuple(kids)
            if node.func == "atr":
                # atr(n) is computed from the High, Low and Close fields.
                args = tuple(self.emit("field", (), (col,), NUM) for col in ("High", "Low", "Close"))
            return self.emit(node.func, args, params, result_type)
        raise AssertionError(f"unknown node {type(node).__name__}")

    def compile_expr(self, root: A.Expr) -> int:
        """Post-order traversal with an explicit stack (no Python recursion)."""
        results: dict[int, int] = {}
        stack: list[tuple[A.Expr, bool]] = [(root, False)]
        while stack:
            node, expanded = stack.pop()
            if expanded:
                kid_nodes = self.child_exprs(node)
                kids = [results[id(k)] for k in kid_nodes]
                results[id(node)] = self.build(node, kids, kid_nodes)
                continue
            stack.append((node, True))
            for kid in reversed(self.child_exprs(node)):
                stack.append((kid, False))
        return results[id(root)]

    def compile_program(self, program: A.Program) -> Plan:
        entries: list[int] = []
        exits: list[int] = []
        for stmt in program.statements:
            if isinstance(stmt, A.Let):
                self.env[stmt.name] = self.compile_expr(stmt.value)
            else:
                op_id = self.compile_expr(stmt.condition)
                self.expect_type(op_id, BOOL, stmt.condition, f"the condition of an '{stmt.kind}' rule")
                (entries if stmt.kind == "entry" else exits).append(op_id)
        fields = tuple(sorted({str(op.params[0]) for op in self.ops if op.kind == "field"}))
        return Plan(
            tuple(self.ops),
            tuple(entries),
            tuple(exits),
            fields,
            program.node_count,
            program.call_count,
        )


def compile_program(program: A.Program) -> Plan:
    return _Compiler().compile_program(program)
