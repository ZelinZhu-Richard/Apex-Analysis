"""Every limit in src/strategy_lang/limits.py, at the boundary and at boundary + 1."""

import pandas as pd
import pytest

from src.strategy_lang import (
    LimitExceeded,
    compile_strategy,
    evaluate,
    parse,
    run_strategy,
)
from src.strategy_lang import limits as L
from src.strategy_lang.lexer import tokenize
from tests.strategy_lang.helpers import make_df


def test_limit_values_are_the_specified_ones():
    assert L.MAX_SOURCE_CHARS == 4000
    assert L.MAX_AST_NODES == 300
    assert L.MAX_DEPTH == 20
    assert L.MAX_LETS == 32
    assert L.MAX_INDICATOR_CALLS == 24
    assert L.MAX_WINDOW == 1000
    assert L.MIN_WINDOW == 1
    assert L.MAX_BARS == 50_000
    assert L.MAX_NUMERIC_LITERAL == 1e9
    assert L.MAX_COST == 5_000_000
    assert L.MAX_IDENT_LEN == 32


# --- MAX_SOURCE_CHARS -------------------------------------------------------------

def padded(n_chars):
    base = "entry when close > 1\n#"
    return base + "x" * (n_chars - len(base))


def test_max_source_chars_boundary():
    src = padded(L.MAX_SOURCE_CHARS)
    assert len(src) == L.MAX_SOURCE_CHARS
    compile_strategy(src)


def test_max_source_chars_plus_one():
    with pytest.raises(LimitExceeded, match="characters"):
        compile_strategy(padded(L.MAX_SOURCE_CHARS + 1))


# --- MAX_TOKENS ----------------------------------------------------------------------

def test_max_tokens_boundary():
    toks = tokenize("1 " * L.MAX_TOKENS)
    assert len(toks) == L.MAX_TOKENS + 1  # + EOF


def test_max_tokens_plus_one():
    with pytest.raises(LimitExceeded, match="tokens") as exc:
        tokenize("1 " * (L.MAX_TOKENS + 1))
    assert exc.value.column == 2 * L.MAX_TOKENS + 1


# --- MAX_IDENT_LEN -------------------------------------------------------------------

def test_max_ident_len_boundary():
    name = "a" * L.MAX_IDENT_LEN
    compile_strategy(f"let {name} = close\nentry when {name} > 1")


def test_max_ident_len_plus_one():
    name = "a" * (L.MAX_IDENT_LEN + 1)
    with pytest.raises(LimitExceeded, match="identifier") as exc:
        compile_strategy(f"let {name} = close\nentry when {name} > 1")
    assert (exc.value.line, exc.value.column) == (1, 5)


# --- MAX_NUMBER_CHARS -------------------------------------------------------------------

def test_max_number_chars_boundary():
    lit = "0" * (L.MAX_NUMBER_CHARS - 1) + "1"
    compile_strategy(f"entry when close > {lit}")


def test_max_number_chars_plus_one():
    lit = "0" * L.MAX_NUMBER_CHARS + "1"
    with pytest.raises(LimitExceeded, match="numeric literal"):
        compile_strategy(f"entry when close > {lit}")


# --- MAX_NUMERIC_LITERAL ---------------------------------------------------------------

@pytest.mark.parametrize("lit", ["1000000000", "1e9", "1000000000.0"])
def test_max_numeric_literal_boundary(lit):
    compile_strategy(f"entry when close > {lit}")
    compile_strategy(f"entry when close > -{lit}")


@pytest.mark.parametrize("lit", ["1000000001", "1.000000001e9", "1e308", "1e999"])
def test_max_numeric_literal_plus_one(lit):
    with pytest.raises(LimitExceeded, match="out of range") as exc:
        compile_strategy(f"entry when close > -{lit}")
    assert exc.value.column == 21


# --- MAX_AST_NODES ----------------------------------------------------------------------

def program_with_nodes(n):
    # close > -1 + 1 + ... : Field, Neg, k Numbers, (k-1) BinOps, Compare = 2k + 2 nodes
    if n % 2 == 0:
        k = (n - 2) // 2
        return "entry when close > -1" + " + 1" * (k - 1)
    k = (n - 1) // 2
    return "entry when close > 1" + " + 1" * (k - 1)


def test_max_ast_nodes_boundary():
    prog = parse(program_with_nodes(L.MAX_AST_NODES))
    assert prog.node_count == L.MAX_AST_NODES
    compile_strategy(program_with_nodes(L.MAX_AST_NODES))


def test_max_ast_nodes_plus_one():
    with pytest.raises(LimitExceeded, match="expression nodes"):
        parse(program_with_nodes(L.MAX_AST_NODES + 1))


# --- MAX_DEPTH --------------------------------------------------------------------------

@pytest.mark.parametrize(
    "make",
    [
        lambda d: "entry when " + "(" * d + "close" + ")" * d + " > 1",
        lambda d: "entry when " + "not " * d + "close > 1",
        lambda d: "entry when " + "-" * d + "close > 1",
        lambda d: "entry when " + "sma(" * d + "close" + ", 2)" * d + " > 1",
    ],
    ids=["parens", "not", "minus", "calls"],
)
def test_max_depth_boundary_and_plus_one(make):
    compile_strategy(make(L.MAX_DEPTH))
    with pytest.raises(LimitExceeded, match="nested"):
        compile_strategy(make(L.MAX_DEPTH + 1))


def test_max_depth_boundary():
    compile_strategy("entry when " + "(" * L.MAX_DEPTH + "close" + ")" * L.MAX_DEPTH + " > 1")


def test_max_depth_plus_one():
    with pytest.raises(LimitExceeded, match="nested") as exc:
        compile_strategy("entry when " + "(" * (L.MAX_DEPTH + 1) + "close" + ")" * (L.MAX_DEPTH + 1) + " > 1")
    assert exc.value.column == 12 + L.MAX_DEPTH


# --- MAX_LETS ----------------------------------------------------------------------------

def program_with_lets(n):
    lines = [f"let v{i} = close" for i in range(n)]
    return "\n".join(lines) + "\nentry when v0 > 1"


def test_max_lets_boundary():
    compile_strategy(program_with_lets(L.MAX_LETS))


def test_max_lets_plus_one():
    with pytest.raises(LimitExceeded, match="'let'") as exc:
        compile_strategy(program_with_lets(L.MAX_LETS + 1))
    assert (exc.value.line, exc.value.column) == (L.MAX_LETS + 1, 1)


# --- MAX_INDICATOR_CALLS ---------------------------------------------------------------------

def program_with_calls(n):
    return "entry when close > " + " + ".join(f"sma(close, {i + 1})" for i in range(n))


def test_max_indicator_calls_boundary():
    plan = compile_strategy(program_with_calls(L.MAX_INDICATOR_CALLS))
    assert plan.source_calls == L.MAX_INDICATOR_CALLS


def test_max_indicator_calls_plus_one():
    with pytest.raises(LimitExceeded, match="function calls"):
        compile_strategy(program_with_calls(L.MAX_INDICATOR_CALLS + 1))


def test_indicator_calls_are_counted_before_deduplication():
    # 25 identical calls compile to one op but still exceed the source limit.
    with pytest.raises(LimitExceeded, match="function calls"):
        compile_strategy("entry when close > " + " + ".join(["sma(close, 5)"] * (L.MAX_INDICATOR_CALLS + 1)))


# --- MAX_WINDOW / MIN_WINDOW ------------------------------------------------------------------

@pytest.mark.parametrize("fn", ["sma", "ema", "rsi", "highest", "lowest", "shift"])
def test_max_window_boundary(fn):
    compile_strategy(f"entry when {fn}(close, {L.MAX_WINDOW}) > 1")
    compile_strategy(f"entry when {fn}(close, {L.MIN_WINDOW}) > 1")


@pytest.mark.parametrize("fn", ["sma", "ema", "rsi", "highest", "lowest", "shift"])
def test_max_window_plus_one(fn):
    with pytest.raises(LimitExceeded, match="windows"):
        compile_strategy(f"entry when {fn}(close, {L.MAX_WINDOW + 1}) > 1")
    with pytest.raises(LimitExceeded, match="windows"):
        compile_strategy(f"entry when {fn}(close, {L.MIN_WINDOW - 1}) > 1")


@pytest.mark.parametrize(
    "template",
    ["atr({})", "macd_line(close, {}, 26)", "macd_signal(close, 12, 26, {})",
     "macd_hist(close, {}, 26, 9)", "bbands_upper(close, {}, 2)"],
)
def test_window_limit_applies_to_every_window_argument(template):
    compile_strategy(f"entry when {template.format(L.MAX_WINDOW)} > 1")
    with pytest.raises(LimitExceeded):
        compile_strategy(f"entry when {template.format(L.MAX_WINDOW + 1)} > 1")


# --- MAX_BARS ----------------------------------------------------------------------------------

def bars(n):
    idx = pd.RangeIndex(n)
    return pd.DataFrame({"Open": 1.0, "High": 2.0, "Low": 0.5, "Close": 1.5, "Volume": 10.0}, index=idx)


def test_max_bars_boundary():
    out = run_strategy("entry when close > 1", bars(L.MAX_BARS))
    assert len(out) == L.MAX_BARS and (out == 1).all()


def test_max_bars_plus_one():
    with pytest.raises(LimitExceeded, match="bars"):
        run_strategy("entry when close > 1", bars(L.MAX_BARS + 1))


# --- MAX_COST (ops x bars) --------------------------------------------------------------------

COST_PROGRAM = "entry when close > " + " + ".join(str(i) for i in range(62))  # 125 ops


def test_cost_program_has_125_ops():
    assert len(compile_strategy(COST_PROGRAM).ops) == 125


def test_max_cost_boundary():
    plan = compile_strategy(COST_PROGRAM)
    n = L.MAX_COST // len(plan.ops)
    assert n * len(plan.ops) == L.MAX_COST
    out = evaluate(plan, bars(n))
    assert len(out) == n


def test_max_cost_plus_one():
    plan = compile_strategy(COST_PROGRAM)
    n = L.MAX_COST // len(plan.ops) + 1
    with pytest.raises(LimitExceeded, match="too expensive"):
        evaluate(plan, bars(n))


def test_cost_is_checked_before_any_computation(monkeypatch):
    import src.strategy_lang.evaluator as ev

    def boom(*args, **kwargs):
        raise AssertionError("evaluated despite exceeding the cost bound")

    monkeypatch.setattr(ev, "_eval_op", boom)
    plan = compile_strategy(COST_PROGRAM)
    with pytest.raises(LimitExceeded):
        evaluate(plan, bars(L.MAX_COST // len(plan.ops) + 1))


def test_largest_program_on_largest_data_is_fast_enough():
    # Worst case allowed by the cost bound must finish well under 2 s.
    import time

    plan = compile_strategy(COST_PROGRAM)
    df = make_df(L.MAX_COST // len(plan.ops))
    t0 = time.perf_counter()
    evaluate(plan, df)
    assert time.perf_counter() - t0 < 2.0
