"""PineScript subset -> strategy language translation."""

import numpy as np
import pytest

from src.strategy_lang import (
    LimitExceeded,
    UnsupportedPine,
    compile_strategy,
    run_strategy,
    translate_pine,
)
from tests.strategy_lang.helpers import golden_ohlcv

DF = golden_ohlcv()[23]


def test_basic_crossover_script():
    out = translate_pine(
        "//@version=4\n"
        'study("My Strategy")\n'
        "fast = sma(close, 14)\n"
        "slow = sma(close, 28)\n"
        "long = crossover(fast, slow)\n"
        "short = crossunder(fast, slow)\n"
    )
    assert out.splitlines() == [
        "# translated from PineScript",
        "let fast = sma(close, 14)",
        "let slow = sma(close, 28)",
        "let long = crossover(fast, slow)",
        "entry when long",
        "let short = crossunder(fast, slow)",
        "exit when short",
    ]
    compile_strategy(out)


def test_translation_is_equivalent_to_hand_written_program():
    pine = "f = ta.ema(close, 12)\ns = ta.ema(close, 26)\nlong = crossover(f, s)\nshort = crossunder(f, s)"
    direct = "entry when crossover(ema(close, 12), ema(close, 26))\nexit when crossunder(ema(close, 12), ema(close, 26))"
    a = run_strategy(translate_pine(pine), DF)
    b = run_strategy(direct, DF)
    assert np.array_equal(a.to_numpy(), b.to_numpy())
    assert (a == 1).sum() > 0 and (a == -1).sum() > 0


@pytest.mark.parametrize(
    "header",
    [
        'study("x")',
        "study('x', overlay=true)",
        'strategy("My Strat", overlay=true, initial_capital=1000, default_qty_type=strategy.percent_of_equity)',
        'indicator("x", shorttitle="y")',
        "study()",
        'study("x") // trailing comment',
    ],
)
def test_supported_headers_are_dropped(header):
    out = translate_pine(f"{header}\nlong = close > open")
    assert out.splitlines()[1:] == ["let long = close > open", "entry when long"]


def test_comments_v5_prefix_rsi_and_boolean_logic():
    out = translate_pine(
        "// RSI with filter\n"
        "r = ta.rsi(close, 14)   // trailing\n"
        "longCondition = r < 30 and not (close < sma(close, 200))\n"
        "shortCondition = r > 70 or close < -1\n"
    )
    assert "let r = rsi(close, 14)" in out
    assert "let longCondition = r < 30 and not (close < sma(close, 200))" in out
    assert "entry when longCondition" in out
    assert "let shortCondition = r > 70 or close < -1" in out
    assert "exit when shortCondition" in out
    compile_strategy(out)


@pytest.mark.parametrize("name,rule", [("buy", "entry"), ("Long", "entry"), ("sell", "exit"), ("short_condition", "exit")])
def test_rule_name_aliases(name, rule):
    out = translate_pine(f"{name} = close > open")
    assert out.splitlines()[-1] == f"{rule} when {name}"


def test_dunder_names_are_inert_plain_names():
    # Names are only keys in the compiler's symbol table, never attribute lookups.
    out = translate_pine("__class__ = sma(close, 2)\nlong = close > __class__")
    assert out.splitlines()[1] == "let __class__ = sma(close, 2)"
    sig = run_strategy(out, DF)
    assert set(np.unique(sig.to_numpy())) <= {0, 1}


@pytest.mark.parametrize(
    "source,line,fragment",
    [
        ("plot(close)\nlong = close > 1", 1, "only comments"),
        ("fast = sma(close, 20)\nimport os\nlong = close > fast", 2, "only comments"),
        ("long = close > 1\nx = input(14)", 2, "function 'input'"),
        ("x = sma(close, 2)\nlong = close > y", 2, "unknown name 'y'"),
        ("x = 1\nx = 2\nlong = close > x", 2, "assigned twice"),
        ("long = close > open ? 1 : 0", 1, "ternary"),
        ("close = 1\nlong = close > 1", 1, "cannot be assigned"),
        ("x = sma(__import__('os').system('id'), 20)", 1, "string literals"),
        ("a = 1\nb = 2\nc = 3", 3, "no entry/exit"),
        ("long = close = open", 1, "'='"),
        ("long = let", 1, "not supported"),
        ("long = close > 1\n\u0441 = 1", 2, "U+0441"),
    ],
)
def test_unsupported_reports_line(source, line, fragment):
    with pytest.raises(UnsupportedPine) as exc:
        translate_pine(source)
    assert exc.value.line == line
    assert fragment in str(exc.value)


def test_unsupported_reports_column_inside_expression():
    with pytest.raises(UnsupportedPine) as exc:
        translate_pine("long = close > foo(1)")
    assert (exc.value.line, exc.value.column) == (1, 16)


def test_pine_source_length_limit():
    ok = "long = close > 1\n//" + "x" * (4000 - 19)
    assert len(ok) == 4000
    translate_pine(ok)
    with pytest.raises(LimitExceeded):
        translate_pine(ok + "x")


def test_non_text_input():
    with pytest.raises(UnsupportedPine):
        translate_pine(None)  # type: ignore[arg-type]


def test_output_never_contains_input_outside_tokens():
    # Whatever is accepted is rebuilt from validated tokens; comments are dropped.
    out = translate_pine("long = close > 1 // ; __import__('os')")
    assert "import" not in out and ";" not in out
