"""Operator, function and signal semantics of the strategy language.

Function values are compared bit-for-bit (check_exact) with reference pandas
formulas, which are the formulas used by the built-in strategies.
"""

import inspect
import sys

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_series_equal

from src.strategy_lang import DataError, compile_strategy, evaluate, run_strategy
from src.strategy_lang.evaluator import compute_values
from src.technical_analysis import calculate_volatility
from tests.strategy_lang.helpers import golden_ohlcv, make_df

DF = golden_ohlcv()[11]


def value_of(expr, df=DF):
    """Evaluate a numeric expression by wrapping it in a let and returning its op value."""
    plan = compile_strategy(f"let v = {expr}\nentry when v > 0")
    values = compute_values(plan, df)
    # The let is inlined; the entry compares op(v) with const 0 -> 'gt' op args[0] is v.
    gt = plan.ops[plan.entries[0]]
    return values[gt.args[0]]


def tri_of(expr, df=DF):
    plan = compile_strategy(f"entry when {expr}")
    return compute_values(plan, df)[plan.entries[0]]


def cond_of(expr, df=DF):
    """Bars where the condition is known to be true."""
    return tri_of(expr, df).value


def same(a, b):
    assert_series_equal(a, b, check_exact=True, check_names=False, check_dtype=False)


def rsi_ref(s, n):
    delta = s.diff()
    gain = (delta.where(delta > 0, 0)).rolling(n).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(n).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))


C, H, L, O, V = DF["Close"], DF["High"], DF["Low"], DF["Open"], DF["Volume"]


# --- fields and literals -------------------------------------------------------

@pytest.mark.parametrize("name,col", [("open", "Open"), ("high", "High"), ("low", "Low"),
                                      ("close", "Close"), ("volume", "Volume")])
def test_fields(name, col):
    same(value_of(name), DF[col])


def test_number_literal_is_broadcast():
    v = value_of("2.5")
    assert (v == 2.5).all() and v.index.equals(DF.index)


# --- arithmetic ------------------------------------------------------------------

@pytest.mark.parametrize(
    "expr,ref",
    [
        ("close + open", C + O),
        ("close - open", C - O),
        ("close * 2", C * 2),
        ("close / open", C / O),
        ("-close", -C),
        ("--close", C),
        ("(close + open) * 2", (C + O) * 2),
        ("close + open * 2", C + O * 2),
        ("close - 1 - 2", C - 1 - 2),
        ("close / 2 / 4", C / 2 / 4),
    ],
)
def test_arithmetic(expr, ref):
    same(value_of(expr), ref.astype(float))


def test_division_by_zero_is_nan_not_inf():
    for expr in ("close / 0", "close / (open - open)", "0 / 0", "-close / 0"):
        v = value_of(expr)
        assert v.isna().all(), expr
        assert not np.isinf(v).any()


def test_overflow_is_nan_not_inf():
    v = value_of("close * 1000000000 * 1000000000 * 1000000000 * 1000000000 * 1000000000 "
                 "* 1000000000 * 1000000000 * 1000000000 * 1000000000 * 1000000000 "
                 "* 1000000000 * 1000000000 * 1000000000 * 1000000000 * 1000000000 "
                 "* 1000000000 * 1000000000 * 1000000000 * 1000000000 * 1000000000 "
                 "* 1000000000 * 1000000000 * 1000000000 * 1000000000 * 1000000000 "
                 "* 1000000000 * 1000000000 * 1000000000 * 1000000000 * 1000000000 "
                 "* 1000000000 * 1000000000 * 1000000000 * 1000000000 * 1000000000")
    assert v.isna().all() and not np.isinf(v).any()


# --- comparisons and boolean logic ---------------------------------------------------

@pytest.mark.parametrize(
    "op,ref",
    [("<", C < O), ("<=", C <= O), (">", C > O), (">=", C >= O), ("==", C == O), ("!=", C != O)],
)
def test_comparisons(op, ref):
    same(cond_of(f"close {op} open"), ref)


def test_equality_with_ties():
    # Flat stretches in the fixture make close == open on many bars.
    eq = cond_of("close == open")
    assert eq.sum() > 20
    same(cond_of("close <= open"), (C < O) | eq)


def test_boolean_operators():
    a, b = C > O, V > V.median()
    same(cond_of("close > open and volume > " + repr(float(V.median()))), a & b)
    same(cond_of("close > open or volume > " + repr(float(V.median()))), a | b)
    same(cond_of("not close > open"), ~a)
    same(cond_of("not not close > open"), a)


def test_nan_comparisons_are_false_including_not_equal():
    df = make_df(30)
    df.loc[df.index[5:10], "Close"] = np.nan
    for op in ("<", "<=", ">", ">=", "==", "!="):
        c = cond_of(f"close {op} open", df)
        assert not c.iloc[5:10].any(), op
    # warm-up NaNs of an indicator also compare false
    c = cond_of("sma(close, 20) != 0", make_df(30))
    assert not c.iloc[:19].any() and c.iloc[19:].all()


def test_nan_comparisons_are_unknown():
    t = tri_of("sma(close, 20) > 0", make_df(30))
    assert not t.known.iloc[:19].any() and t.known.iloc[19:].all()
    assert not (t.value & ~t.known).any()


def test_not_of_unknown_is_unknown_not_true():
    # During warm-up the comparison is unknown, so its negation is unknown too.
    t = tri_of("not sma(close, 20) > 0", make_df(30))
    assert not t.value.iloc[:19].any() and not t.known.iloc[:19].any()
    assert t.known.iloc[19:].all()


def test_not_does_not_fire_during_warm_up():
    df = make_df(30)
    out = run_strategy("entry when not (close < sma(close, 5))", df)
    assert (out.iloc[:4] == 0).all()
    expected = (df["Close"] >= df["Close"].rolling(5).mean()).iloc[4:]
    assert (out.iloc[4:] == expected.astype(int)).all()
    out = run_strategy("exit when not (close != sma(close, 5))", df)
    assert (out.iloc[:4] == 0).all()


@pytest.mark.parametrize(
    "expr,value,known",
    [
        # warm-up bars: W = unknown (sma(close, 20) > 0), T = close > 0, F = close < 0
        ("sma(close, 20) > 0 and close > 0", False, False),  # unknown and true = unknown
        ("sma(close, 20) > 0 and close < 0", False, True),  # unknown and false = false
        ("sma(close, 20) > 0 or close > 0", True, True),  # unknown or true = true
        ("sma(close, 20) > 0 or close < 0", False, False),  # unknown or false = unknown
        ("not (sma(close, 20) > 0 and close < 0)", True, True),  # not false = true
        ("not (sma(close, 20) > 0 or close < 0)", False, False),  # not unknown = unknown
        ("crossover(close, sma(close, 20))", False, False),
    ],
)
def test_kleene_logic_during_warm_up(expr, value, known):
    df = make_df(30)
    df["Close"] = df["Close"].abs() + 1.0
    t = tri_of(expr, df)
    assert (t.value.iloc[:19] == value).all(), expr
    assert (t.known.iloc[:19] == known).all(), expr
    assert t.known.iloc[20:].all(), expr


# --- whitelisted functions (bit-for-bit) -----------------------------------------------

@pytest.mark.parametrize(
    "expr,ref",
    [
        ("sma(close, 20)", C.rolling(20).mean()),
        ("sma(close, 1)", C.rolling(1).mean()),
        ("ema(close, 12)", C.ewm(span=12, adjust=False).mean()),
        ("rsi(close, 14)", rsi_ref(C, 14)),
        ("rsi(close, 5)", rsi_ref(C, 5)),
        ("highest(high, 20)", H.rolling(20).max()),
        ("lowest(low, 20)", L.rolling(20).min()),
        ("shift(close, 3)", C.shift(3)),
        ("macd_line(close, 12, 26)", C.ewm(span=12, adjust=False).mean() - C.ewm(span=26, adjust=False).mean()),
        ("macd_signal(close, 12, 26, 9)",
         (C.ewm(span=12, adjust=False).mean() - C.ewm(span=26, adjust=False).mean()).ewm(span=9, adjust=False).mean()),
        ("macd_hist(close, 12, 26, 9)",
         (C.ewm(span=12, adjust=False).mean() - C.ewm(span=26, adjust=False).mean())
         - (C.ewm(span=12, adjust=False).mean() - C.ewm(span=26, adjust=False).mean()).ewm(span=9, adjust=False).mean()),
        ("bbands_upper(close, 20, 2)", C.rolling(20).mean() + (C.rolling(20).std() * 2)),
        ("bbands_mid(close, 20, 2)", C.rolling(20).mean()),
        ("bbands_lower(close, 20, 2)", C.rolling(20).mean() - (C.rolling(20).std() * 2)),
        ("bbands_upper(close, 10, 1.5)", C.rolling(10).mean() + (C.rolling(10).std() * 1.5)),
        ("sma(close - open, 5)", (C - O).rolling(5).mean()),
        ("ema(sma(close, 3), 4)", C.rolling(3).mean().ewm(span=4, adjust=False).mean()),
    ],
)
def test_functions_bit_for_bit(expr, ref):
    same(value_of(expr), ref)


def test_atr_matches_technical_analysis_module():
    ref = calculate_volatility(DF.copy(), period=14)["ATR"]
    same(value_of("atr(14)"), ref)


def test_rsi_flat_stretch_is_nan_and_compares_false():
    # 40-bar flat stretch: gain == loss == 0 -> 0/0 -> NaN, exactly like the built-in.
    r = value_of("rsi(close, 14)")
    ref = rsi_ref(C, 14)
    assert r.isna().sum() == ref.isna().sum() > 14


def test_crossover_and_crossunder():
    a, b = C.rolling(5).mean(), C.rolling(20).mean()
    up = (a > b) & (a.shift(1) <= b.shift(1))
    down = (a < b) & (a.shift(1) >= b.shift(1))
    same(cond_of("crossover(sma(close, 5), sma(close, 20))"), up)
    same(cond_of("crossunder(sma(close, 5), sma(close, 20))"), down)
    assert up.sum() > 3 and down.sum() > 3
    assert not (up & down).any()


def test_crossover_on_tiny_example():
    idx = pd.date_range("2020-01-01", periods=5)
    df = pd.DataFrame({"Open": [2, 2, 2, 2, 2], "High": 3, "Low": 0,
                       "Close": [1, 3, 3, 1, 3], "Volume": 1}, index=idx, dtype=float)
    assert cond_of("crossover(close, open)", df).tolist() == [False, True, False, False, True]
    assert cond_of("crossunder(close, open)", df).tolist() == [False, False, False, True, False]


# --- signal assembly ------------------------------------------------------------------

def tiny():
    idx = pd.date_range("2020-01-01", periods=6)
    return pd.DataFrame({"Open": 0.0, "High": 9.0, "Low": 0.0, "Volume": 1.0,
                         "Close": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]}, index=idx)


def test_default_is_zero_and_output_shape():
    df = tiny()
    out = run_strategy("entry when close > 100", df)
    assert isinstance(out, pd.Series)
    assert out.index.equals(df.index)
    assert out.dtype == np.int64
    assert (out == 0).all()


def test_entry_and_exit_values():
    out = run_strategy("entry when close >= 5\nexit when close <= 2", tiny())
    assert out.tolist() == [-1, -1, 0, 0, 1, 1]


def test_exit_overrides_entry():
    out = run_strategy("entry when close > 2\nexit when close > 4", tiny())
    assert out.tolist() == [0, 0, 1, 1, -1, -1]
    # Order of statements does not matter: exit still wins.
    out2 = run_strategy("exit when close > 4\nentry when close > 2", tiny())
    assert out2.tolist() == out.tolist()


def test_multiple_entry_rules_are_ored():
    out = run_strategy("entry when close == 1\nentry when close == 6\nexit when close == 3\nexit when close == 4", tiny())
    assert out.tolist() == [1, 0, -1, -1, 0, 1]


def test_exit_only_program():
    assert run_strategy("exit when close > 5", tiny()).tolist() == [0, 0, 0, 0, 0, -1]


def test_empty_data():
    df = tiny().iloc[:0]
    out = run_strategy("entry when close > 1", df)
    assert len(out) == 0


def test_integer_volume_column_is_accepted():
    df = tiny()
    df["Volume"] = np.arange(6, dtype="int64")
    assert run_strategy("entry when volume > 2", df).tolist() == [0, 0, 0, 1, 1, 1]


def test_missing_and_non_numeric_columns():
    df = tiny().drop(columns="Volume")
    with pytest.raises(DataError):
        run_strategy("entry when volume > 1", df)
    # Unused columns may be missing.
    assert len(run_strategy("entry when close > 1", df)) == 6
    df2 = tiny()
    df2["Close"] = df2["Close"].astype(str)
    with pytest.raises(DataError):
        run_strategy("entry when close > 1", df2)
    with pytest.raises(DataError):
        run_strategy("entry when close > 1", [1, 2, 3])  # type: ignore[arg-type]


# --- compilation structure ----------------------------------------------------------------

def test_identical_subexpressions_are_deduplicated():
    plan = compile_strategy("entry when sma(close, 20) > sma(close, 20) + 0\nexit when sma(close, 20) < 0")
    kinds = [op.kind for op in plan.ops]
    assert kinds.count("sma") == 1
    assert kinds.count("field") == 1
    assert kinds.count("const") == 1


def test_lets_are_inlined_and_plan_is_topological():
    plan = compile_strategy("let a = ema(close, 5)\nlet b = a - shift(a, 1)\nentry when b > 0 and a > 1")
    for i, op in enumerate(plan.ops):
        assert all(arg < i for arg in op.args)
    assert [op.kind for op in plan.ops].count("ema") == 1


def test_evaluation_does_not_recurse_over_expression_depth():
    # A 149-deep left-associative chain is evaluated with a recursion limit far
    # below its depth, proving the evaluator is iterative.
    source = "entry when close" + " + 1" * 148 + " > 0"
    plan = compile_strategy(source)
    df = make_df(20)
    depth = len(inspect.stack())
    old = sys.getrecursionlimit()
    sys.setrecursionlimit(depth + 120)
    try:
        out = evaluate(plan, df)
    finally:
        sys.setrecursionlimit(old)
    assert (out == 1).all()


def test_integer_fields_are_float64_and_do_not_wrap():
    df = tiny()
    df["Volume"] = np.full(6, 4_000_000_000, dtype="int64")
    v = value_of("volume * volume * volume", df)
    assert v.dtype == np.float64
    assert np.allclose(v, 6.4e28)
    # int64 arithmetic would wrap: (4e9)**3 mod 2**64 is not 6.4e28
    wrapped = (df["Volume"] * df["Volume"] * df["Volume"]).iloc[0]
    assert float(wrapped) != 6.4e28
    assert (run_strategy("entry when volume * volume * volume > 1e9", df) == 1).all()


def test_unsigned_fields_negate_correctly():
    df = tiny()
    df["Volume"] = np.arange(1, 7, dtype="uint64")
    assert (value_of("-volume", df) == -np.arange(1, 7)).all()
    assert (run_strategy("entry when -volume < 0", df) == 1).all()
