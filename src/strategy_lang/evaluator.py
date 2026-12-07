"""Iterative evaluator for compiled strategy plans.

Each :class:`~src.strategy_lang.compiler.Op` is evaluated once, in plan order
(which is topological), over pandas Series. There is no recursion and no
dynamic code: every operation maps to a fixed pandas/numpy call below.

Indicator formulas are copied from the built-in strategies in
``src/strategies.py`` (and ATR from ``src/technical_analysis.py``) so that
equivalent programs reproduce the built-in signals bit-for-bit.

Semantics:

* comparisons involving NaN are false (``!=`` included);
* arithmetic results that are not finite (division by zero, overflow) become
  NaN - never ``inf`` and never an exception;
* the output is 0 by default, 1 where any entry rule holds and -1 where any
  exit rule holds; exit wins when both hold.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from .compiler import Op, Plan
from .errors import DataError, LimitExceeded
from .limits import MAX_BARS, MAX_COST


def _finite(s: pd.Series) -> pd.Series:
    return s.where(np.isfinite(s))


def _rsi(series: pd.Series, period: int) -> pd.Series:
    # Same formula as calc_rsi in src/strategies.py.
    delta = series.diff()
    gain = (delta.where(delta > 0, 0)).rolling(period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(period).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))


def _ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def _macd_line(series: pd.Series, fast: int, slow: int) -> pd.Series:
    return _ema(series, fast) - _ema(series, slow)


def _macd_signal(series: pd.Series, fast: int, slow: int, signal: int) -> pd.Series:
    return _ema(_macd_line(series, fast, slow), signal)


def _bbands(series: pd.Series, n: int, k: float, which: str) -> pd.Series:
    ma = series.rolling(n).mean()
    if which == "mid":
        return ma
    std = series.rolling(n).std()
    if which == "upper":
        return ma + (std * k)
    return ma - (std * k)


def _atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int) -> pd.Series:
    # Same formula as the ATR in src/technical_analysis.calculate_volatility.
    close_shifted = close.shift()
    high_low = high - low
    high_close = (high - close_shifted).abs()
    low_close = (low - close_shifted).abs()
    true_range = np.maximum(high_low, np.maximum(high_close, low_close))
    return pd.Series(true_range, index=close.index).rolling(period, min_periods=1).mean()


def _ne(a: pd.Series, b: pd.Series) -> pd.Series:
    return (a != b) & a.notna() & b.notna()


_BINARY: dict[str, Callable[[pd.Series, pd.Series], pd.Series]] = {
    "add": lambda a, b: _finite(a + b),
    "sub": lambda a, b: _finite(a - b),
    "mul": lambda a, b: _finite(a * b),
    "div": lambda a, b: _finite(a / b),
    "lt": lambda a, b: a < b,
    "le": lambda a, b: a <= b,
    "gt": lambda a, b: a > b,
    "ge": lambda a, b: a >= b,
    "eq": lambda a, b: a == b,
    "ne": _ne,
    "and": lambda a, b: a & b,
    "or": lambda a, b: a | b,
    "crossover": lambda a, b: (a > b) & (a.shift(1) <= b.shift(1)),
    "crossunder": lambda a, b: (a < b) & (a.shift(1) >= b.shift(1)),
}


def check_data(plan: Plan, df: pd.DataFrame) -> None:
    """Validate the price data and the cost bound before any computation."""
    if not isinstance(df, pd.DataFrame):
        raise DataError("price data must be a DataFrame")
    n_bars = len(df)
    if n_bars > MAX_BARS:
        raise LimitExceeded(f"price data has {n_bars} bars; the maximum is {MAX_BARS}")
    cost = len(plan.ops) * n_bars
    if cost > MAX_COST:
        raise LimitExceeded(
            f"program is too expensive for this data: {len(plan.ops)} operations x {n_bars} bars "
            f"= {cost}; the maximum is {MAX_COST}"
        )
    for col in plan.fields:
        if col not in df.columns:
            raise DataError(f"price data has no '{col}' column")
        if not pd.api.types.is_numeric_dtype(df[col]) or pd.api.types.is_bool_dtype(df[col]):
            raise DataError(f"price data column '{col}' is not numeric")


def _eval_op(op: Op, values: list[pd.Series], df: pd.DataFrame) -> pd.Series:
    kind = op.kind
    args = [values[i] for i in op.args]
    p = op.params
    if kind == "field":
        return df[str(p[0])]
    if kind == "const":
        return pd.Series(float(p[0]), index=df.index, dtype="float64")
    if kind == "neg":
        return -args[0]
    if kind == "not":
        return ~args[0]
    if kind in _BINARY:
        return _BINARY[kind](args[0], args[1])
    if kind == "sma":
        return args[0].rolling(int(p[0])).mean()
    if kind == "ema":
        return _ema(args[0], int(p[0]))
    if kind == "rsi":
        return _rsi(args[0], int(p[0]))
    if kind == "highest":
        return args[0].rolling(int(p[0])).max()
    if kind == "lowest":
        return args[0].rolling(int(p[0])).min()
    if kind == "shift":
        return args[0].shift(int(p[0]))
    if kind == "atr":
        return _atr(args[0], args[1], args[2], int(p[0]))
    if kind == "macd_line":
        return _macd_line(args[0], int(p[0]), int(p[1]))
    if kind == "macd_signal":
        return _macd_signal(args[0], int(p[0]), int(p[1]), int(p[2]))
    if kind == "macd_hist":
        line = _macd_line(args[0], int(p[0]), int(p[1]))
        return line - _ema(line, int(p[2]))
    if kind in ("bbands_upper", "bbands_mid", "bbands_lower"):
        return _bbands(args[0], int(p[0]), float(p[1]), kind.split("_")[1])
    raise AssertionError(f"unknown op {kind}")


def compute_values(plan: Plan, df: pd.DataFrame) -> list[pd.Series]:
    """Evaluate every op of ``plan`` in order; ``result[i]`` is the value of op ``i``."""
    check_data(plan, df)
    values: list[pd.Series] = []
    with np.errstate(all="ignore"):
        for op in plan.ops:
            values.append(_eval_op(op, values, df))
    return values


def evaluate(plan: Plan, df: pd.DataFrame) -> pd.Series:
    """Evaluate ``plan`` on OHLCV data and return a Series of -1/0/1 signals."""
    values = compute_values(plan, df)

    signals = pd.Series(0, index=df.index)
    if plan.entries:
        entry = values[plan.entries[0]]
        for i in plan.entries[1:]:
            entry = entry | values[i]
        signals[entry] = 1
    if plan.exits:
        exit_ = values[plan.exits[0]]
        for i in plan.exits[1:]:
            exit_ = exit_ | values[i]
        signals[exit_] = -1
    return signals
