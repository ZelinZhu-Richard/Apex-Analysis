"""Restricted strategy language for user-defined backtests.

A small, non-Turing-complete expression language that replaces the old
"Custom Python Code" mode. User text is tokenized and parsed by hand-written
code, type-checked, compiled to a DAG of whitelisted pandas operations and
evaluated iteratively under fixed resource limits. No user text is ever passed
to ``exec``, ``eval``, ``compile`` or the import system.

Typical use::

    from src.strategy_lang import compile_strategy, evaluate, StrategyError

    plan = compile_strategy("entry when crossover(sma(close, 20), sma(close, 50))")
    signals = evaluate(plan, ohlcv_df)   # pd.Series of -1 / 0 / 1
"""

from __future__ import annotations

import pandas as pd

from . import limits
from .compiler import SIGNATURES, Plan, compile_program
from .errors import (
    DataError,
    LexError,
    LimitExceeded,
    ParseError,
    StrategyError,
    TypeError_,
    UnsupportedPine,
)
from .evaluator import evaluate
from .parser import parse
from .pine import translate_pine

# (title, source) pairs shown in the UI; every example must compile.
EXAMPLES = [
    ("Moving-average crossover",
     ("# Buy when the 20-day average crosses above the 50-day average,\n"
     "# sell when it crosses back below.\n"
     "let fast = sma(close, 20)\n"
     "let slow = sma(close, 50)\n"
     "entry when crossover(fast, slow)\n"
     "exit when crossunder(fast, slow)")),
    ("RSI mean reversion with trend filter",
     ("let r = rsi(close, 14)\n"
     "entry when r < 30 and close > sma(close, 200)\n"
     "exit when r > 70")),
    ("Bollinger breakout with ATR stop",
     ("let upper = bbands_upper(close, 20, 2)\n"
     "let stop = highest(close, 20) - 3 * atr(14)\n"
     "entry when close > upper and volume > 1.5 * sma(volume, 20)\n"
     "exit when close < stop or close < bbands_mid(close, 20, 2)")),
]


def compile_strategy(source: str) -> Plan:
    """Lex, parse, type-check and compile ``source``. Raises StrategyError."""
    return compile_program(parse(source))


def run_strategy(source: str, df: pd.DataFrame) -> pd.Series:
    """Compile ``source`` and evaluate it on ``df``. Raises StrategyError."""
    return evaluate(compile_strategy(source), df)


__all__ = [
    "EXAMPLES",
    "SIGNATURES",
    "DataError",
    "LexError",
    "LimitExceeded",
    "ParseError",
    "Plan",
    "StrategyError",
    "TypeError_",
    "UnsupportedPine",
    "compile_strategy",
    "evaluate",
    "limits",
    "parse",
    "run_strategy",
    "translate_pine",
]
