"""Shared helpers for strategy-language tests (deterministic data, audit hook)."""

from __future__ import annotations

import sys
from contextlib import contextmanager

import numpy as np
import pandas as pd

from tests.golden.generate_golden import load_ohlcv

_OHLCV = None


def golden_ohlcv() -> dict[int, pd.DataFrame]:
    global _OHLCV
    if _OHLCV is None:
        _OHLCV = load_ohlcv()
    return _OHLCV


def make_df(n: int, seed: int = 0) -> pd.DataFrame:
    """Seeded synthetic OHLCV with ``n`` bars (no network)."""
    rng = np.random.default_rng(seed)
    close = 50.0 + np.cumsum(rng.normal(0.0, 1.0, n))
    open_ = close + rng.normal(0.0, 0.5, n)
    high = np.maximum(open_, close) + np.abs(rng.normal(0.0, 0.5, n))
    low = np.minimum(open_, close) - np.abs(rng.normal(0.0, 0.5, n))
    volume = rng.integers(1_000, 100_000, n).astype(float)
    index = pd.date_range("2000-01-03", periods=n, freq="D")
    return pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume}, index=index
    )


# --- audit hook -----------------------------------------------------------
# sys.addaudithook hooks cannot be removed, so the hook is installed once and
# gated by a module-level flag that is only set while a strategy is evaluated.
FORBIDDEN_EVENTS = frozenset({"exec", "compile", "import", "os.system", "subprocess.Popen", "open"})
_ARMED = False
_INSTALLED = False
FIRED: list[str] = []


def _hook(event: str, args: tuple) -> None:
    if _ARMED and event in FORBIDDEN_EVENTS:
        FIRED.append(event)
        raise RuntimeError(f"forbidden audit event during strategy evaluation: {event}")


def install_audit_hook() -> None:
    global _INSTALLED
    if not _INSTALLED:
        sys.addaudithook(_hook)
        _INSTALLED = True


@contextmanager
def audit_armed():
    """Raise (and record) if a forbidden audit event fires inside the block."""
    global _ARMED
    install_audit_hook()
    _ARMED = True
    try:
        yield
    finally:
        _ARMED = False


def warm_up() -> None:
    """Run every function once so pandas' lazy imports happen before arming."""
    from src.strategy_lang import compile_strategy, evaluate, translate_pine

    program = (
        "let a = sma(close, 3) + ema(close, 3) - rsi(close, 3) * atr(3) / highest(high, 3)\n"
        "let b = lowest(low, 3) + shift(close, 1) + macd_line(close, 2, 4)\n"
        "let c = macd_signal(close, 2, 4, 3) + macd_hist(close, 2, 4, 3)\n"
        "let d = bbands_upper(close, 3, 2) + bbands_mid(close, 3, 2) + bbands_lower(close, 3, 2)\n"
        "entry when crossover(a, b) or not crossunder(c, d) and -volume != 1\n"
        "exit when a <= b or c >= d or a == d or open < 1 or high > 1"
    )
    evaluate(compile_strategy(program), make_df(50))
    compile_strategy(translate_pine("study('x')\nf = ta.sma(close, 3)\nlong = crossover(f, close)"))
