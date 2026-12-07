"""Golden tests: built-in strategies vs the committed signals and vs the language.

* ``get_strategy_signals`` for every built-in must equal
  ``tests/golden/builtin_signals.csv`` (generated from the extraction commit),
  which shows the move into src/strategies.py did not change behaviour.
* Every built-in that the language can express must produce identical signals
  when written in the language.
"""

import numpy as np
import pytest

from src.strategies import BUILTIN_STRATEGIES, get_strategy_signals
from src.strategy_lang import run_strategy
from tests.golden.generate_golden import SEEDS, load_golden, make_ohlcv
from tests.strategy_lang.helpers import golden_ohlcv

GOLDEN = load_golden()

SMA20_FALLBACK = "entry when close > sma(close, 20)\nexit when close < sma(close, 20)"

EQUIVALENTS = {
    "MA Crossover (20/50)": "let fast = sma(close, 20)\nlet slow = sma(close, 50)\nentry when fast > slow\nexit when fast < slow",
    "SMA 50/200 (Golden Cross)": "entry when sma(close, 50) > sma(close, 200)\nexit when sma(close, 50) < sma(close, 200)",
    "EMA Crossover (12/26)": "entry when ema(close, 12) > ema(close, 26)\nexit when ema(close, 12) < ema(close, 26)",
    "RSI Mean Reversion (30/70)": "entry when rsi(close, 14) < 30\nexit when rsi(close, 14) > 70",
    "RSI Trend Following (>50/<50)": "entry when rsi(close, 14) > 50\nexit when rsi(close, 14) < 50",
    "MACD Signal Crossover": (
        "let m = macd_line(close, 12, 26)\nlet s = macd_signal(close, 12, 26, 9)\n"
        "entry when m > s\nexit when m < s"
    ),
    "MACD Zero Cross": "entry when macd_line(close, 12, 26) > 0\nexit when macd_line(close, 12, 26) < 0",
    "Bollinger Bands Mean Reversion": (
        "entry when close < bbands_lower(close, 20, 2)\nexit when close > bbands_upper(close, 20, 2)"
    ),
    "Bollinger Bands Breakout": (
        "entry when close > bbands_upper(close, 20, 2)\nexit when close < bbands_lower(close, 20, 2)"
    ),
    "Stochastic Oscillator (20/80)": (
        "let lo = lowest(low, 14)\nlet hi = highest(high, 14)\n"
        "let k = 100 * ((close - lo) / (hi - lo))\nentry when k < 20\nexit when k > 80"
    ),
    "Williams %R": (
        "let lo = lowest(low, 14)\nlet hi = highest(high, 14)\n"
        "let r = -100 * ((hi - close) / (hi - lo))\nentry when r < -80\nexit when r > -20"
    ),
    "Momentum (ROC 10)": "let roc = close / shift(close, 10) - 1\nentry when roc > 0\nexit when roc < 0",
    "Price Channel Breakout (20d)": (
        "entry when close > shift(highest(high, 20), 1)\nexit when close < shift(lowest(low, 20), 1)"
    ),
    "Volume Spike Reversal": (
        "let spike = volume > (sma(volume, 20) * 2)\n"
        "entry when spike and close < shift(close, 1)\nexit when spike and close > shift(close, 1)"
    ),
    "Simple Mean Reversion (Price vs SMA20)": SMA20_FALLBACK,
    "Consecutive Up/Down Days": (
        "let d = close - shift(close, 1)\n"
        "entry when d < 0 and shift(d, 1) < 0 and shift(d, 2) < 0\n"
        "exit when d > 0 and shift(d, 1) > 0 and shift(d, 2) > 0"
    ),
    # These names are listed in the UI but not implemented by get_strategy_signals;
    # they fall through to the default close-vs-SMA20 rule, which the language expresses.
    "CCI Mean Reversion": SMA20_FALLBACK,
    "CCI Trend Following": SMA20_FALLBACK,
    "OBV Trend": SMA20_FALLBACK,
    "MFI Overbought/Oversold": SMA20_FALLBACK,
    "Inside Bar Breakout": SMA20_FALLBACK,
    "Three White Soldiers/Black Crows": SMA20_FALLBACK,
    "ATR Breakout": SMA20_FALLBACK,
}

REQUIRED = [
    "MA Crossover (20/50)", "SMA 50/200 (Golden Cross)", "EMA Crossover (12/26)",
    "RSI Mean Reversion (30/70)", "RSI Trend Following (>50/<50)", "MACD Signal Crossover",
    "MACD Zero Cross", "Bollinger Bands Mean Reversion", "Bollinger Bands Breakout",
]


def test_golden_file_covers_every_builtin_and_seed():
    assert sorted(GOLDEN) == sorted(SEEDS)
    for frame in GOLDEN.values():
        assert list(frame.columns) == list(BUILTIN_STRATEGIES)
        assert len(frame) == 600


def test_every_builtin_has_a_language_equivalent_entry():
    assert set(EQUIVALENTS) == set(BUILTIN_STRATEGIES)
    assert set(REQUIRED) <= set(EQUIVALENTS)


@pytest.mark.parametrize("name", BUILTIN_STRATEGIES)
@pytest.mark.parametrize("seed", SEEDS)
def test_extracted_builtin_matches_golden(name, seed):
    df = golden_ohlcv()[seed]
    out = get_strategy_signals(df, name)
    assert out.index.equals(GOLDEN[seed].index)
    assert np.array_equal(out.to_numpy(), GOLDEN[seed][name].to_numpy())


@pytest.mark.parametrize("name", list(EQUIVALENTS))
@pytest.mark.parametrize("seed", SEEDS)
def test_language_equivalent_matches_golden(name, seed):
    df = golden_ohlcv()[seed]
    out = run_strategy(EQUIVALENTS[name], df)
    assert out.index.equals(df.index)
    expected = GOLDEN[seed][name].to_numpy()
    assert np.array_equal(out.to_numpy(), expected), (
        f"{name} seed {seed}: {int((out.to_numpy() != expected).sum())} bars differ"
    )


def test_golden_data_has_flat_stretches_and_gaps():
    for df in golden_ohlcv().values():
        assert ((df["High"] == df["Low"]).astype(int).rolling(20).sum() == 20).any()
        assert (df.index.to_series().diff().dt.days > 3).any()
        assert ((df["Open"] / df["Close"].shift(1) - 1).abs() > 0.03).any()


def test_generator_is_deterministic():
    a, b = make_ohlcv(SEEDS[0]), make_ohlcv(SEEDS[0])
    assert a.equals(b)
