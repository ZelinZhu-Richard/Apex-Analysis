"""Deterministic synthetic OHLCV data and golden built-in strategy signals.

Run from the repository root:

    python tests/golden/generate_golden.py

It writes two files next to this script:

* ``ohlcv.csv``            - 3 seeds x 600 bars of synthetic OHLCV data
* ``builtin_signals.csv``  - ``get_strategy_signals`` output for every name in
                             ``BUILTIN_STRATEGIES`` on that data

The data is seeded (numpy PCG64) and contains flat stretches (high == low ==
close for 20-40 bars), overnight price gaps and missing calendar days, so that
0/0 divisions, ties and warm-up NaNs are exercised. The CSVs are the source of
truth for the tests; the generator only exists to make them reproducible.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent

SEEDS = (11, 23, 47)
N_BARS = 600
OHLCV_CSV = HERE / "ohlcv.csv"
SIGNALS_CSV = HERE / "builtin_signals.csv"


def make_ohlcv(seed: int, n: int = N_BARS) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    rets = rng.normal(0.0003, 0.017, n)
    # Overnight gaps: a handful of large jumps.
    gap_idx = np.sort(rng.choice(np.arange(60, n - 60), size=8, replace=False))
    rets[gap_idx] += rng.choice([-1.0, 1.0], size=gap_idx.size) * rng.uniform(0.04, 0.12, gap_idx.size)
    close = 100.0 * np.exp(np.cumsum(rets))

    open_ = np.empty(n)
    open_[0] = close[0]
    open_[1:] = close[:-1] * (1.0 + rng.normal(0.0, 0.004, n - 1))
    # On gap days the open jumps all the way to the new level.
    open_[gap_idx] = close[gap_idx] * (1.0 + rng.normal(0.0, 0.002, gap_idx.size))

    high = np.maximum(open_, close) * (1.0 + np.abs(rng.normal(0.0, 0.006, n)))
    low = np.minimum(open_, close) * (1.0 - np.abs(rng.normal(0.0, 0.006, n)))
    volume = rng.integers(200_000, 4_000_000, n).astype(float)
    spikes = rng.choice(n, size=15, replace=False)
    volume[spikes] *= rng.uniform(2.5, 6.0, spikes.size)

    # Flat stretches: price completely frozen (e.g. a halted / illiquid symbol).
    starts = (int(rng.integers(100, 160)), int(rng.integers(380, 440)))
    for start, length in zip(starts, (25, 40)):
        level = close[start - 1]
        close[start:start + length] = level
        open_[start:start + length] = level
        high[start:start + length] = level
        low[start:start + length] = level
        volume[start:start + length] = 100_000.0

    o = np.round(open_, 2)
    c = np.round(close, 2)
    h = np.maximum(np.round(high, 2), np.maximum(o, c))
    lo = np.minimum(np.round(low, 2), np.minimum(o, c))

    # Calendar gaps: business days with ~5% of days missing.
    all_days = pd.bdate_range("2019-01-01", periods=n + 40)
    keep = np.sort(rng.choice(all_days.size, size=n, replace=False))
    index = pd.DatetimeIndex(all_days[keep], name="Date")

    return pd.DataFrame(
        {"Open": o, "High": h, "Low": lo, "Close": c, "Volume": np.round(volume)},
        index=index,
    )


def load_ohlcv(path: Path = OHLCV_CSV) -> dict[int, pd.DataFrame]:
    """Load the committed OHLCV fixture, keyed by seed."""
    raw = pd.read_csv(path, parse_dates=["Date"])
    out = {}
    for seed, part in raw.groupby("seed", sort=True):
        df = part.drop(columns="seed").set_index("Date")
        df.index = pd.DatetimeIndex(df.index, name="Date")
        out[int(seed)] = df[["Open", "High", "Low", "Close", "Volume"]].astype(float)
    return out


def load_golden(path: Path = SIGNALS_CSV) -> dict[int, pd.DataFrame]:
    """Load the committed golden signals, keyed by seed (columns = strategy names)."""
    raw = pd.read_csv(path, parse_dates=["Date"])
    out = {}
    for seed, part in raw.groupby("seed", sort=True):
        df = part.drop(columns="seed").set_index("Date")
        df.index = pd.DatetimeIndex(df.index, name="Date")
        out[int(seed)] = df.astype("int64")
    return out


def main() -> None:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from src.strategies import BUILTIN_STRATEGIES, get_strategy_signals

    frames = [make_ohlcv(seed).reset_index().assign(seed=seed) for seed in SEEDS]
    ohlcv = pd.concat(frames, ignore_index=True)
    ohlcv = ohlcv[["seed", "Date", "Open", "High", "Low", "Close", "Volume"]]
    ohlcv.to_csv(OHLCV_CSV, index=False, date_format="%Y-%m-%d", lineterminator="\n")

    # Signals are computed from the re-loaded CSV so that the golden file is
    # exactly what the tests will reproduce.
    signal_frames = []
    for seed, df in load_ohlcv().items():
        sig = pd.DataFrame(index=df.index)
        for name in BUILTIN_STRATEGIES:
            sig[name] = get_strategy_signals(df, name).astype("int64")
        signal_frames.append(sig.reset_index().assign(seed=seed))

    signals = pd.concat(signal_frames, ignore_index=True)
    signals = signals[["seed", "Date", *BUILTIN_STRATEGIES]]
    signals.to_csv(SIGNALS_CSV, index=False, date_format="%Y-%m-%d", lineterminator="\n")
    print(f"wrote {len(ohlcv)} OHLCV rows and {len(signals)} x {len(BUILTIN_STRATEGIES)} signals")


if __name__ == "__main__":
    main()
