"""Built-in backtesting strategies (moved verbatim from streamlit_app.py)."""

import pandas as pd

BUILTIN_STRATEGIES = [
    "MA Crossover (20/50)", "SMA 50/200 (Golden Cross)", "EMA Crossover (12/26)",
    "RSI Mean Reversion (30/70)", "RSI Trend Following (>50/<50)",
    "MACD Signal Crossover", "MACD Zero Cross",
    "Bollinger Bands Mean Reversion", "Bollinger Bands Breakout",
    "Stochastic Oscillator (20/80)", "Williams %R",
    "CCI Mean Reversion", "CCI Trend Following",
    "Momentum (ROC 10)", "Price Channel Breakout (20d)",
    "Volume Spike Reversal", "OBV Trend", "MFI Overbought/Oversold",
    "Simple Mean Reversion (Price vs SMA20)", "Consecutive Up/Down Days",
    "Inside Bar Breakout", "Three White Soldiers/Black Crows", "ATR Breakout"
]


def get_strategy_signals(df, name):
    signals = pd.Series(0, index=df.index)
    close = df['Close']
    high = df['High']
    low = df['Low']
    volume = df['Volume']
    
    # Helper for RSI
    def calc_rsi(series, period=14):
        delta = series.diff()
        gain = (delta.where(delta > 0, 0)).rolling(period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(period).mean()
        rs = gain / loss
        return 100 - (100 / (1 + rs))

    if name == "MA Crossover (20/50)":
        ma20 = close.rolling(20).mean()
        ma50 = close.rolling(50).mean()
        signals[ma20 > ma50] = 1
        signals[ma20 < ma50] = -1
        
    elif name == "SMA 50/200 (Golden Cross)":
        ma50 = close.rolling(50).mean()
        ma200 = close.rolling(200).mean()
        signals[ma50 > ma200] = 1
        signals[ma50 < ma200] = -1
        
    elif name == "EMA Crossover (12/26)":
        ema12 = close.ewm(span=12, adjust=False).mean()
        ema26 = close.ewm(span=26, adjust=False).mean()
        signals[ema12 > ema26] = 1
        signals[ema12 < ema26] = -1
        
    elif name == "RSI Mean Reversion (30/70)":
        rsi = calc_rsi(close)
        signals[rsi < 30] = 1
        signals[rsi > 70] = -1
        
    elif name == "RSI Trend Following (>50/<50)":
        rsi = calc_rsi(close)
        signals[rsi > 50] = 1
        signals[rsi < 50] = -1
        
    elif name == "MACD Signal Crossover":
        ema12 = close.ewm(span=12, adjust=False).mean()
        ema26 = close.ewm(span=26, adjust=False).mean()
        macd = ema12 - ema26
        signal = macd.ewm(span=9, adjust=False).mean()
        signals[macd > signal] = 1
        signals[macd < signal] = -1
        
    elif name == "MACD Zero Cross":
        ema12 = close.ewm(span=12, adjust=False).mean()
        ema26 = close.ewm(span=26, adjust=False).mean()
        macd = ema12 - ema26
        signals[macd > 0] = 1
        signals[macd < 0] = -1
        
    elif name == "Bollinger Bands Mean Reversion":
        ma20 = close.rolling(20).mean()
        std20 = close.rolling(20).std()
        upper = ma20 + (std20 * 2)
        lower = ma20 - (std20 * 2)
        signals[close < lower] = 1
        signals[close > upper] = -1
        
    elif name == "Bollinger Bands Breakout":
        ma20 = close.rolling(20).mean()
        std20 = close.rolling(20).std()
        upper = ma20 + (std20 * 2)
        lower = ma20 - (std20 * 2)
        signals[close > upper] = 1
        signals[close < lower] = -1
        
    elif name == "Stochastic Oscillator (20/80)":
        # Simple Fast Stochastic
        low14 = low.rolling(14).min()
        high14 = high.rolling(14).max()
        k = 100 * ((close - low14) / (high14 - low14))
        signals[k < 20] = 1
        signals[k > 80] = -1
        
    elif name == "Williams %R":
        low14 = low.rolling(14).min()
        high14 = high.rolling(14).max()
        r = -100 * ((high14 - close) / (high14 - low14))
        signals[r < -80] = 1
        signals[r > -20] = -1
        
    elif name == "Momentum (ROC 10)":
        roc = close.pct_change(10)
        signals[roc > 0] = 1
        signals[roc < 0] = -1
        
    elif name == "Price Channel Breakout (20d)":
        high20 = high.rolling(20).max().shift(1)
        low20 = low.rolling(20).min().shift(1)
        signals[close > high20] = 1
        signals[close < low20] = -1
        
    elif name == "Volume Spike Reversal":
        vol_ma = volume.rolling(20).mean()
        # Spike = 2x average volume
        spike = volume > (vol_ma * 2)
        # Contrarian: Sell on up spike, Buy on down spike
        signals[(spike) & (close < close.shift(1))] = 1
        signals[(spike) & (close > close.shift(1))] = -1
        
    elif name == "Simple Mean Reversion (Price vs SMA20)":
        sma20 = close.rolling(20).mean()
        signals[close > sma20] = 1
        signals[close < sma20] = -1
        
    elif name == "Consecutive Up/Down Days":
        # Buy after 3 down days, Sell after 3 up days
        diff = close.diff()
        down3 = (diff < 0) & (diff.shift(1) < 0) & (diff.shift(2) < 0)
        up3 = (diff > 0) & (diff.shift(1) > 0) & (diff.shift(2) > 0)
        signals[down3] = 1
        signals[up3] = -1
    
    # Default fallback
    else:
        sma20 = close.rolling(20).mean()
        signals[close > sma20] = 1
        signals[close < sma20] = -1
        
    return signals
