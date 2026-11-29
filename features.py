"""Causal technical indicators, candle geometry, and market-regime features."""

from __future__ import annotations

import numpy as np
import pandas as pd


EPS = 1e-9


def compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / (avg_loss + EPS)
    return 100.0 - (100.0 / (1.0 + rs))


def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    prev_close = df["Close"].shift(1)
    tr = pd.concat(
        [
            df["High"] - df["Low"],
            (df["High"] - prev_close).abs(),
            (df["Low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def add_base_features(df: pd.DataFrame, spy_df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Add strictly causal candle geometry and market-regime features to an OHLCV DataFrame."""
    out = df.copy()
    o, h, l, c, v = out["Open"], out["High"], out["Low"], out["Close"], out["Volume"]

    # Basic candle geometry (scale-invariant)
    rng = (h - l).clip(lower=EPS)
    body = c - o
    abs_body = body.abs()
    upper_shadow = h - np.maximum(o, c)
    lower_shadow = np.minimum(o, c) - l

    out["ret_1d"] = c.pct_change(1)
    out["ret_3d"] = c.pct_change(3)
    out["ret_5d"] = c.pct_change(5)
    out["ret_10d"] = c.pct_change(10)
    out["ret_20d"] = c.pct_change(20)
    out["ret_60d"] = c.pct_change(60)

    out["atr_14"] = compute_atr(out, 14)
    out["atr_pct"] = out["atr_14"] / (c + EPS)

    out["body_ratio"] = body / rng
    out["abs_body_ratio"] = abs_body / rng
    out["upper_shadow_ratio"] = upper_shadow / rng
    out["lower_shadow_ratio"] = lower_shadow / rng
    out["range_atr"] = rng / (out["atr_14"] + EPS)
    out["body_atr"] = body / (out["atr_14"] + EPS)
    out["close_pos"] = (c - l) / rng  # 0=at low, 1=at high
    out["gap_pct"] = (o - c.shift(1)) / (c.shift(1) + EPS)
    out["gap_atr"] = (o - c.shift(1)) / (out["atr_14"] + EPS)

    # Multi-bar lagged candle geometry (for 1-3 bar candlestick ML)
    for lag in [1, 2, 3]:
        out[f"body_ratio_lag{lag}"] = out["body_ratio"].shift(lag)
        out[f"abs_body_ratio_lag{lag}"] = out["abs_body_ratio"].shift(lag)
        out[f"upper_shadow_ratio_lag{lag}"] = out["upper_shadow_ratio"].shift(lag)
        out[f"lower_shadow_ratio_lag{lag}"] = out["lower_shadow_ratio"].shift(lag)
        out[f"range_atr_lag{lag}"] = out["range_atr"].shift(lag)
        out[f"body_atr_lag{lag}"] = out["body_atr"].shift(lag)
        out[f"close_pos_lag{lag}"] = out["close_pos"].shift(lag)
        out[f"ret_1d_lag{lag}"] = out["ret_1d"].shift(lag)

    # Inter-bar relative geometry (engulfing, harami, star, 3-soldiers cues)
    prev_o, prev_c, prev_h, prev_l = o.shift(1), c.shift(1), h.shift(1), l.shift(1)
    prev2_o, prev2_c = o.shift(2), c.shift(2)
    out["body_vs_prev_body"] = abs_body / (abs_body.shift(1) + EPS)
    out["open_vs_prev_close_atr"] = (o - prev_c) / (out["atr_14"] + EPS)
    out["close_vs_prev_open_atr"] = (c - prev_o) / (out["atr_14"] + EPS)
    out["high_vs_prev_high_atr"] = (h - prev_h) / (out["atr_14"] + EPS)
    out["low_vs_prev_low_atr"] = (l - prev_l) / (out["atr_14"] + EPS)
    out["close_vs_prev2_mid_atr"] = (c - 0.5 * (prev2_o + prev2_c)) / (out["atr_14"] + EPS)

    # Moving averages & trend regime
    for win in [10, 20, 50, 200]:
        sma = c.rolling(win, min_periods=win).mean()
        out[f"dist_sma{win}"] = (c - sma) / (sma + EPS)
    sma20 = c.rolling(20, min_periods=20).mean()
    sma50 = c.rolling(50, min_periods=50).mean()
    sma200 = c.rolling(200, min_periods=200).mean()
    out["sma20_vs_50"] = (sma20 - sma50) / (sma50 + EPS)
    out["sma50_vs_200"] = (sma50 - sma200) / (sma200 + EPS)
    out["sma20_slope_5"] = sma20.pct_change(5)

    # Momentum, Volatility & Volume
    out["rsi_14"] = compute_rsi(c, 14)
    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    macd_sig = macd.ewm(span=9, adjust=False).mean()
    out["macd_hist_pct"] = (macd - macd_sig) / (c + EPS)

    bb_std = c.rolling(20, min_periods=20).std()
    out["bb_pos"] = (c - sma20) / (2.0 * bb_std + EPS)
    out["bb_width"] = (4.0 * bb_std) / (sma20 + EPS)
    out["vol_20d"] = out["ret_1d"].rolling(20, min_periods=20).std() * np.sqrt(252)

    vol_ma20 = v.rolling(20, min_periods=20).mean()
    out["vol_ratio_20"] = v / (vol_ma20 + EPS)
    out["vol_ratio_5"] = v.rolling(5, min_periods=5).mean() / (vol_ma20 + EPS)

    # High/Low position within 20d and 60d range
    hi20 = h.rolling(20, min_periods=20).max()
    lo20 = l.rolling(20, min_periods=20).min()
    out["pos_in_20d"] = (c - lo20) / (hi20 - lo20 + EPS)
    hi60 = h.rolling(60, min_periods=60).max()
    lo60 = l.rolling(60, min_periods=60).min()
    out["pos_in_60d"] = (c - lo60) / (hi60 - lo60 + EPS)

    # Market regime context from SPY (if provided)
    if spy_df is not None:
        spy_close = spy_df["Close"].reindex(out.index).ffill()
        spy_sma50 = spy_close.rolling(50, min_periods=50).mean()
        spy_sma200 = spy_close.rolling(200, min_periods=200).mean()
        out["spy_ret_5d"] = spy_close.pct_change(5)
        out["spy_ret_20d"] = spy_close.pct_change(20)
        out["spy_above_sma200"] = (spy_close > spy_sma200).astype(float)
        out["spy_sma50_vs_200"] = (spy_sma50 - spy_sma200) / (spy_sma200 + EPS)
        out["rel_strength_20d"] = out["ret_20d"] - out["spy_ret_20d"]
    else:
        out["spy_ret_5d"] = 0.0
        out["spy_ret_20d"] = 0.0
        out["spy_above_sma200"] = 1.0
        out["spy_sma50_vs_200"] = 0.0
        out["rel_strength_20d"] = 0.0

    # Forward returns (ONLY for target labeling / backtesting — NEVER used as features!)
    out["fwd_ret_5d"] = c.shift(-5) / c - 1.0
    out["fwd_ret_10d"] = c.shift(-10) / c - 1.0
    out["fwd_ret_20d"] = c.shift(-20) / c - 1.0

    return out


SHORT_PATTERN_FEATURE_COLS = [
    "body_ratio", "abs_body_ratio", "upper_shadow_ratio", "lower_shadow_ratio",
    "range_atr", "body_atr", "close_pos", "gap_pct", "gap_atr",
    "body_ratio_lag1", "abs_body_ratio_lag1", "upper_shadow_ratio_lag1",
    "lower_shadow_ratio_lag1", "range_atr_lag1", "body_atr_lag1", "close_pos_lag1", "ret_1d_lag1",
    "body_ratio_lag2", "abs_body_ratio_lag2", "upper_shadow_ratio_lag2",
    "lower_shadow_ratio_lag2", "range_atr_lag2", "body_atr_lag2", "close_pos_lag2", "ret_1d_lag2",
    "body_ratio_lag3", "abs_body_ratio_lag3", "range_atr_lag3", "ret_1d_lag3",
    "body_vs_prev_body", "open_vs_prev_close_atr", "close_vs_prev_open_atr",
    "high_vs_prev_high_atr", "low_vs_prev_low_atr", "close_vs_prev2_mid_atr",
    "ret_1d", "ret_3d", "ret_5d", "ret_10d", "pos_in_20d",
]

REGIME_FEATURE_COLS = [
    "ret_5d", "ret_10d", "ret_20d", "ret_60d", "atr_pct",
    "dist_sma10", "dist_sma20", "dist_sma50", "dist_sma200",
    "sma20_vs_50", "sma50_vs_200", "sma20_slope_5",
    "rsi_14", "macd_hist_pct", "bb_pos", "bb_width", "vol_20d",
    "vol_ratio_20", "vol_ratio_5", "pos_in_20d", "pos_in_60d",
    "spy_ret_5d", "spy_ret_20d", "spy_above_sma200", "spy_sma50_vs_200",
    "rel_strength_20d",
]
