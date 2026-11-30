"""Instant Real-Time Ticker Analyzer for TradingView Screenshots + Grok Bot.

Supports ANY US stock/ETF and ANY timeframe (5m, 15m, 30m, 1h, 1d) — no swing option rules,
designed for fast BUY / SELL / WAIT decisions with exact Entry, Stop-Loss, TP1 (+1.5R), TP2 (+2.5R),
and a single high-res K-line diagnostic chart.

Usage:
    python analyze_ticker.py NVDA                     # Default 1d
    python analyze_ticker.py NVDA --interval 15m      # Intraday 15-minute bars
    python analyze_ticker.py TSLA --interval 1h       # Intraday 1-hour bars
    python analyze_ticker.py AAPL --interval 5m       # Intraday 5-minute bars
"""
from __future__ import annotations

import argparse
import json
import logging
import warnings
from datetime import datetime
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf

from config import CHART_PATTERNS, CHART_WINDOW, SHORT_TERM_PATTERNS
from features import REGIME_FEATURE_COLS, add_base_features, compute_atr
from patterns_chart import extract_window_features_and_label
from patterns_short import detect_short_term_patterns
from run_daily_bot import (
    BULL_SHORT_PATS,
    GOLDEN_CS_PAIRS,
    SHORT_ABBR,
    TRAP_CS_PAIRS,
    add_bot_figure_legend,
    compute_structural_sl,
    draw_short_term_markers,
    format_resonance_tag,
    score_ml_probs,
)
from visualize_all_patterns import (
    _draw_chart_overlay,
    _set_date_xticks,
    add_ma_columns,
    draw_candlesticks,
)

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

BOT_DIR = Path(__file__).resolve().parent
MODELS_DIR = BOT_DIR / "models"
OUTPUTS_DIR = BOT_DIR / "outputs"
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

# Yahoo Finance lookback periods guaranteed to give >= 180 bars for MA120 + 60-bar pattern
INTERVAL_PERIOD_MAP = {
    "5m": "5d",
    "15m": "30d",
    "30m": "60d",
    "1h": "120d",
    "60m": "120d",
    "1d": "2y",
}


def fetch_ohlcv(symbol: str, interval: str) -> pd.DataFrame:
    period = INTERVAL_PERIOD_MAP.get(interval, "2y")
    dl = yf.download(symbol, period=period, interval=interval, auto_adjust=True, progress=False)
    if dl is None or dl.empty:
        raise ValueError(f"No data returned from Yahoo Finance for {symbol} ({interval}).")
    if isinstance(dl.columns, pd.MultiIndex):
        dl.columns = dl.columns.get_level_values(0)
    cols = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in dl.columns]
    df = dl[cols].dropna(subset=["Open", "High", "Low", "Close"]).copy()
    if df.index.tz is not None:
        df.index = df.index.tz_convert("America/New_York").tz_localize(None)
    else:
        df.index = pd.to_datetime(df.index)
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="last")]
    df = df[(df["High"] >= df["Low"]) & (df["Close"] > 0) & (df["Open"] > 0)]
    if "Volume" not in df.columns:
        df["Volume"] = 0.0
    df["Volume"] = df["Volume"].fillna(0.0).astype(float)
    return df


def compute_short_sl(entry_px: float, atr: float, high_arr: np.ndarray, idx: int, is_chart: bool) -> float:
    lookback = 18 if is_chart else 5
    min_r, max_r = (0.025, 0.12) if is_chart else (0.01, 0.06)
    start = max(0, idx - lookback + 1)
    swing_hi = float(np.nanmax(high_arr[start : idx + 1]))
    raw_sl = swing_hi + 0.3 * atr
    risk_pct = float(np.clip((raw_sl - entry_px) / entry_px, min_r, max_r))
    return entry_px * (1.0 + risk_pct)


def analyze_single_ticker(symbol: str, interval: str = "1d", no_plot: bool = False) -> dict:
    symbol = symbol.upper().strip()
    interval = interval.lower().strip()
    if interval not in INTERVAL_PERIOD_MAP:
        raise ValueError(f"Unsupported interval '{interval}'. Choose from: {list(INTERVAL_PERIOD_MAP.keys())}")

    raw = fetch_ohlcv(symbol, interval)
    spy_raw = fetch_ohlcv("SPY", interval)
    if len(raw) < CHART_WINDOW + 10:
        raise ValueError(f"Insufficient bars for {symbol} ({interval}): got {len(raw)}, need >= {CHART_WINDOW + 10}.")

    feat_df = add_base_features(raw, spy_df=spy_raw)
    s_df = detect_short_term_patterns(feat_df)

    c = raw["Close"]
    last_close = float(c.iloc[-1])
    last_ts = raw.index[-1]
    ts_fmt = "%Y-%m-%d %H:%M ET" if interval != "1d" else "%Y-%m-%d"
    as_of_str = last_ts.strftime(ts_fmt)

    ma5 = float(c.rolling(5, min_periods=1).mean().iloc[-1])
    ma20 = float(c.rolling(20, min_periods=1).mean().iloc[-1])
    ma60 = float(c.rolling(60, min_periods=1).mean().iloc[-1])
    ma120 = float(c.rolling(120, min_periods=1).mean().iloc[-1])
    ma_reg = "bull_ma" if (ma20 > ma60 > ma120) else ("bear_ma" if (ma120 > ma60 > ma20) else "neutral_ma")
    atr14 = float(compute_atr(raw, 14).iloc[-1])
    if not (np.isfinite(atr14) and atr14 > 0):
        atr14 = last_close * 0.015

    # Short-term signals (today & last 5 bars)
    pat_cols = [f"pat_{p}" for p in BULL_SHORT_PATS if f"pat_{p}" in s_df.columns]
    tail_3 = s_df.iloc[-3:]
    tail_5 = s_df.iloc[-5:]
    n_short_3d = int((tail_3[pat_cols].sum(axis=0) > 0).sum()) if pat_cols else 0
    n_short_5d = int((tail_5[pat_cols].sum(axis=0) > 0).sum()) if pat_cols else 0
    tail_5_bull = tail_5[tail_5["short_bias"] == 1]
    tail_5_bear = tail_5[tail_5["short_bias"] == -1]
    recent_short_bull = str(tail_5_bull["short_pattern"].iloc[-1]) if not tail_5_bull.empty else "none"
    recent_short_bear = str(tail_5_bear["short_pattern"].iloc[-1]) if not tail_5_bear.empty else "none"
    short_today = str(s_df["short_pattern"].iloc[-1])
    short_bias_today = int(s_df["short_bias"].iloc[-1])

    # Chart pattern on latest 60 bars (plus scan last 5 bars if today is 'none' to show recent active setup)
    win = raw.iloc[-CHART_WINDOW:]
    c_feats, c_label = extract_window_features_and_label(
        win["High"].to_numpy(dtype=float),
        win["Low"].to_numpy(dtype=float),
        win["Close"].to_numpy(dtype=float),
        win["Volume"].to_numpy(dtype=float),
    )
    c_bias = CHART_PATTERNS.get(c_label, {}).get("bias", 0) if c_label != "none" else 0
    chart_age = 0
    if c_label == "none" and len(raw) >= CHART_WINDOW + 5:
        for lag in range(1, 6):
            w_lag = raw.iloc[-(CHART_WINDOW + lag) : -lag]
            f_lag, l_lag = extract_window_features_and_label(
                w_lag["High"].to_numpy(dtype=float),
                w_lag["Low"].to_numpy(dtype=float),
                w_lag["Close"].to_numpy(dtype=float),
                w_lag["Volume"].to_numpy(dtype=float),
            )
            if l_lag != "none":
                c_feats, c_label = f_lag, l_lag
                c_bias = CHART_PATTERNS.get(c_label, {}).get("bias", 0)
                chart_age = lag
                break

    # Load frozen ML models (B2 + A1)
    b2_chart_meta = joblib.load(MODELS_DIR / "sp500_chart_pattern_return_meta.joblib")
    a1_chart_meta = joblib.load(MODELS_DIR / "chart_pattern_return_meta.joblib")
    a1_short_meta = joblib.load(MODELS_DIR / "short_term_return_meta.joblib")

    ml_b2, ml_a1 = None, None
    res_tag = "-"
    if c_label != "none" and c_bias != 0:
        row = {**c_feats, **{k: float(feat_df[k].iloc[-1]) for k in REGIME_FEATURE_COLS if k in feat_df.columns}}
        row["chart_pattern"] = c_label
        row["chart_bias"] = c_bias
        rdf = pd.DataFrame([row])
        ml_b2 = float(score_ml_probs(rdf, b2_chart_meta, "chart_pattern", "chart_bias")[0])
        ml_a1 = float(score_ml_probs(rdf, a1_chart_meta, "chart_pattern", "chart_bias")[0])
        if c_bias == 1:
            is_cross = n_short_5d >= 1
            is_golden = (c_label, recent_short_bull) in GOLDEN_CS_PAIRS
            is_trap = (c_label, recent_short_bull) in TRAP_CS_PAIRS
            dual_ml = (ml_b2 >= 0.52) and (ml_a1 >= 0.52)
            res_tag = format_resonance_tag(is_golden, is_trap, is_cross, dual_ml, recent_short_bull, n_short_3d)
        else:
            res_tag = "BEAR-CROSS" if recent_short_bear != "none" else "BEAR-CHART"
    elif short_bias_today != 0:
        s_row = s_df.iloc[-1].to_dict()
        sdf = pd.DataFrame([s_row])
        ml_a1 = float(score_ml_probs(sdf, a1_short_meta, "short_pattern", "short_bias")[0])
        ml_b2 = ml_a1
        if short_bias_today == 1 and n_short_3d >= 2:
            res_tag = f"+{n_short_3d}S"

    # Decide BUY / SELL / WAIT verdict & exact SL / TP1 / TP2
    low_arr = raw["Low"].to_numpy(dtype=float)
    high_arr = raw["High"].to_numpy(dtype=float)
    last_idx = len(raw) - 1

    direction = "WAIT"
    verdict = "WAIT (No Clear Pattern Edge)"
    sl_px, tp1_px, tp2_px = None, None, None
    risk_pct = 0.0

    if c_bias == 1:
        is_trap = (c_label, recent_short_bull) in TRAP_CS_PAIRS
        avg_ml = 0.5 * (ml_b2 + ml_a1)
        if is_trap:
            direction = "WAIT"
            verdict = f"WAIT / CAUTION (False Resonance Trap: {c_label} + {recent_short_bull})"
        elif avg_ml >= 0.52 or (n_short_5d >= 1 and avg_ml >= 0.48):
            direction = "BUY"
            verdict = f"STRONG BUY ({res_tag})" if ("GOLDEN" in res_tag or "+CROSS" in res_tag) else "BUY (Bullish Chart Setup)"
        else:
            direction = "BUY"
            verdict = "WEAK BUY / WATCH (Low ML Confidence)"
        sl_px = compute_structural_sl(c_label, "chart_long", last_close, atr14, low_arr, last_idx)
        risk_r = max(last_close - sl_px, atr14)
        if interval != "1d":
            # Tighter intraday structural SL (max 3x ATR)
            sl_px = max(sl_px, last_close - 2.5 * atr14)
            risk_r = max(last_close - sl_px, atr14)
        tp1_px = last_close + 1.5 * risk_r
        tp2_px = last_close + 2.5 * risk_r
        risk_pct = (last_close - sl_px) / last_close * 100.0

    elif c_bias == -1:
        avg_ml = 0.5 * (ml_b2 + ml_a1)
        direction = "SELL"
        verdict = "STRONG SELL / SHORT (Bearish Breakdown)" if (ma_reg in ("bull_ma", "neutral_ma") or recent_short_bear != "none") else "SELL / SHORT (Bearish Chart)"
        sl_px = compute_short_sl(last_close, atr14, high_arr, last_idx, is_chart=True)
        if interval != "1d":
            sl_px = min(sl_px, last_close + 2.5 * atr14)
        risk_r = max(sl_px - last_close, atr14)
        tp1_px = max(0.01, last_close - 1.5 * risk_r)
        tp2_px = max(0.01, last_close - 2.5 * risk_r)
        risk_pct = (sl_px - last_close) / last_close * 100.0

    elif short_bias_today == 1:
        direction = "BUY"
        verdict = f"SHORT-TERM BUY ({short_today})" if (ml_a1 or 0) >= 0.48 else f"WEAK SHORT-TERM BUY ({short_today})"
        sl_px = compute_structural_sl(short_today, "short_long", last_close, atr14, low_arr, last_idx)
        if interval != "1d":
            sl_px = max(sl_px, last_close - 2.0 * atr14)
        risk_r = max(last_close - sl_px, atr14)
        tp1_px = last_close + 1.5 * risk_r
        tp2_px = last_close + 2.5 * risk_r
        risk_pct = (last_close - sl_px) / last_close * 100.0

    elif short_bias_today == -1:
        direction = "SELL"
        verdict = f"SHORT-TERM SELL ({short_today})"
        sl_px = compute_short_sl(last_close, atr14, high_arr, last_idx, is_chart=False)
        if interval != "1d":
            sl_px = min(sl_px, last_close + 2.0 * atr14)
        risk_r = max(sl_px - last_close, atr14)
        tp1_px = max(0.01, last_close - 1.5 * risk_r)
        tp2_px = max(0.01, last_close - 2.5 * risk_r)
        risk_pct = (sl_px - last_close) / last_close * 100.0

    else:
        # No active pattern -> still provide ATR reference levels around MA20
        sl_px = last_close - 2.0 * atr14
        tp1_px = last_close + 2.0 * atr14
        tp2_px = last_close + 3.5 * atr14
        risk_pct = (last_close - sl_px) / last_close * 100.0

    # Generate diagnostic K-line chart
    out_img = OUTPUTS_DIR / f"instant_{symbol}_{interval}.png"
    if not no_plot:
        df_ma = add_ma_columns(raw)
        ext_df = df_ma.iloc[-(CHART_WINDOW + 40) :]
        win_df = df_ma.iloc[-CHART_WINDOW:]
        x_off = len(ext_df) - len(win_df)

        fig, ax = plt.subplots(figsize=(10.5, 5.8))
        draw_candlesticks(ax, ext_df)
        if x_off > 0:
            ax.axvline(x_off, color="#9e9e9e", ls=":", lw=1.0, alpha=0.8, zorder=4)
        if c_label != "none":
            _draw_chart_overlay(ax, c_label, win_df, x_offset=x_off)
        draw_short_term_markers(ax, raw, spy_raw, len(ext_df), lookback_bars=30)

        if direction in ("BUY", "SELL"):
            ax.axhline(sl_px, xmin=0.55, xmax=0.99, color="#d32f2f", ls="--", lw=1.6, zorder=6)
            ax.axhline(tp1_px, xmin=0.55, xmax=0.99, color="#2e7d32", ls="--", lw=1.6, zorder=6)
            ax.axhline(tp2_px, xmin=0.55, xmax=0.99, color="#00695c", ls=":", lw=1.5, zorder=6)
            va_sl = "top" if direction == "BUY" else "bottom"
            va_tp = "bottom" if direction == "BUY" else "top"
            ax.text(len(ext_df) - 1, sl_px, f" SL {sl_px:.2f} (-{risk_pct:.1f}%)", color="#d32f2f", fontsize=8.2, fontweight="bold", va=va_sl, ha="right")
            ax.text(len(ext_df) - 1, tp1_px, f" TP1 (+1.5R) {tp1_px:.2f}", color="#2e7d32", fontsize=8.2, fontweight="bold", va=va_tp, ha="right")
            ax.text(len(ext_df) - 1, tp2_px, f" TP2 (+2.5R) {tp2_px:.2f}", color="#00695c", fontsize=8.2, fontweight="bold", va=va_tp, ha="right")

        ml_str = f"ML(B2/A1): {ml_b2*100:.1f}%/{ml_a1*100:.1f}%" if (ml_b2 is not None and ml_a1 is not None) else "ML: N/A"
        pat_str = f"{c_label.replace('_', ' ').title()}" + (f" (-{chart_age}b)" if chart_age > 0 else "") if c_label != "none" else f"Short: {short_today}"
        ax.set_title(
            f"{symbol} [{interval}] @ {last_close:.2f} ({as_of_str}) | {verdict}\n"
            f"Pattern: {pat_str} | MA: {ma_reg} | {ml_str} | Resonance: {res_tag}",
            fontsize=10.0,
            fontweight="bold",
        )
        fmt_dt = "%m-%d %H:%M" if interval != "1d" else "%y-%m-%d"
        _set_date_xticks(ax, ext_df.index, n_ticks=6, fmt=fmt_dt)
        add_bot_figure_legend(fig)
        plt.tight_layout(rect=[0, 0, 1, 0.935])
        plt.savefig(out_img, dpi=150, bbox_inches="tight")
        plt.close(fig)

    res = {
        "symbol": symbol,
        "interval": interval,
        "as_of": as_of_str,
        "close": round(last_close, 2),
        "direction": direction,
        "verdict": verdict,
        "ma_regime": ma_reg,
        "ma5": round(ma5, 2),
        "ma20": round(ma20, 2),
        "ma60": round(ma60, 2),
        "ma120": round(ma120, 2),
        "atr14": round(atr14, 2),
        "chart_pattern": c_label,
        "chart_age_bars": chart_age,
        "short_today": short_today,
        "recent_short_bull_5b": recent_short_bull,
        "recent_short_bear_5b": recent_short_bear,
        "resonance": res_tag,
        "ml_b2_pct": round(ml_b2 * 100.0, 1) if ml_b2 is not None else None,
        "ml_a1_pct": round(ml_a1 * 100.0, 1) if ml_a1 is not None else None,
        "entry_px": round(last_close, 2),
        "stop_loss": round(sl_px, 2),
        "risk_pct": round(risk_pct, 2),
        "target_1_1_5r": round(tp1_px, 2),
        "target_2_2_5r": round(tp2_px, 2),
        "trail_2_5_atr": round(2.5 * atr14, 2),
        "chart_path": str(out_img) if not no_plot else None,
        "note": "ML probabilities are calibrated on daily bars; on intraday intervals use as structural pattern reference." if interval != "1d" else "Daily ML calibrated.",
    }

    # Print crisp terminal summary for Grok Bot to relay directly
    lines = [
        "=" * 78,
        f" INSTANT SIGNAL: {symbol} [{interval}] | {as_of_str} | Price: ${last_close:.2f}",
        f" VERDICT  : {verdict}",
        f" PATTERN  : Chart={c_label} (age {chart_age}b) | Short={short_today} | 5-bar Bull/Bear={recent_short_bull}/{recent_short_bear}",
        f" RESONANCE: {res_tag} | MA Regime: {ma_reg} (MA20={ma20:.2f}, MA60={ma60:.2f}, MA120={ma120:.2f})",
        f" ML SCORE : B2={res['ml_b2_pct']}% | A1={res['ml_a1_pct']}% ({'Daily Calibrated' if interval == '1d' else 'Intraday Ref'})",
        "-" * 78,
        f" ENTRY    : ${last_close:.2f}",
        f" STOP LOSS: ${sl_px:.2f} (Risk: {risk_pct:.2f}%)",
        f" TARGET 1 : ${tp1_px:.2f} (+1.5R -> move SL to Breakeven & trail {2.5*atr14:.2f})",
        f" TARGET 2 : ${tp2_px:.2f} (+2.5R)",
        f" CHART    : {out_img}" if not no_plot else " CHART    : (skipped)",
        "=" * 78,
    ]
    print("\n".join(lines))
    (OUTPUTS_DIR / f"instant_{symbol}_{interval}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Instant Multi-Timeframe Ticker Analyzer (for TradingView Screenshots + Grok Bot)")
    parser.add_argument("tickers", nargs="+", help="One or more US stock/ETF tickers (e.g., NVDA TSLA QQQ)")
    parser.add_argument("--interval", "-i", default="1d", choices=list(INTERVAL_PERIOD_MAP.keys()), help="Candle interval (default: 1d; supports 5m, 15m, 30m, 1h, 1d)")
    parser.add_argument("--no-plot", action="store_true", help="Skip generating PNG diagnostic chart")
    args = parser.parse_args()

    for tk in args.tickers:
        try:
            analyze_single_ticker(tk, interval=args.interval, no_plot=args.no_plot)
        except Exception as exc:
            logger.error(f"Failed to analyze {tk} ({args.interval}): {exc}")


if __name__ == "__main__":
    main()
