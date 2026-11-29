"""Daily Automated Bot Runner — Plan B+C Smart Hybrid (70% B2 Stock Core + 30% A1 Green-Light Option Satellite).

100% self-contained inside `deploy_bot/`. Safe to copy to any Windows/Linux/Mac machine.

Usage:
    python run_daily_bot.py                         # Default $5,000 capital, uses local cache if up-to-date
    python run_daily_bot.py --refresh               # Download latest SPY & S&P 500 daily bars from Yahoo Finance
    python run_daily_bot.py --capital 10000 --refresh
    python run_daily_bot.py --capital 5000 --no-plot
"""

from __future__ import annotations

import argparse
import json
import logging
import urllib.request
import warnings
from datetime import datetime, timedelta
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yfinance as yf
from scipy.stats import norm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import CHART_PATTERNS, CHART_WINDOW, SHORT_TERM_PATTERNS
from features import REGIME_FEATURE_COLS, add_base_features, compute_atr
from patterns_chart import extract_window_features_and_label, scan_chart_patterns_for_df
from patterns_short import detect_short_term_patterns
from visualize_all_patterns import (
    _draw_chart_overlay,
    _set_date_xticks,
    add_ma_columns,
    add_ma_figure_legend,
    draw_candlesticks,
)

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

BOT_DIR = Path(__file__).resolve().parent
MODELS_DIR = BOT_DIR / "models"
DATA_DIR = BOT_DIR / "data"
OUTPUTS_DIR = BOT_DIR / "outputs"
for d in (DATA_DIR, OUTPUTS_DIR):
    d.mkdir(parents=True, exist_ok=True)

RISK_FREE_RATE = 0.045
SINGLE_FEE = 0.65
SPREAD_FEE = 1.30
SINGLE_HALF_SPREAD = 0.010
SPREAD_HALF_SLIP = 0.0125

BULL_SHORT_PATS = [k for k, v in SHORT_TERM_PATTERNS.items() if v["bias"] == 1]

# Validated from 499-stock S&P 500 OOS Confluence Backtest (2024-2026)
GOLDEN_CS_PAIRS = {
    ("cup_and_handle", "bullish_marubozu"),
    ("cup_and_handle", "hammer"),
    ("bull_flag", "bullish_marubozu"),
    ("bull_flag", "three_white_soldiers"),
    ("bull_flag", "piercing_line"),
    ("bull_flag", "hammer"),
    ("inverse_head_and_shoulders", "three_white_soldiers"),
    ("falling_wedge", "piercing_line"),
    ("falling_wedge", "bullish_engulfing"),
    ("ascending_triangle", "bullish_harami"),
}

TRAP_CS_PAIRS = {
    ("triple_bottom", "three_white_soldiers"),
    ("triple_bottom", "inverted_hammer"),
    ("rounding_bottom", "bullish_harami"),
    ("rounding_bottom", "tweezer_bottom"),
    ("cup_and_handle", "morning_star"),
}


def format_resonance_tag(
    is_golden: bool,
    is_trap: bool,
    is_cross_5d: bool,
    dual_ml: bool,
    recent_short: str = "none",
    n_short_3d: int = 0,
) -> str:
    tags = []
    if is_trap:
        tags.append("!TRAP")
    elif is_golden:
        tags.append("GOLDEN*")
    elif is_cross_5d:
        tags.append(f"+CROSS({SHORT_ABBR.get(recent_short, recent_short[:4])})")
    if n_short_3d >= 2 and not is_golden and not is_trap:
        tags.append(f"+{n_short_3d}S")
    if dual_ml:
        tags.append("+2ML")
    return " ".join(tags) if tags else "-"


def bs_call_price(S: float, K: float, T: float, r: float, sigma: float) -> float:
    if T <= 1e-6:
        return max(S - K, 0.0)
    sigma = max(sigma, 0.05)
    sqrt_t = np.sqrt(T)
    d1 = (np.log(S / K) + (r + 0.5 * sigma * sigma) * T) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t
    return float(max(S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2), 1e-4))


def bs_put_price(S: float, K: float, T: float, r: float, sigma: float) -> float:
    if T <= 1e-6:
        return max(K - S, 0.0)
    sigma = max(sigma + 0.03, 0.08)
    sqrt_t = np.sqrt(T)
    d1 = (np.log(S / K) + (r + 0.5 * sigma * sigma) * T) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t
    return float(max(K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1), 1e-4))


def strike_for_target_delta(S: float, T: float, r: float, sigma: float, target_delta: float) -> float:
    sigma = max(sigma, 0.05)
    d1 = float(norm.ppf(np.clip(target_delta, 0.05, 0.95)))
    sqrt_t = np.sqrt(max(T, 1e-4))
    ln_s_k = d1 * sigma * sqrt_t - (r + 0.5 * sigma * sigma) * T
    return float(S / np.exp(ln_s_k))


def put_strike_for_delta(S: float, T: float, r: float, sigma: float, abs_delta: float) -> float:
    sigma = max(sigma + 0.03, 0.08)
    d1 = float(norm.ppf(np.clip(1.0 - abs_delta, 0.05, 0.95)))
    sqrt_t = np.sqrt(max(T, 1e-4))
    ln_s_k = d1 * sigma * sqrt_t - (r + 0.5 * sigma * sigma) * T
    return float(S / np.exp(ln_s_k))


def round_strike(px: float, strike: float) -> float:
    step = 5.0 if px >= 200 else (2.5 if px >= 100 else 1.0)
    return float(round(strike / step) * step)


def compute_structural_sl(pattern: str, leg: str, entry_px: float, atr: float, low_series: np.ndarray, idx: int) -> float:
    if leg == "short_long":
        lookback = 3
        min_r, max_r = 0.025, 0.08
    else:
        if pattern == "cup_and_handle":
            lookback = 12
        elif pattern == "bull_flag":
            lookback = 18
        elif pattern in ("ascending_triangle", "falling_wedge", "ascending_channel"):
            lookback = 15
        else:
            lookback = 25
        min_r, max_r = 0.04, 0.15
    start = max(0, idx - lookback + 1)
    swing_low = float(np.nanmin(low_series[start : idx + 1]))
    raw_sl = swing_low - 0.3 * atr
    risk_pct = float(np.clip((entry_px - raw_sl) / entry_px, min_r, max_r))
    return entry_px * (1.0 - risk_pct)


def score_ml_probs(events: pd.DataFrame, meta_bundle: dict, pattern_col: str, bias_col: str) -> np.ndarray:
    feat_cols = meta_bundle["feature_cols"]
    pat_dummies = pd.get_dummies(events[pattern_col], prefix="pat", dtype=float)
    X_mat = np.zeros((len(events), len(feat_cols)), dtype=float)
    for j, c in enumerate(feat_cols):
        if c in pat_dummies.columns:
            X_mat[:, j] = pat_dummies[c].to_numpy(dtype=float)
        elif c == bias_col:
            X_mat[:, j] = events[bias_col].to_numpy(dtype=float)
        elif c in events.columns:
            vals = events[c].to_numpy(dtype=float)
            X_mat[:, j] = np.where(np.isfinite(vals), vals, 0.0)
    return meta_bundle["model"].predict_proba(X_mat)[:, 1]


def fetch_sp500_tickers() -> list[str]:
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        html = resp.read().decode("utf-8")
    df = pd.read_html(html)[0]
    return sorted(list(set(str(s).strip().replace(".", "-") for s in df["Symbol"].tolist())))


def _download_single_etf(symbol: str, start_dt: str, end_dt: str) -> pd.DataFrame:
    dl = yf.download(symbol, start=start_dt, end=end_dt, interval="1d", auto_adjust=True, progress=False)
    if isinstance(dl.columns, pd.MultiIndex):
        dl.columns = dl.columns.get_level_values(0)
    df = dl[["Open", "High", "Low", "Close", "Volume"]].dropna().copy()
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df.to_csv(DATA_DIR / f"{symbol}.csv")
    return df


def refresh_market_data() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, pd.DataFrame]]:
    start_dt = (datetime.today() - timedelta(days=520)).strftime("%Y-%m-%d")
    end_dt = (datetime.today() + timedelta(days=1)).strftime("%Y-%m-%d")

    logger.info("Downloading latest SPY & QQQ daily data...")
    spy_raw = _download_single_etf("SPY", start_dt, end_dt)
    qqq_raw = _download_single_etf("QQQ", start_dt, end_dt)

    tickers = fetch_sp500_tickers()
    logger.info(f"Batch downloading {len(tickers)} S&P 500 tickers ({start_dt} to {end_dt})...")
    data: dict[str, pd.DataFrame] = {}
    for i in range(0, len(tickers), 100):
        chunk = tickers[i : i + 100]
        batch = yf.download(
            chunk, start=start_dt, end=end_dt, interval="1d",
            auto_adjust=True, group_by="ticker", progress=False, threads=True,
        )
        if batch is None or batch.empty:
            continue
        lvl0 = set(batch.columns.get_level_values(0)) if isinstance(batch.columns, pd.MultiIndex) else set()
        for t in chunk:
            try:
                sub = batch[t] if t in lvl0 else None
                if sub is None or sub.empty:
                    continue
                sub = sub.rename(columns={c: str(c).strip().title() for c in sub.columns})
                if not all(c in sub.columns for c in ["Open", "High", "Low", "Close"]):
                    continue
                cols = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in sub.columns]
                df = sub[cols].copy()
                df.index = pd.to_datetime(df.index).tz_localize(None)
                df = df.sort_index()
                df = df[~df.index.duplicated(keep="last")].dropna(subset=["Open", "High", "Low", "Close"])
                df = df[(df["High"] >= df["Low"]) & (df["Close"] > 0) & (df["Open"] > 0)]
                if "Volume" not in df.columns:
                    df["Volume"] = 0.0
                df["Volume"] = df["Volume"].fillna(0.0).astype(float)
                if len(df) >= 220:
                    data[t] = df
            except Exception:
                continue

    pd.to_pickle(data, DATA_DIR / "sp500_cache.pkl")
    logger.info(f"Cached {len(data)} S&P 500 tickers -> {DATA_DIR / 'sp500_cache.pkl'}")
    return spy_raw, qqq_raw, data


def load_market_data(refresh: bool = False) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, pd.DataFrame]]:
    spy_path = DATA_DIR / "SPY.csv"
    qqq_path = DATA_DIR / "QQQ.csv"
    sp_path = DATA_DIR / "sp500_cache.pkl"
    if refresh or not (spy_path.exists() and sp_path.exists()):
        return refresh_market_data()
    spy_raw = pd.read_csv(spy_path, index_col=0, parse_dates=True)
    if not qqq_path.exists():
        start_dt = (datetime.today() - timedelta(days=520)).strftime("%Y-%m-%d")
        end_dt = (datetime.today() + timedelta(days=1)).strftime("%Y-%m-%d")
        qqq_raw = _download_single_etf("QQQ", start_dt, end_dt)
    else:
        qqq_raw = pd.read_csv(qqq_path, index_col=0, parse_dates=True)
    sp500_data = pd.read_pickle(sp_path)
    return spy_raw, qqq_raw, sp500_data


def analyze_index_setup(symbol: str, df: pd.DataFrame, spy_ref: pd.DataFrame) -> dict:
    """Detect latest chart setup (plus last 10d recent trigger), 5d short setup, and MA regime for SPY/QQQ."""
    feat = add_base_features(df, spy_df=spy_ref)
    s_df = detect_short_term_patterns(feat)
    c = df["Close"]
    ma20 = float(c.rolling(20).mean().iloc[-1])
    ma60 = float(c.rolling(60).mean().iloc[-1])
    ma120 = float(c.rolling(120).mean().iloc[-1])
    ma_reg = "bull_ma" if (ma20 > ma60 > ma120) else ("bear_ma" if (ma120 > ma60 > ma20) else "neutral_ma")

    # Latest 60d chart pattern + scan last 15 days to see recent bear/bull trigger
    c_scan = scan_chart_patterns_for_df(feat, ticker=symbol, stride=1, min_history=max(200, len(feat) - 15))
    latest_chart = str(c_scan["chart_pattern"].iloc[-1]) if not c_scan.empty else "none"
    non_none_c = c_scan[c_scan["chart_pattern"] != "none"]
    recent_chart = (
        f"{non_none_c.iloc[-1]['chart_pattern']} ({pd.Timestamp(non_none_c.iloc[-1]['date']).strftime('%m-%d')})"
        if not non_none_c.empty
        else "none"
    )
    overlay_pat = latest_chart if latest_chart != "none" else (str(non_none_c.iloc[-1]["chart_pattern"]) if not non_none_c.empty else "none")

    recent_s = s_df.iloc[-5:]
    non_none_s = recent_s[recent_s["short_pattern"] != "none"]
    recent_short = (
        f"{non_none_s.iloc[-1]['short_pattern']} ({non_none_s.index[-1].strftime('%m-%d')})"
        if not non_none_s.empty
        else "none"
    )

    ret_1d = float(c.pct_change().iloc[-1]) * 100.0
    ret_20d = float(c.pct_change(20).iloc[-1]) * 100.0
    return {
        "symbol": symbol,
        "date": df.index[-1].strftime("%Y-%m-%d"),
        "close": round(float(c.iloc[-1]), 2),
        "ret_1d_pct": round(ret_1d, 2),
        "ret_20d_pct": round(ret_20d, 2),
        "ma_regime": ma_reg,
        "chart_today": latest_chart,
        "chart_recent_15d": recent_chart,
        "short_recent_5d": recent_short,
        "overlay_pattern": overlay_pat,
    }


SHORT_ABBR = {
    "hammer": "Ham",
    "inverted_hammer": "InvH",
    "shooting_star": "Star",
    "hanging_man": "Hang",
    "doji": "Doji",
    "bullish_marubozu": "Maru",
    "bullish_engulfing": "Eng+",
    "bearish_engulfing": "Eng-",
    "bullish_harami": "Har+",
    "bearish_harami": "Har-",
    "piercing_line": "Prc+",
    "dark_cloud_cover": "Dark-",
    "tweezer_bottom": "Twz+",
    "tweezer_top": "Twz-",
    "morning_star": "MStar",
    "evening_star": "EStar",
    "three_white_soldiers": "3WS",
    "three_black_crows": "3BC",
}


def draw_short_term_markers(ax, raw_full: pd.DataFrame, spy_ref: pd.DataFrame, ext_len: int, lookback_bars: int = 30) -> None:
    """Plot green ▲ (bullish) and red ▼ (bearish) short-term candlestick markers on the right `lookback_bars`."""
    feat = add_base_features(raw_full, spy_df=spy_ref)
    s_df = detect_short_term_patterns(feat).iloc[-ext_len:]
    start_x = max(0, len(s_df) - lookback_bars)
    sub = s_df.iloc[start_x:]

    h_arr = s_df["High"].to_numpy(dtype=float)
    l_arr = s_df["Low"].to_numpy(dtype=float)
    y_span = max(float(np.nanmax(h_arr) - np.nanmin(l_arr)), 1e-6)
    pad = 0.025 * y_span

    bull_pts, bear_pts = [], []
    for k in range(len(sub)):
        pat = str(sub["short_pattern"].iloc[k])
        bias = int(sub["short_bias"].iloc[k])
        if pat == "none" or bias == 0:
            continue
        xi = start_x + k
        if bias > 0:
            bull_pts.append((xi, float(l_arr[xi]) - pad, SHORT_ABBR.get(pat, pat[:4])))
        else:
            bear_pts.append((xi, float(h_arr[xi]) + pad, SHORT_ABBR.get(pat, pat[:4])))

    if bull_pts:
        ax.scatter([p[0] for p in bull_pts], [p[1] for p in bull_pts], marker="^", color="#00c853", edgecolor="#1b5e20", s=34, lw=0.6, zorder=7)
        # Label up to 3 most recent bullish signals (spaced by >= 4 bars to avoid overlap)
        labeled_x: list[int] = []
        for xi, yi, lbl in reversed(bull_pts):
            if len(labeled_x) >= 3:
                break
            if any(abs(xi - px) < 4 for px in labeled_x):
                continue
            ax.annotate(lbl, (xi, yi), textcoords="offset points", xytext=(0, -9), ha="center", va="top", fontsize=6.8, fontweight="bold", color="#1b5e20", zorder=8)
            labeled_x.append(xi)

    if bear_pts:
        ax.scatter([p[0] for p in bear_pts], [p[1] for p in bear_pts], marker="v", color="#ff1744", edgecolor="#b71c1c", s=34, lw=0.6, zorder=7)
        labeled_x = []
        for xi, yi, lbl in reversed(bear_pts):
            if len(labeled_x) >= 3:
                break
            if any(abs(xi - px) < 4 for px in labeled_x):
                continue
            ax.annotate(lbl, (xi, yi), textcoords="offset points", xytext=(0, 5), ha="center", va="bottom", fontsize=6.8, fontweight="bold", color="#b71c1c", zorder=8)
            labeled_x.append(xi)


def add_bot_figure_legend(fig) -> None:
    """MA5/20/60/120 + Bull/Bear Ribbons + Short-Term ▲/▼ markers legend."""
    from visualize_all_patterns import MA_SPECS
    import matplotlib.patches as mpatches

    handles = [plt.Line2D([0], [0], color=col, lw=lw + 0.6, label=name) for name, _, col, lw in MA_SPECS]
    handles.append(mpatches.Patch(facecolor="#26a69a", edgecolor="none", alpha=0.28, label="Bull Ribbon"))
    handles.append(mpatches.Patch(facecolor="#ef5350", edgecolor="none", alpha=0.28, label="Bear Ribbon"))
    handles.append(plt.Line2D([0], [0], marker="^", color="w", markerfacecolor="#00c853", markeredgecolor="#1b5e20", markersize=7, label="Short Bull"))
    handles.append(plt.Line2D([0], [0], marker="v", color="w", markerfacecolor="#ff1744", markeredgecolor="#b71c1c", markersize=7, label="Short Bear"))
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=True, fontsize=8.3, bbox_to_anchor=(0.5, 0.992))


def plot_spy_qqq(spy_raw: pd.DataFrame, qqq_raw: pd.DataFrame, spy_info: dict, qqq_info: dict, gate_info: dict, out_path: Path) -> None:
    """Plot side-by-side 100-day SPY & QQQ K-line charts with MA ribbons, chart overlay, and short-term ▲/▼ signals."""
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.4))
    for ax, raw, info in [(axes[0], spy_raw, spy_info), (axes[1], qqq_raw, qqq_info)]:
        df_ma = add_ma_columns(raw)
        ext_df = df_ma.iloc[-(CHART_WINDOW + 40):]
        win_df = df_ma.iloc[-CHART_WINDOW:]
        x_off = len(ext_df) - len(win_df)

        draw_candlesticks(ax, ext_df)
        if x_off > 0:
            ax.axvline(x_off, color="#9e9e9e", ls=":", lw=1.0, alpha=0.8, zorder=4)
        if info["overlay_pattern"] != "none":
            _draw_chart_overlay(ax, info["overlay_pattern"], win_df, x_offset=x_off)
        draw_short_term_markers(ax, raw, spy_raw, len(ext_df), lookback_bars=30)

        ax.set_title(
            f"{info['symbol']} (${info['close']:.2f}, 1d: {info['ret_1d_pct']:+.2f}%, 20d: {info['ret_20d_pct']:+.1f}%) [{info['ma_regime']}]\n"
            f"Chart(15d): {info['chart_recent_15d']} | Short(5d): {info['short_recent_5d']}",
            fontsize=9.5,
            fontweight="bold",
        )
        _set_date_xticks(ax, ext_df.index, n_ticks=6, fmt="%y-%m")

    ma60_lbl = "SPY>MA60" if gate_info.get("spy_above_ma60", True) else "SPY<MA60"
    fig.suptitle(
        f"Market Overview: SPY & QQQ ({gate_info['as_of_date']}) | SPY Gate: [{gate_info['status']}] ({ma60_lbl}, {gate_info['chart_bear_days_left']}d pat cooldown)",
        fontsize=12.0,
        fontweight="bold",
        y=1.04,
    )
    add_bot_figure_legend(fig)
    plt.tight_layout(rect=[0, 0, 1, 0.935])
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def check_spy_gate(spy_raw: pd.DataFrame) -> dict:
    """Compute dual SPY Gate: Macro Trend (SPY > MA60) + Chart Bear (10d) + Short Bear (5d)."""
    feat = add_base_features(spy_raw, spy_df=spy_raw)
    s_df = detect_short_term_patterns(feat)
    c_df = scan_chart_patterns_for_df(feat, ticker="SPY", stride=1, min_history=max(200, len(feat) - 40))
    c_df["date"] = pd.to_datetime(c_df["date"])
    c_df = c_df.set_index("date")

    tail_idx = spy_raw.index[-30:]
    s_bear_arr = (s_df["short_bias"].reindex(tail_idx).fillna(0) == -1).to_numpy()
    c_bear_arr = (c_df["chart_bias"].reindex(tail_idx).fillna(0) == -1).to_numpy()

    rem_s, rem_c = 0, 0
    for i in range(len(tail_idx)):
        if s_bear_arr[i]:
            rem_s = 5
        if c_bear_arr[i]:
            rem_c = 10
        if i < len(tail_idx) - 1:
            rem_s = max(0, rem_s - 1)
            rem_c = max(0, rem_c - 1)

    spy_close = float(spy_raw["Close"].iloc[-1])
    spy_ma60 = float(spy_raw["Close"].rolling(60).mean().iloc[-1])
    above_ma60 = spy_close > spy_ma60

    reasons = []
    if not above_ma60:
        reasons.append(f"SPY ({spy_close:.2f}) < MA60 ({spy_ma60:.2f})")
    if rem_c > 0:
        reasons.append(f"Chart Bear Cooldown ({rem_c}d left)")

    if reasons:
        status = "RED"
        advice = f"SPY RED GATE [{', '.join(reasons)}] -> PAUSE Option Satellite; B2 Stock Core still active."
    elif rem_s > 0:
        status = "YELLOW"
        advice = f"SPY > MA60 ({spy_ma60:.2f}) but Short-Term Bear ({rem_s}d left) -> Chart Options OK, pause Short-Term fillers."
    else:
        status = "GREEN"
        advice = f"SPY > MA60 ({spy_ma60:.2f}) & No Bear Cooldown -> Risk-On! Clear for Stock Core & Option Satellite (prefer GOLDEN*/+CROSS)."

    return {
        "as_of_date": spy_raw.index[-1].strftime("%Y-%m-%d"),
        "spy_close": round(spy_close, 2),
        "spy_ma60": round(spy_ma60, 2),
        "spy_above_ma60": bool(above_ma60),
        "status": status,
        "chart_bear_days_left": int(rem_c),
        "short_bear_days_left": int(rem_s),
        "advice": advice,
    }


def plot_candidates(df_picks: pd.DataFrame, raw_store: dict[str, pd.DataFrame], spy_ref: pd.DataFrame, title: str, out_path: Path, is_option: bool, is_put: bool = False) -> None:
    if df_picks.empty:
        return
    sub = df_picks.head(6)
    n = len(sub)
    ncols = min(3, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.8 * ncols, 4.6 * nrows))
    axes = np.array(axes).reshape(-1)

    for ax, (_, r) in zip(axes, sub.iterrows()):
        tk = r["ticker"]
        raw = add_ma_columns(raw_store[tk])
        ext_df = raw.iloc[-(CHART_WINDOW + 40):]
        win_df = raw.iloc[-CHART_WINDOW:]
        x_off = len(ext_df) - len(win_df)

        draw_candlesticks(ax, ext_df)
        if x_off > 0:
            ax.axvline(x_off, color="#9e9e9e", ls=":", lw=1.0, alpha=0.8, zorder=4)
        _draw_chart_overlay(ax, r["chart_pattern"], win_df, x_offset=x_off)
        draw_short_term_markers(ax, raw_store[tk], spy_ref, len(ext_df), lookback_bars=25)

        if is_put:
            ax.axhline(float(r["sl_px"]), xmin=0.55, xmax=0.98, color="#d32f2f", ls="--", lw=1.5, zorder=6)
            ax.axhline(float(r["target_px"]), xmin=0.55, xmax=0.98, color="#2e7d32", ls="--", lw=1.5, zorder=6)
            ax.text(len(ext_df) - 1, float(r["sl_px"]), f" SL {r['sl_px']:.1f}", color="#d32f2f", fontsize=7.5, fontweight="bold", va="bottom", ha="right")
            ax.text(len(ext_df) - 1, float(r["target_px"]), f" TP {r['target_px']:.1f}", color="#2e7d32", fontsize=7.5, fontweight="bold", va="top", ha="right")
            sub_line = f"ML(A1): {r['ml_prob']*100:.1f}% | {r['opt_action']} (~USD {r['opt_cost_1c']:.0f}/c)"
        else:
            ax.axhline(float(r["sl_px"]), xmin=0.55, xmax=0.98, color="#d32f2f", ls="--", lw=1.5, zorder=6)
            ax.axhline(float(r["runner_1_5r"]), xmin=0.55, xmax=0.98, color="#2e7d32", ls="--", lw=1.5, zorder=6)
            ax.text(len(ext_df) - 1, float(r["sl_px"]), f" SL {r['sl_px']:.1f}", color="#d32f2f", fontsize=7.5, fontweight="bold", va="top", ha="right")
            ax.text(len(ext_df) - 1, float(r["runner_1_5r"]), f" +1.5R {r['runner_1_5r']:.1f}", color="#2e7d32", fontsize=7.5, fontweight="bold", va="bottom", ha="right")

            res_str = f" | {r['res_tag']}" if str(r.get("res_tag", "-")) != "-" else ""
            if is_option:
                sub_line = f"ML(A1): {r['ml_prob']*100:.1f}% | {r['opt_action']} (~USD {r['opt_cost_1c']:.0f}/c){res_str}"
            else:
                sub_line = f"ML(B2): {r['ml_prob']*100:.1f}% | Core: USD {r['stock_alloc']:.0f} | Trail 2.5x ATR{res_str}"

        ax.set_title(
            f"#{int(r.name)+1} {tk} ({r['close']:.1f}) | {r['chart_pattern'].replace('_', ' ').title()} [{r['ma_regime']}]\n{sub_line}",
            fontsize=8.8,
            fontweight="bold",
        )
        _set_date_xticks(ax, ext_df.index, n_ticks=5, fmt="%y-%m")

    for ax in axes[n:]:
        ax.axis("off")

    fig.suptitle(title, fontsize=12.5, fontweight="bold", y=1.03)
    add_bot_figure_legend(fig)
    plt.tight_layout(rect=[0, 0, 1, 0.955])
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Final Daily S&P 500 Bot: 85% B2 Stock Core + 15% Profit-Pool Options (CrossTF Calls / SPY-RED Bear Put Spreads)")
    parser.add_argument("--capital", type=float, default=5000.0, help="Total account capital in USD (default: 5000)")
    parser.add_argument("--core-weight", type=float, default=0.85, help="Stock Core weight (default: 0.85 = 85%% Core / 15%% Option Profit Pool)")
    parser.add_argument("--core-slots", type=int, default=5, help="Number of stock slots in Stock Core (default: 5)")
    parser.add_argument("--opt-slots", type=int, default=2, help="Number of option slots in Option Profit Pool (default: 2)")
    parser.add_argument("--dte", type=int, default=60, help="Target Call option DTE in calendar days (default: 60)")
    parser.add_argument("--put-dte", type=int, default=45, help="Target Bear Put Spread DTE in calendar days (default: 45)")
    parser.add_argument("--refresh", action="store_true", help="Force download latest daily bars from Yahoo Finance")
    parser.add_argument("--no-plot", action="store_true", help="Skip generating PNG K-line charts")
    args = parser.parse_args()

    w_core = float(np.clip(args.core_weight, 0.50, 1.00))
    w_opt = 1.0 - w_core
    core_pct = int(round(w_core * 100))
    opt_pct = int(round(w_opt * 100))
    core_budget = args.capital * w_core
    opt_budget = args.capital * w_opt
    stock_slot_usd = core_budget / args.core_slots
    opt_slot_usd = opt_budget / args.opt_slots if args.opt_slots > 0 else 0.0

    spy_raw, qqq_raw, sp500_data = load_market_data(refresh=args.refresh)
    gate_info = check_spy_gate(spy_raw)
    spy_setup = analyze_index_setup("SPY", spy_raw, spy_raw)
    qqq_setup = analyze_index_setup("QQQ", qqq_raw, spy_raw)

    # Load frozen models: B2 (500-stock ML for Stock Core) & A1 (31-stock ML for Option Satellite)
    b2_chart_meta = joblib.load(MODELS_DIR / "sp500_chart_pattern_return_meta.joblib")
    a1_chart_meta = joblib.load(MODELS_DIR / "chart_pattern_return_meta.joblib")
    a1_short_meta = joblib.load(MODELS_DIR / "short_term_return_meta.joblib")

    chart_cands = []
    bear_chart_cands = []
    short_cands = []
    raw_store = {}

    for t, raw in sorted(sp500_data.items()):
        if len(raw) < 210:
            continue
        avg_vol20 = float(raw["Volume"].iloc[-20:].mean())
        last_close = float(raw["Close"].iloc[-1])
        if avg_vol20 < 1_000_000 or (avg_vol20 * last_close) < 50_000_000:
            continue

        feat_df = add_base_features(raw, spy_df=spy_raw)
        c = raw["Close"]
        ma20 = float(c.rolling(20).mean().iloc[-1])
        ma60 = float(c.rolling(60).mean().iloc[-1])
        ma120 = float(c.rolling(120).mean().iloc[-1])
        ma_reg = "bull_ma" if (ma20 > ma60 > ma120) else ("bear_ma" if (ma120 > ma60 > ma20) else "neutral_ma")
        atr14 = float(compute_atr(raw, 14).iloc[-1])
        rv20 = float(c.pct_change().rolling(20).std().iloc[-1] * np.sqrt(252.0))
        est_iv = float(np.clip(rv20 * 1.15, 0.15, 1.00)) if np.isfinite(rv20) else 0.30
        low_arr = raw["Low"].to_numpy(dtype=float)
        last_idx = len(raw) - 1

        # Short-term pattern scan first (so chart candidates also know 5d cross-timeframe resonance)
        s_df = detect_short_term_patterns(feat_df)
        pat_cols = [f"pat_{p}" for p in BULL_SHORT_PATS if f"pat_{p}" in s_df.columns]
        tail_3 = s_df.iloc[-3:]
        tail_5 = s_df.iloc[-5:]
        n_short_3d = int((tail_3[pat_cols].sum(axis=0) > 0).sum()) if pat_cols else 0
        n_short_5d = int((tail_5[pat_cols].sum(axis=0) > 0).sum()) if pat_cols else 0
        tail_5_bull = tail_5[tail_5["short_bias"] == 1]
        recent_short_5d = str(tail_5_bull["short_pattern"].iloc[-1]) if not tail_5_bull.empty else "none"

        # Chart pattern check (Bullish for Core/Calls, Bearish for SPY-RED Bear Put Spreads)
        win = raw.iloc[-CHART_WINDOW:]
        c_feats, c_label = extract_window_features_and_label(
            win["High"].to_numpy(dtype=float),
            win["Low"].to_numpy(dtype=float),
            win["Close"].to_numpy(dtype=float),
            win["Volume"].to_numpy(dtype=float),
        )
        c_bias = CHART_PATTERNS.get(c_label, {}).get("bias", 0) if c_label != "none" else 0
        if c_bias == 1:
            row = {**c_feats, **{k: float(feat_df[k].iloc[-1]) for k in REGIME_FEATURE_COLS if k in feat_df.columns}}
            sl_px = compute_structural_sl(c_label, "chart_long", last_close, atr14, low_arr, last_idx)
            is_cross_5d = n_short_5d >= 1
            is_golden = (c_label, recent_short_5d) in GOLDEN_CS_PAIRS
            is_trap = (c_label, recent_short_5d) in TRAP_CS_PAIRS
            row.update({
                "ticker": t,
                "date": raw.index[-1].strftime("%Y-%m-%d"),
                "chart_pattern": c_label,
                "chart_bias": 1,
                "ma_regime": ma_reg,
                "close": last_close,
                "atr14": atr14,
                "est_iv": est_iv,
                "sl_px": sl_px,
                "risk_pct": (last_close - sl_px) / last_close * 100.0,
                "runner_1_5r": last_close + 1.5 * (last_close - sl_px),
                "trail_dist_usd": 2.5 * atr14,
                "recent_short_5d": recent_short_5d,
                "n_short_3d": n_short_3d,
                "n_short_5d": n_short_5d,
                "is_cross_5d": is_cross_5d,
                "is_golden": is_golden,
                "is_trap": is_trap,
            })
            chart_cands.append(row)
            raw_store[t] = raw
        elif c_bias == -1:
            b_row = {**c_feats, **{k: float(feat_df[k].iloc[-1]) for k in REGIME_FEATURE_COLS if k in feat_df.columns}}
            sl_put = last_close * 1.08
            b_row.update({
                "ticker": t,
                "date": raw.index[-1].strftime("%Y-%m-%d"),
                "chart_pattern": c_label,
                "chart_bias": -1,
                "ma_regime": ma_reg,
                "close": last_close,
                "atr14": atr14,
                "est_iv": est_iv,
                "sl_px": sl_put,
                "risk_pct": 8.0,
                "res_tag": "BEAR-BRK" if ma_reg in ("bull_ma", "neutral_ma") else "BEAR-MA",
            })
            bear_chart_cands.append(b_row)
            raw_store[t] = raw

        # Short-term pattern check (idle filler)
        if int(s_df["short_bias"].iloc[-1]) == 1:
            s_row = s_df.iloc[-1].to_dict()
            sl_px = compute_structural_sl(str(s_row["short_pattern"]), "short_long", last_close, atr14, low_arr, last_idx)
            s_row.update({
                "ticker": t,
                "date": raw.index[-1].strftime("%Y-%m-%d"),
                "ma_regime": ma_reg,
                "close": last_close,
                "atr14": atr14,
                "est_iv": est_iv,
                "sl_px": sl_px,
                "risk_pct": (last_close - sl_px) / last_close * 100.0,
                "runner_1_0r": last_close + 1.0 * (last_close - sl_px),
                "n_short_3d": n_short_3d,
                "chart_today": c_label if c_bias == 1 else "none",
            })
            short_cands.append(s_row)

    # --- 1. Stock Core (Model B2: 500-Stock ML, Always Active, with Resonance Badges) ---
    core_df = pd.DataFrame()
    opt_df = pd.DataFrame()
    put_df = pd.DataFrame()
    if chart_cands:
        cdf_base = pd.DataFrame(chart_cands)
        cdf_base["ml_b2"] = score_ml_probs(cdf_base, b2_chart_meta, "chart_pattern", "chart_bias")
        cdf_base["ml_a1"] = score_ml_probs(cdf_base, a1_chart_meta, "chart_pattern", "chart_bias")
        cdf_base["dual_ml"] = (cdf_base["ml_b2"] >= 0.52) & (cdf_base["ml_a1"] >= 0.52)
        cdf_base["res_tag"] = [
            format_resonance_tag(
                bool(r.is_golden), bool(r.is_trap), bool(r.is_cross_5d),
                bool(r.dual_ml), str(r.recent_short_5d), int(r.n_short_3d)
            )
            for r in cdf_base.itertuples(index=False)
        ]

        cdf_b2 = cdf_base.copy()
        cdf_b2["ml_prob"] = cdf_b2["ml_b2"]
        cdf_b2["rank_score"] = cdf_b2["ml_prob"] + 0.15 * cdf_b2["ma_regime"].isin(["neutral_ma", "bear_ma"]).astype(int)
        cdf_b2["stock_alloc"] = stock_slot_usd
        core_df = cdf_b2.sort_values("rank_score", ascending=False).head(8).reset_index(drop=True)

        # --- 2A. Call Option Satellite (STRICT [CrossTF]: Chart + Short within 5d, No Trap, Golden Tie-Break) ---
        cdf_a1 = cdf_base[cdf_base["is_cross_5d"] & (~cdf_base["is_trap"])].copy()
        if not cdf_a1.empty:
            cdf_a1["ml_prob"] = cdf_a1["ml_a1"]
            cdf_a1["rank_score"] = (
                cdf_a1["ml_prob"]
                + 0.15 * cdf_a1["ma_regime"].isin(["neutral_ma", "bear_ma"]).astype(int)
                + 0.05 * cdf_a1["is_golden"].astype(float)
            )
            cdf_a1 = cdf_a1.sort_values("rank_score", ascending=False).reset_index(drop=True)

            T0 = args.dte / 365.0
            flex_budget = max(opt_slot_usd * 1.15, 350.0)
            actions, costs, n_contracts_list, k_longs, k_shorts = [], [], [], [], []
            for _, r in cdf_a1.iterrows():
                px, iv = float(r["close"]), float(r["est_iv"])
                kl = round_strike(px, strike_for_target_delta(px, T0, RISK_FREE_RATE, iv, 0.65))
                ks = round_strike(px, strike_for_target_delta(px, T0, RISK_FREE_RATE, iv, 0.25))
                if ks <= kl:
                    ks = kl + (5.0 if px >= 200 else 2.5 if px >= 100 else 1.0)

                p_sgl = bs_call_price(px, kl, T0, RISK_FREE_RATE, iv)
                c_sgl = 100.0 * p_sgl * (1.0 + SINGLE_HALF_SPREAD) + SINGLE_FEE
                p_spd = max(p_sgl - bs_call_price(px, ks, T0, RISK_FREE_RATE, iv), 0.05)
                c_spd = 100.0 * p_spd * (1.0 + SPREAD_HALF_SLIP) + SPREAD_FEE

                if c_sgl <= flex_budget:
                    nc = max(1, int(flex_budget // c_sgl))
                    actions.append(f"BUY {nc}x {kl:g}C ({args.dte}d)")
                    costs.append(round(c_sgl, 0))
                    n_contracts_list.append(nc)
                    k_longs.append(kl)
                    k_shorts.append(None)
                elif c_spd <= flex_budget:
                    nc = max(1, int(flex_budget // c_spd))
                    actions.append(f"SPREAD {nc}x {kl:g}/{ks:g}C ({args.dte}d)")
                    costs.append(round(c_spd, 0))
                    n_contracts_list.append(nc)
                    k_longs.append(kl)
                    k_shorts.append(ks)
                else:
                    actions.append(f"SKIP (>USD {flex_budget:.0f})")
                    costs.append(round(c_spd, 0))
                    n_contracts_list.append(0)
                    k_longs.append(kl)
                    k_shorts.append(ks)

            cdf_a1["opt_action"] = actions
            cdf_a1["opt_cost_1c"] = costs
            cdf_a1["contracts"] = n_contracts_list
            cdf_a1["k_long"] = k_longs
            cdf_a1["k_short"] = k_shorts
            affordable = cdf_a1[cdf_a1["contracts"] >= 1].head(6).reset_index(drop=True)
            opt_df = affordable if not affordable.empty else cdf_a1.head(6).reset_index(drop=True)

    # --- 2B. Bear Put Spread Satellite (ONLY when SPY Gate is RED: SPY < MA60 or Chart Bear Cooldown) ---
    if bear_chart_cands:
        bdf = pd.DataFrame(bear_chart_cands)
        bdf["ml_prob"] = score_ml_probs(bdf, a1_chart_meta, "chart_pattern", "chart_bias")
        bdf["rank_score"] = bdf["ml_prob"] + 0.15 * bdf["ma_regime"].isin(["bull_ma", "neutral_ma"]).astype(int)
        bdf = bdf.sort_values("rank_score", ascending=False).reset_index(drop=True)

        Tp = args.put_dte / 365.0
        flex_put_budget = max(opt_slot_usd * 1.15, 350.0)
        p_actions, p_costs, p_contracts, p_targets = [], [], [], []
        for _, r in bdf.iterrows():
            px, iv = float(r["close"]), float(r["est_iv"])
            kl = round_strike(px, put_strike_for_delta(px, Tp, RISK_FREE_RATE, iv, 0.60))
            ks = round_strike(px, put_strike_for_delta(px, Tp, RISK_FREE_RATE, iv, 0.25))
            if ks >= kl:
                ks = max(1.0, kl - (5.0 if px >= 200 else 2.5 if px >= 100 else 1.0))
            p_spd = max(bs_put_price(px, kl, Tp, RISK_FREE_RATE, iv) - bs_put_price(px, ks, Tp, RISK_FREE_RATE, iv), 0.05)
            c_spd = 100.0 * p_spd * (1.0 + SPREAD_HALF_SLIP) + SPREAD_FEE
            p_targets.append(ks)
            if c_spd <= flex_put_budget:
                nc = max(1, int(flex_put_budget // c_spd))
                p_actions.append(f"PUT-SPD {nc}x {kl:g}/{ks:g}P ({args.put_dte}d)")
                p_costs.append(round(c_spd, 0))
                p_contracts.append(nc)
            else:
                p_actions.append(f"SKIP (>USD {flex_put_budget:.0f})")
                p_costs.append(round(c_spd, 0))
                p_contracts.append(0)
        bdf["opt_action"] = p_actions
        bdf["opt_cost_1c"] = p_costs
        bdf["contracts"] = p_contracts
        bdf["target_px"] = p_targets
        aff_p = bdf[bdf["contracts"] >= 1].head(6).reset_index(drop=True)
        put_df = aff_p if not aff_p.empty else bdf.head(6).reset_index(drop=True)

    # --- Build Clean Human-Readable Summary & Machine-Readable JSON ---
    lines = [
        "=" * 96,
        f" FINAL SMART HYBRID DAILY BOT | Date: {gate_info['as_of_date']} | Capital: USD {args.capital:,.0f}",
        f" Allocation: {core_pct}% Stock Core (USD {core_budget:,.0f} / {args.core_slots} slots = USD {stock_slot_usd:,.0f}/slot)",
        f"             {opt_pct}% Option Profit Pool (Cap {opt_pct}%, Skim 25% of monthly Core profits = USD {opt_slot_usd:,.0f}/slot)",
        f" Gate: [{gate_info['status']}] {gate_info['advice']}",
        "=" * 96,
        "",
        "--- [0] MARKET INDICES (SPY & QQQ Setup) ---",
        f" SPY: USD {spy_setup['close']:.2f} (1d {spy_setup['ret_1d_pct']:+.2f}%, 20d {spy_setup['ret_20d_pct']:+.1f}%) | MA: {spy_setup['ma_regime']} (MA60: {gate_info['spy_ma60']:.2f}) | Chart(15d): {spy_setup['chart_recent_15d']} | Short(5d): {spy_setup['short_recent_5d']}",
        f" QQQ: USD {qqq_setup['close']:.2f} (1d {qqq_setup['ret_1d_pct']:+.2f}%, 20d {qqq_setup['ret_20d_pct']:+.1f}%) | MA: {qqq_setup['ma_regime']} | Chart(15d): {qqq_setup['chart_recent_15d']} | Short(5d): {qqq_setup['short_recent_5d']}",
        "",
        f"--- [1] {core_pct}% STOCK CORE (Model B2: 500-Stock ML | Always Active | Trail 2.5x ATR, 40d Stag) ---",
    ]

    core_records = []
    if not core_df.empty:
        t_core = pd.DataFrame({
            "Rank": np.arange(1, len(core_df) + 1),
            "Ticker": core_df["ticker"],
            "Pattern": core_df["chart_pattern"],
            "MA": core_df["ma_regime"],
            "ML(B2)": (core_df["ml_prob"] * 100).round(1).astype(str) + "%",
            "Resonance": core_df["res_tag"],
            "Close": core_df["close"].round(2),
            "Close_SL": core_df["sl_px"].round(2),
            "Risk%": (-core_df["risk_pct"]).round(1).astype(str) + "%",
            "+1.5R_Trail": core_df["runner_1_5r"].round(2),
            "Slot_USD": round(stock_slot_usd, 0),
        })
        lines.append(t_core.to_string(index=False))
        core_records = t_core.to_dict("records")
    else:
        lines.append("No liquid bullish chart setups today.")

    lines.append("")
    lines.append(f"--- [2A] {opt_pct}% CALL OPTIONS (Strict CrossTF: Chart + Short 5d | ONLY ON GREEN GATE! Current: {gate_info['status']}) ---")
    opt_records = []
    if not opt_df.empty:
        t_opt = pd.DataFrame({
            "Rank": np.arange(1, len(opt_df) + 1),
            "Ticker": opt_df["ticker"],
            "Pattern": opt_df["chart_pattern"],
            "MA": opt_df["ma_regime"],
            "ML(A1)": (opt_df["ml_prob"] * 100).round(1).astype(str) + "%",
            "Resonance": opt_df["res_tag"],
            "Close": opt_df["close"].round(2),
            "Close_SL": opt_df["sl_px"].round(2),
            "Call_Order": opt_df["opt_action"],
            "Est_1c_USD": opt_df["opt_cost_1c"].astype(int),
        })
        lines.append(t_opt.to_string(index=False))
        opt_records = t_opt.to_dict("records")
    else:
        lines.append("No strict CrossTF (Chart + Short 5d) Call setups passed today.")

    lines.append("")
    lines.append(f"--- [2B] BEAR PUT SPREADS (Model A1 Bearish Breakdown | ONLY ON RED GATE! Current: {gate_info['status']}) ---")
    put_records = []
    if not put_df.empty:
        t_put = pd.DataFrame({
            "Rank": np.arange(1, len(put_df) + 1),
            "Ticker": put_df["ticker"],
            "Bear_Pattern": put_df["chart_pattern"],
            "MA": put_df["ma_regime"],
            "ML(A1)": (put_df["ml_prob"] * 100).round(1).astype(str) + "%",
            "Close": put_df["close"].round(2),
            "Stop_High": put_df["sl_px"].round(2),
            "Target_TP": put_df["target_px"].round(2),
            "Put_Spread_Order": put_df["opt_action"],
            "Est_1c_USD": put_df["opt_cost_1c"].astype(int),
        })
        lines.append(t_put.to_string(index=False))
        put_records = t_put.to_dict("records")
    else:
        lines.append("No affordable bearish chart breakdown Put Spread setups today.")

    # --- 3. Short-Term Long Filler Picks (Top 5) ---
    short_records = []
    lines.append("")
    lines.append("--- [3] SHORT-TERM LONG FILLERS (Top 5 | Multi-Short +2S/+3S Prioritized | Only if Slots Idle) ---")
    if short_cands:
        sdf = pd.DataFrame(short_cands)
        sdf["ml_prob"] = score_ml_probs(sdf, a1_short_meta, "short_pattern", "short_bias")
        sdf["res_tag"] = [
            " ".join(
                ([f"+{int(r.n_short_3d)}S"] if int(r.n_short_3d) >= 2 else [])
                + ([f"+CHART({r.chart_today})"] if str(r.chart_today) != "none" else [])
            ) or "-"
            for r in sdf.itertuples(index=False)
        ]
        sdf["sort_score"] = sdf["ml_prob"] + 0.05 * (sdf["n_short_3d"] >= 2).astype(float)
        sdf = sdf[sdf["ml_prob"] >= 0.48].sort_values("sort_score", ascending=False).head(5).reset_index(drop=True)
        if not sdf.empty:
            t_sh = pd.DataFrame({
                "Rank": np.arange(1, len(sdf) + 1),
                "Ticker": sdf["ticker"],
                "Short_Pattern": sdf["short_pattern"],
                "MA": sdf["ma_regime"],
                "ML_WinP": (sdf["ml_prob"] * 100).round(1).astype(str) + "%",
                "Resonance": sdf["res_tag"],
                "Close": sdf["close"].round(2),
                "Close_SL": sdf["sl_px"].round(2),
                "Risk%": (-sdf["risk_pct"]).round(1).astype(str) + "%",
                "+1.0R": sdf["runner_1_0r"].round(2),
            })
            lines.append(t_sh.to_string(index=False))
            short_records = t_sh.to_dict("records")
        else:
            lines.append("No short-term filler passed ML >= 48% today.")
    else:
        lines.append("No short-term bullish setups today.")

    lines.append("")
    lines.append("Profit-Pool Rule (10Y Validated): Start 100% in Stock Core; skim 25% of positive monthly Stock Core profits into Option Pool (Cap 15%). Lock excess >15% back into Stock Core. GREEN Gate (SPY>MA60) -> CrossTF Calls; RED Gate (SPY<MA60) -> Bear Put Spreads.")
    summary_text = "\n".join(lines)
    print("\n" + summary_text)

    # Save TXT & JSON for Grok bot integration
    (OUTPUTS_DIR / "latest_summary.txt").write_text(summary_text, encoding="utf-8")
    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "capital_usd": args.capital,
        "core_weight": w_core,
        "core_budget_usd": core_budget,
        "option_budget_usd": opt_budget,
        "spy_gate": gate_info,
        "market_indices": {"SPY": spy_setup, "QQQ": qqq_setup},
        "core_stock_picks_b2": core_records,
        "call_option_picks_crosstf": opt_records,
        "bear_put_spread_picks_red": put_records,
        "short_term_filler_picks": short_records,
    }
    (OUTPUTS_DIR / "latest_signal.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if not args.no_plot:
        plot_spy_qqq(spy_raw, qqq_raw, spy_setup, qqq_setup, gate_info, OUTPUTS_DIR / "market_spy_qqq.png")
        if not core_df.empty:
            plot_candidates(
                core_df, raw_store, spy_raw,
                f"{core_pct}% Stock Core (Model B2) Top Picks | {gate_info['as_of_date']} | Slot: USD {stock_slot_usd:,.0f}",
                OUTPUTS_DIR / "top_core_stocks.png",
                is_option=False,
            )
        if not opt_df.empty:
            plot_candidates(
                opt_df, raw_store, spy_raw,
                f"{opt_pct}% Call Options (Strict CrossTF | Gate: {gate_info['status']}) | {gate_info['as_of_date']}",
                OUTPUTS_DIR / "top_option_picks.png",
                is_option=True,
            )
        if not put_df.empty:
            plot_candidates(
                put_df, raw_store, spy_raw,
                f"SPY-RED Bear Put Spreads (Model A1 | Gate: {gate_info['status']}) | {gate_info['as_of_date']}",
                OUTPUTS_DIR / "top_put_spreads.png",
                is_option=True,
                is_put=True,
            )
        logger.info(f"Saved outputs -> {OUTPUTS_DIR}")


if __name__ == "__main__":
    main()
