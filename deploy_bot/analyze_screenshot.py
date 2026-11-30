"""Pure-Image K-Line Screenshot Analyzer (NO Yahoo Finance / NO Ticker Needed!).

Reads candlesticks DIRECTLY from ANY chart screenshot (TradingView, Binance, Robinhood, Futu,
crypto, futures, forex, Taiwan/US stocks, any timeframe 1m/5m/15m/1h/1d), reconstructs OHLC
from pixel geometry, runs our exact 36-pattern + ML engine, and draws SL / TP1 / TP2 directly
onto both the screenshot and the reconstructed K-line verification chart!

Usage:
    python analyze_screenshot.py screenshot.png
    python analyze_screenshot.py screenshot.png --y-max 155.0 --y-min 140.0
    python analyze_screenshot.py screenshot.png --y-max 98500 --y-min 91200 --label "BTCUSDT 15m"
"""
from __future__ import annotations

import argparse
import json
import logging
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import binary_closing

from config import CHART_PATTERNS, CHART_WINDOW
from features import REGIME_FEATURE_COLS, add_base_features, compute_atr
from patterns_chart import extract_window_features_and_label
from patterns_short import detect_short_term_patterns
from run_daily_bot import (
    BULL_SHORT_PATS,
    GOLDEN_CS_PAIRS,
    TRAP_CS_PAIRS,
    add_bot_figure_legend,
    compute_structural_sl,
    draw_short_term_markers,
    format_resonance_tag,
    score_ml_probs,
)
from visualize_all_patterns import (
    _draw_chart_overlay,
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


def extract_ohlc_from_screenshot(
    img_path: Path,
    y_max: float | None = None,
    y_min: float | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Extract OHLC candlestick sequence directly from RGB pixels of a chart screenshot.

    Supports both dark-mode and light-mode TradingView / broker screenshots (green/teal bullish,
    red/orange bearish candles). Automatically locates the main candlestick plot area and
    ignores top toolbars, right price axis, and bottom volume/indicator panes.
    """
    img = Image.open(img_path).convert("RGB")
    arr = np.asarray(img, dtype=np.int16)
    H_img, W_img, _ = arr.shape

    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    max_c = np.maximum(np.maximum(r, g), b)
    min_c = np.minimum(np.minimum(r, g), b)
    sat = max_c - min_c

    # Auto-detect Dark Mode vs Light Mode from central background median
    bg_patch = arr[int(H_img * 0.18) : int(H_img * 0.58), int(W_img * 0.15) : int(W_img * 0.72)]
    is_dark = float(np.median(bg_patch)) < 120.0

    # Strict hue-guarded bright-candle mask:
    # - In Dark Mode: erases semi-transparent volume bars, orange/brown indicator boxes (g > b + 30),
    #   pink/magenta labels (b > 0.55*r), and cyan/blue labels (b > g + 10)!
    if is_dark:
        is_bull = (g > r + 35) & (g >= b - 10) & (sat >= 75) & (max_c >= 120)
        is_bear = (r > g + 65) & (r > b + 55) & (g <= b + 30) & (b <= r * 0.55) & (sat >= 85) & (max_c >= 145)
        wick_bull = (g > r + 15) & (g >= b - 10) & (sat >= 35) & (max_c >= 70)
        wick_bear = (r > g + 25) & (r > b + 20) & (g <= b + 30) & (b <= r * 0.58) & (sat >= 40) & (max_c >= 80)
    else:
        is_bull = (g > r + 18) & (g >= b - 8) & (sat >= 28) & (max_c >= 55)
        is_bear = (r > g + 22) & (r > b + 18) & (g <= b + 40) & (sat >= 28) & (max_c >= 55)
        wick_bull = (g > r + 12) & (g >= b - 10) & (sat >= 20) & (max_c >= 45)
        wick_bear = (r > g + 14) & (r > b + 12) & (g <= b + 40) & (sat >= 20) & (max_c >= 45)

    is_candle = is_bull | is_bear
    is_wick = wick_bull | wick_bear

    # Portrait phone screenshot (e.g. TradingView mobile) vs Landscape desktop screenshot
    # Skip top 13% on portrait phones (Android/iOS status bar + ticker title + green/red price change header)
    is_portrait = H_img > W_img * 1.15
    y0_lim = int(H_img * (0.13 if is_portrait else 0.08))
    y1_lim = int(H_img * (0.68 if is_portrait else 0.88))
    x0_lim = int(W_img * 0.005)
    x1_lim = int(W_img * (0.84 if is_portrait else 0.89))

    roi_mask = np.zeros_like(is_candle, dtype=bool)
    roi_mask[y0_lim:y1_lim, x0_lim:x1_lim] = True
    cand_roi = is_candle & roi_mask

    # Mask out wide solid UI pill boxes on the right edge (e.g. Ask/Bid/Price pills >= 32px wide)
    if is_portrait:
        right_start = int(W_img * 0.72)
        for yy in range(y0_lim, y1_lim):
            row_r = cand_roi[yy, right_start:x1_lim]
            if row_r.sum() >= 28:
                cand_roi[yy, right_start:x1_lim] = False
                is_bull[yy, right_start:x1_lim] = False
                is_bear[yy, right_start:x1_lim] = False
                is_candle[yy, right_start:x1_lim] = False

    # Separate main price pane from any lower sub-pane
    row_counts = cand_roi.sum(axis=1)
    row_active = row_counts >= max(3, int(W_img * 0.004))
    y_top, y_bot = y0_lim, y1_lim
    segments = []
    in_seg, seg_start = False, 0
    gap_tol = max(14, int(H_img * 0.03))
    closed_rows = binary_closing(row_active, structure=np.ones(gap_tol))
    for y in range(y0_lim, y1_lim):
        if closed_rows[y] and not in_seg:
            seg_start = y
            in_seg = True
        elif not closed_rows[y] and in_seg:
            segments.append((seg_start, y - 1, int(row_counts[seg_start:y].sum())))
            in_seg = False
    if in_seg:
        segments.append((seg_start, y1_lim - 1, int(row_counts[seg_start:y1_lim].sum())))

    if segments:
        best_seg = max(segments, key=lambda s: (s[1] - s[0]) * np.sqrt(max(s[2], 1)))
        y_top = max(y0_lim, best_seg[0] - 8)
        y_bot = min(y1_lim, best_seg[1] + 8)

    # Expand y_top upward to capture any thin 1px top wicks (e.g. 415 -> 417)
    wick_rows = is_wick[y0_lim : y_top + 1, x0_lim:x1_lim].any(axis=1)
    if wick_rows.any():
        first_w = int(np.where(wick_rows)[0][0])
        y_top = y0_lim + first_w

    pane_bull = is_bull[y_top : y_bot + 1, x0_lim:x1_lim]
    pane_bear = is_bear[y_top : y_bot + 1, x0_lim:x1_lim]
    pane_any = pane_bull | pane_bear
    pane_wick = is_wick[y_top : y_bot + 1, x0_lim:x1_lim]

    # Detect bottom volume-bar zone: in TradingView, volume bars sit flat at the bottom of the pane.
    # For each X-column, split vertical bright pixels into contiguous segments and reject segments
    # separated by a dark gap below the candle path (bottom volume bars).
    col_counts = pane_any.sum(axis=0)
    col_active = col_counts >= (4 if is_dark else 2)
    x_runs = []
    in_run, rs = False, 0
    for x in range(len(col_active)):
        if col_active[x] and not in_run:
            rs = x
            in_run = True
        elif not col_active[x] and in_run:
            x_runs.append((rs, x - 1))
            in_run = False
    if in_run:
        x_runs.append((rs, len(col_active) - 1))

    if not x_runs:
        raise ValueError("Could not detect any green/red candlesticks in the screenshot.")
    widths = np.array([e - s + 1 for s, e in x_runs])
    med_w = float(np.median(widths))
    max_valid_w = max(med_w * 2.8, 16.0)

    clean_runs = []
    for s, e in x_runs:
        w = e - s + 1
        if w <= max_valid_w:
            clean_runs.append((s, e))
        elif w <= med_w * 6.0 and med_w >= 2.0:
            n_sub = max(2, int(round(w / max(med_w, 2.0))))
            edges = np.linspace(s, e + 1, n_sub + 1, dtype=int)
            for k in range(n_sub):
                if edges[k + 1] > edges[k]:
                    clean_runs.append((int(edges[k]), int(edges[k + 1] - 1)))

    if len(clean_runs) < 15:
        raise ValueError(f"Only detected {len(clean_runs)} candles in screenshot (need at least 15).")

    # Extract pixel OHLC for each segmented candle (selecting ONLY the true candle body segment, never bottom volume bars!)
    raw_candles = []
    pane_h = pane_any.shape[0]
    prev_mid_y: float | None = None

    for s, e in clean_runs:
        sub_any = pane_any[:, s : e + 1]
        sub_bull = pane_bull[:, s : e + 1]
        sub_bear = pane_bear[:, s : e + 1]

        row_w = sub_any.sum(axis=1)
        max_rw = int(row_w.max())
        if max_rw < 1:
            continue
        body_thresh = max(2, int(np.ceil(0.55 * max_rw))) if max_rw >= 3 else 1
        body_mask = row_w >= body_thresh

        # Split body_mask into contiguous vertical segments (separates floating candle from bottom volume bar!)
        b_segs = []
        in_b, bs = False, 0
        for yy in range(pane_h):
            if body_mask[yy] and not in_b:
                bs = yy
                in_b = True
            elif not body_mask[yy] and in_b:
                b_segs.append((bs, yy - 1))
                in_b = False
        if in_b:
            b_segs.append((bs, pane_h - 1))
        if not b_segs:
            continue

        # Merge segments separated by <= 4px (e.g. gridline crossing a candle body)
        merged_segs = [b_segs[0]]
        for seg in b_segs[1:]:
            if seg[0] - merged_segs[-1][1] <= 4:
                merged_segs[-1] = (merged_segs[-1][0], seg[1])
            else:
                merged_segs.append(seg)

        # If multiple vertical segments exist (candle + bottom volume bar):
        # reject any segment touching the bottom 6% of the pane when another segment exists above it!
        if len(merged_segs) > 1:
            non_vol = [sg for sg in merged_segs if sg[1] < int(pane_h * 0.92)]
            if non_vol:
                merged_segs = non_vol
            # Pick segment closest to previous candle's vertical center (price continuity!)
            if prev_mid_y is not None and len(merged_segs) > 1:
                chosen = min(merged_segs, key=lambda sg: abs(0.5 * (sg[0] + sg[1]) - prev_mid_y))
            else:
                chosen = merged_segs[0]  # topmost segment = price candle, not bottom volume bar
        else:
            chosen = merged_segs[0]
            # If the ONLY segment is glued to the very bottom 5% AND far below previous candle, skip volume-only bar!
            if prev_mid_y is not None and chosen[1] >= int(pane_h * 0.94) and (chosen[0] - prev_mid_y) > pane_h * 0.22:
                continue

        b_top, b_bot = chosen
        prev_mid_y = 0.5 * (b_top + b_bot)

        # Trace connected wick upward & downward from body center (stops at 3px gap so volume bars never attach!)
        cx = (s + e) // 2
        wx0, wx1 = max(0, cx - 1), min(pane_wick.shape[1], cx + 2)
        wick_col = pane_wick[:, wx0:wx1].any(axis=1) | sub_any.any(axis=1)
        hi_y = b_top
        gap = 0
        for yy in range(b_top - 1, -1, -1):
            if wick_col[yy]:
                hi_y = yy
                gap = 0
            else:
                gap += 1
                if gap > 3:
                    break
        lo_y = b_bot
        gap = 0
        for yy in range(b_bot + 1, pane_h):
            if wick_col[yy]:
                lo_y = yy
                gap = 0
            else:
                gap += 1
                if gap > 3:
                    break

        n_b = int(sub_bull[b_top : b_bot + 1, :].sum())
        n_r = int(sub_bear[b_top : b_bot + 1, :].sum())
        bullish = n_b >= n_r

        # Invert Y so higher on screen = higher price
        hi_v = float(y_bot - (y_top + hi_y))
        lo_v = float(y_bot - (y_top + lo_y))
        top_b = float(y_bot - (y_top + b_top))
        bot_b = float(y_bot - (y_top + b_bot))
        op_v, cl_v = (bot_b, top_b) if bullish else (top_b, bot_b)

        raw_candles.append({
            "x_center": x0_lim + 0.5 * (s + e),
            "Open": op_v,
            "High": max(hi_v, op_v, cl_v),
            "Low": min(lo_v, op_v, cl_v),
            "Close": cl_v,
            "Volume": 1_000_000.0,
        })

    df = pd.DataFrame(raw_candles)
    if len(df) < 15:
        raise ValueError(f"Only reconstructed {len(df)} valid candles from screenshot.")

    # Map pixel Y to real price if --y-max and --y-min are provided, else normalized 100-based price scale
    px_hi = float(df["High"].max())
    px_lo = float(df["Low"].min())
    px_span = max(px_hi - px_lo, 1.0)
    calibrated = (y_max is not None) and (y_min is not None) and (y_max > y_min)

    if calibrated:
        for col in ("Open", "High", "Low", "Close"):
            df[col] = y_min + (df[col] - px_lo) / px_span * (y_max - y_min)
    else:
        # Scale-invariant 100.0-anchored price coordinates (keeps realistic ~15% chart range for ATR/SL math)
        for col in ("Open", "High", "Low", "Close"):
            df[col] = 100.0 + (df[col] - px_lo) / px_span * 20.0

    # Synthetic business-day index for feature pipeline compatibility
    df.index = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=len(df))
    meta = {
        "n_candles": len(df),
        "pane_bbox": [x0_lim, y_top, x1_lim, y_bot],
        "px_hi": px_hi,
        "px_lo": px_lo,
        "calibrated": calibrated,
        "y_min": float(y_min) if calibrated else float(df["Low"].min()),
        "y_max": float(y_max) if calibrated else float(df["High"].max()),
        "img_size": [W_img, H_img],
    }
    return df, meta


def analyze_screenshot(
    img_path: Path,
    y_max: float | None = None,
    y_min: float | None = None,
    label: str = "SCREENSHOT",
    no_plot: bool = False,
) -> dict:
    df, meta = extract_ohlc_from_screenshot(img_path, y_max=y_max, y_min=y_min)
    n_bars = len(df)
    logger.info(f"Extracted {n_bars} candlesticks directly from {img_path.name} (calibrated={meta['calibrated']}).")

    feat_df = add_base_features(df, spy_df=None)
    s_df = detect_short_term_patterns(feat_df)

    c = df["Close"]
    last_close = float(c.iloc[-1])
    ma5 = float(c.rolling(5, min_periods=1).mean().iloc[-1])
    ma20 = float(c.rolling(20, min_periods=1).mean().iloc[-1])
    ma60 = float(c.rolling(60, min_periods=1).mean().iloc[-1])
    ma120 = float(c.rolling(120, min_periods=1).mean().iloc[-1])
    ma_reg = "bull_ma" if (ma20 > ma60 > ma120) else ("bear_ma" if (ma120 > ma60 > ma20) else "neutral_ma")
    atr14 = float(compute_atr(df, 14).iloc[-1])
    if not (np.isfinite(atr14) and atr14 > 0):
        atr14 = max((df["High"].max() - df["Low"].min()) * 0.05, 1e-4)

    # Short-term candlestick detection
    pat_cols = [f"pat_{p}" for p in BULL_SHORT_PATS if f"pat_{p}" in s_df.columns]
    tail_3 = s_df.iloc[-3:]
    tail_5 = s_df.iloc[-5:]
    n_short_3d = int((tail_3[pat_cols].sum(axis=0) > 0).sum()) if pat_cols else 0
    n_short_5d = int((tail_5[pat_cols].sum(axis=0) > 0).sum()) if pat_cols else 0
    t5_bull = tail_5[tail_5["short_bias"] == 1]
    t5_bear = tail_5[tail_5["short_bias"] == -1]
    recent_short_bull = str(t5_bull["short_pattern"].iloc[-1]) if not t5_bull.empty else "none"
    recent_short_bear = str(t5_bear["short_pattern"].iloc[-1]) if not t5_bear.empty else "none"
    short_today = str(s_df["short_pattern"].iloc[-1])
    short_bias_today = int(s_df["short_bias"].iloc[-1])

    # Chart pattern on latest 60 bars (if screenshot has 25..59 bars, resample cleanly to 60 bars for geometric detector!)
    def _to_60(arr: np.ndarray) -> np.ndarray:
        if len(arr) == CHART_WINDOW:
            return arr
        return np.interp(np.linspace(0, len(arr) - 1, CHART_WINDOW), np.arange(len(arr)), arr)

    use_w = min(CHART_WINDOW, n_bars)
    c_feats, c_label, c_bias, chart_age = {}, "none", 0, 0
    if use_w >= 25:
        win = df.iloc[-use_w:]
        c_feats, c_label = extract_window_features_and_label(
            _to_60(win["High"].to_numpy(dtype=float)),
            _to_60(win["Low"].to_numpy(dtype=float)),
            _to_60(win["Close"].to_numpy(dtype=float)),
            _to_60(win["Volume"].to_numpy(dtype=float)),
        )
        c_bias = CHART_PATTERNS.get(c_label, {}).get("bias", 0) if c_label != "none" else 0
        if c_label == "none" and n_bars >= use_w + 5:
            for lag in range(1, 6):
                w_lag = df.iloc[-(use_w + lag) : -lag]
                f_l, l_l = extract_window_features_and_label(
                    _to_60(w_lag["High"].to_numpy(dtype=float)),
                    _to_60(w_lag["Low"].to_numpy(dtype=float)),
                    _to_60(w_lag["Close"].to_numpy(dtype=float)),
                    _to_60(w_lag["Volume"].to_numpy(dtype=float)),
                )
                if l_l != "none":
                    c_feats, c_label = f_l, l_l
                    c_bias = CHART_PATTERNS.get(c_label, {}).get("bias", 0)
                    chart_age = lag
                    break

    # Score ML models on extracted K-line features
    b2_chart_meta = joblib.load(MODELS_DIR / "sp500_chart_pattern_return_meta.joblib")
    a1_chart_meta = joblib.load(MODELS_DIR / "chart_pattern_return_meta.joblib")
    a1_short_meta = joblib.load(MODELS_DIR / "short_term_return_meta.joblib")

    ml_b2, ml_a1, res_tag = None, None, "-"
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
        sdf = pd.DataFrame([s_df.iloc[-1].to_dict()])
        ml_a1 = float(score_ml_probs(sdf, a1_short_meta, "short_pattern", "short_bias")[0])
        ml_b2 = ml_a1
        if short_bias_today == 1 and n_short_3d >= 2:
            res_tag = f"+{n_short_3d}S"

    # Pure K-line BUY / SELL / WAIT verdict + scale-adaptive structural SL / TP1 / TP2 (works on 1m..1d!)
    low_arr = df["Low"].to_numpy(dtype=float)
    high_arr = df["High"].to_numpy(dtype=float)
    last_idx = n_bars - 1
    direction = "WAIT"
    verdict = "WAIT (No Clear K-Line Pattern)"

    def _adaptive_long_sl(lookback: int) -> float:
        sw_lo = float(np.nanmin(low_arr[max(0, last_idx - lookback + 1) : last_idx + 1]))
        raw_sl = sw_lo - 0.3 * atr14
        dist = float(np.clip(last_close - raw_sl, 0.8 * atr14, 3.5 * atr14))
        return max(0.01, last_close - dist)

    def _adaptive_short_sl(lookback: int) -> float:
        sw_hi = float(np.nanmax(high_arr[max(0, last_idx - lookback + 1) : last_idx + 1]))
        raw_sl = sw_hi + 0.3 * atr14
        dist = float(np.clip(raw_sl - last_close, 0.8 * atr14, 3.5 * atr14))
        return last_close + dist

    if c_bias == 1:
        is_trap = (c_label, recent_short_bull) in TRAP_CS_PAIRS
        if is_trap:
            direction = "WAIT"
            verdict = f"WAIT / CAUTION (Trap: {c_label} + {recent_short_bull})"
        else:
            direction = "BUY"
            verdict = f"STRONG BUY ({res_tag})" if ("GOLDEN" in res_tag or "+CROSS" in res_tag) else f"BUY ({c_label})"
        sl_px = _adaptive_long_sl(15)
        risk_r = max(last_close - sl_px, 0.8 * atr14)
        tp1_px = last_close + 1.5 * risk_r
        tp2_px = last_close + 2.5 * risk_r
        risk_pct = (last_close - sl_px) / last_close * 100.0
    elif c_bias == -1:
        direction = "SELL"
        verdict = f"STRONG SELL ({c_label} + {recent_short_bear})" if recent_short_bear != "none" else f"SELL ({c_label})"
        sl_px = _adaptive_short_sl(15)
        risk_r = max(sl_px - last_close, 0.8 * atr14)
        tp1_px = max(0.01, last_close - 1.5 * risk_r)
        tp2_px = max(0.01, last_close - 2.5 * risk_r)
        risk_pct = (sl_px - last_close) / last_close * 100.0
    elif short_bias_today == 1:
        direction = "BUY"
        verdict = f"SHORT-TERM BUY ({short_today})"
        sl_px = _adaptive_long_sl(4)
        risk_r = max(last_close - sl_px, 0.8 * atr14)
        tp1_px = last_close + 1.5 * risk_r
        tp2_px = last_close + 2.5 * risk_r
        risk_pct = (last_close - sl_px) / last_close * 100.0
    elif short_bias_today == -1:
        direction = "SELL"
        verdict = f"SHORT-TERM SELL ({short_today})"
        sl_px = _adaptive_short_sl(4)
        risk_r = max(sl_px - last_close, 0.8 * atr14)
        tp1_px = max(0.01, last_close - 1.5 * risk_r)
        tp2_px = max(0.01, last_close - 2.5 * risk_r)
        risk_pct = (sl_px - last_close) / last_close * 100.0
    else:
        sl_px = last_close - 1.5 * atr14
        tp1_px = last_close + 1.5 * atr14
        tp2_px = last_close + 2.5 * atr14
        risk_pct = (last_close - sl_px) / last_close * 100.0

    # Save 2-panel verification plot: Left = Original Screenshot + SL/TP lines; Right = Reconstructed K-line + Pattern Overlay
    out_img = OUTPUTS_DIR / f"screenshot_analysis_{img_path.stem}.png"
    if not no_plot:
        orig_img = np.asarray(Image.open(img_path).convert("RGB"))
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.0, 6.0))

        # Left: Original screenshot with detected pane & SL/TP lines mapped back to pixel Y
        ax1.imshow(orig_img)
        x0, y0, x1, y1 = meta["pane_bbox"]
        rect = plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor="#ffeb3b", lw=1.2, ls="--", alpha=0.8)
        ax1.add_patch(rect)

        def _val_to_y(val: float) -> float:
            frac = (val - meta["y_min"]) / max(meta["y_max"] - meta["y_min"], 1e-9)
            px_v = meta["px_lo"] + frac * (meta["px_hi"] - meta["px_lo"])
            return float(y1 - px_v)

        if direction in ("BUY", "SELL"):
            for v, col, lbl, ls in [(sl_px, "#ff1744", "SL", "--"), (tp1_px, "#00e676", "TP1", "--"), (tp2_px, "#00bcd4", "TP2", ":")]:
                yp = _val_to_y(v)
                if 0 <= yp <= orig_img.shape[0]:
                    ax1.plot([x0 + (x1 - x0) * 0.45, x1], [yp, yp], color=col, ls=ls, lw=1.8)
                    val_txt = f"{v:.2f}" if meta["calibrated"] else f"{lbl}"
                    ax1.text(x1 - 4, yp, f" {lbl} {val_txt}", color=col, fontsize=8.5, fontweight="bold", va="center", ha="right",
                             bbox=dict(boxstyle="round,pad=0.15", facecolor="black", alpha=0.65, edgecolor="none"))
        ax1.set_title(f"Original Screenshot ({n_bars} candles extracted)", fontsize=10.5, fontweight="bold")
        ax1.axis("off")

        # Right: Reconstructed K-line + Pattern Overlay + Short Markers
        df_ma = add_ma_columns(df)
        win_df = df_ma.iloc[-use_w:]
        x_off = len(df_ma) - len(win_df)
        draw_candlesticks(ax2, df_ma)
        if x_off > 0:
            ax2.axvline(x_off, color="#9e9e9e", ls=":", lw=1.0, alpha=0.8)
        if c_label != "none" and use_w >= 25:
            _draw_chart_overlay(ax2, c_label, win_df, x_offset=x_off)
        draw_short_term_markers(ax2, df, None, len(df_ma), lookback_bars=min(30, len(df_ma)))

        if direction in ("BUY", "SELL"):
            ax2.axhline(sl_px, xmin=0.55, xmax=0.99, color="#d32f2f", ls="--", lw=1.5)
            ax2.axhline(tp1_px, xmin=0.55, xmax=0.99, color="#2e7d32", ls="--", lw=1.5)
            ax2.axhline(tp2_px, xmin=0.55, xmax=0.99, color="#00695c", ls=":", lw=1.4)
            ax2.text(len(df_ma) - 1, sl_px, f" SL {sl_px:.2f}", color="#d32f2f", fontsize=8.0, fontweight="bold", ha="right", va="top" if direction == "BUY" else "bottom")
            ax2.text(len(df_ma) - 1, tp1_px, f" TP1 {tp1_px:.2f}", color="#2e7d32", fontsize=8.0, fontweight="bold", ha="right", va="bottom" if direction == "BUY" else "top")

        ml_s = f"ML(B2/A1): {ml_b2*100:.1f}%/{ml_a1*100:.1f}%" if (ml_b2 is not None and ml_a1 is not None) else "ML: N/A"
        ax2.set_title(f"Reconstructed K-Line | {verdict}\nChart: {c_label} | Short: {short_today} | {ml_s} | Res: {res_tag}", fontsize=9.8, fontweight="bold")
        ax2.set_xlabel("Extracted Candle Index (Left -> Right)")
        add_bot_figure_legend(fig)
        plt.tight_layout(rect=[0, 0, 1, 0.935])
        plt.savefig(out_img, dpi=150, bbox_inches="tight")
        plt.close(fig)

    unit = "" if meta["calibrated"] else " (relative scale; pass --y-max/--y-min for exact price)"
    res = {
        "source_image": str(img_path),
        "label": label,
        "candles_extracted": n_bars,
        "price_calibrated": meta["calibrated"],
        "direction": direction,
        "verdict": verdict,
        "chart_pattern": c_label,
        "chart_age_bars": chart_age,
        "short_today": short_today,
        "recent_short_bull_5b": recent_short_bull,
        "recent_short_bear_5b": recent_short_bear,
        "resonance": res_tag,
        "ma_regime": ma_reg,
        "ml_b2_pct": round(ml_b2 * 100.0, 1) if ml_b2 is not None else None,
        "ml_a1_pct": round(ml_a1 * 100.0, 1) if ml_a1 is not None else None,
        "entry": round(last_close, 2),
        "stop_loss": round(sl_px, 2),
        "risk_pct": round(risk_pct, 2),
        "target_1_1_5r": round(tp1_px, 2),
        "target_2_2_5r": round(tp2_px, 2),
        "output_chart": str(out_img) if not no_plot else None,
    }

    lines = [
        "=" * 80,
        f" PURE-IMAGE K-LINE ANALYSIS | {label} ({n_bars} candles extracted from pixels)",
        f" VERDICT  : {verdict}",
        f" PATTERN  : Chart={c_label} (age {chart_age}b) | Short={short_today} | 5-bar Bull/Bear={recent_short_bull}/{recent_short_bear}",
        f" RESONANCE: {res_tag} | MA Regime: {ma_reg} | ML(B2/A1): {res['ml_b2_pct']}% / {res['ml_a1_pct']}%",
        "-" * 80,
        f" ENTRY    : {last_close:.2f}{unit}",
        f" STOP LOSS: {sl_px:.2f} (Risk: {risk_pct:.2f}%)",
        f" TARGET 1 : {tp1_px:.2f} (+1.5R)",
        f" TARGET 2 : {tp2_px:.2f} (+2.5R)",
        f" CHART    : {out_img}" if not no_plot else " CHART    : (skipped)",
        "=" * 80,
    ]
    print("\n".join(lines))
    (OUTPUTS_DIR / f"screenshot_analysis_{img_path.stem}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Pure-Image K-Line Screenshot Analyzer (Zero Internet / Any Market)")
    parser.add_argument("image", type=Path, help="Path to TradingView / broker K-line screenshot (PNG/JPG)")
    parser.add_argument("--y-max", type=float, default=None, help="Optional top price visible on the screenshot Y-axis")
    parser.add_argument("--y-min", type=float, default=None, help="Optional bottom price visible on the screenshot Y-axis")
    parser.add_argument("--label", type=str, default="SCREENSHOT", help="Optional title label (e.g. 'BTC 15m')")
    parser.add_argument("--no-plot", action="store_true", help="Skip saving diagnostic PNG")
    args = parser.parse_args()
    analyze_screenshot(args.image, y_max=args.y_max, y_min=args.y_min, label=args.label, no_plot=args.no_plot)


if __name__ == "__main__":
    main()
