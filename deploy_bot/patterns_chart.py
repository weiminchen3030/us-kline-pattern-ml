"""Detector and structural feature extractor for 18 classic medium/long-term chart patterns."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import argrelextrema

from config import CHART_PATTERNS, CHART_WINDOW

EPS = 1e-9


def _linreg_slope_r2(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """Return (slope, intercept, r2) for 1D arrays x, y."""
    if len(x) < 2:
        return 0.0, float(y[0]) if len(y) else 0.0, 0.0
    xm = x - x.mean()
    ym = y - y.mean()
    denom = float(np.dot(xm, xm))
    if denom < EPS:
        return 0.0, float(y.mean()), 0.0
    slope = float(np.dot(xm, ym) / denom)
    intercept = float(y.mean() - slope * x.mean())
    y_pred = slope * x + intercept
    ss_res = float(np.sum((y - y_pred) ** 2))
    ss_tot = float(np.sum(ym ** 2))
    r2 = 1.0 - ss_res / (ss_tot + EPS) if ss_tot > EPS else 0.0
    return slope, intercept, max(0.0, min(1.0, r2))


def _quad_fit_r2(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """Fit y = a*x^2 + b*x + c on x in [-1, 1] and return (a, vertex_x, r2)."""
    xn = np.linspace(-1.0, 1.0, len(x))
    coeffs = np.polyfit(xn, y, 2)
    a, b, _ = float(coeffs[0]), float(coeffs[1]), float(coeffs[2])
    y_pred = np.polyval(coeffs, xn)
    ss_res = float(np.sum((y - y_pred) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / (ss_tot + EPS) if ss_tot > EPS else 0.0
    vertex_x = -b / (2.0 * a) if abs(a) > EPS else 0.0
    return a, vertex_x, max(0.0, min(1.0, r2))


def _resample(arr: np.ndarray, n_points: int) -> np.ndarray:
    idx = np.linspace(0, len(arr) - 1, n_points)
    return np.interp(idx, np.arange(len(arr)), arr)


def extract_window_features_and_label(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    volume: np.ndarray,
) -> tuple[dict[str, float], str]:
    """Extract scale-invariant structural features and geometric label for 18 chart patterns."""
    W = len(close)
    lo_min = float(np.min(low))
    hi_max = float(np.max(high))
    span = max(hi_max - lo_min, EPS)

    nh = (high - lo_min) / span
    nl = (low - lo_min) / span
    nc = (close - lo_min) / span
    x_full = np.arange(W, dtype=float)

    peaks = argrelextrema(nh, np.greater_equal, order=4)[0]
    troughs = argrelextrema(nl, np.less_equal, order=4)[0]

    def _clean_extrema(idxs: np.ndarray, vals: np.ndarray, is_max: bool) -> np.ndarray:
        if len(idxs) <= 1:
            return idxs
        kept = [int(idxs[0])]
        for idx in idxs[1:]:
            idx = int(idx)
            if idx - kept[-1] < 4:
                if (is_max and vals[idx] > vals[kept[-1]]) or (not is_max and vals[idx] < vals[kept[-1]]):
                    kept[-1] = idx
            else:
                kept.append(idx)
        return np.array(kept, dtype=int)

    peaks = _clean_extrema(peaks, nh, True)
    troughs = _clean_extrema(troughs, nl, False)

    # Trendlines across 12 rolling 5-bar block highs/lows
    n_blocks = 12
    edges = np.linspace(0, W, n_blocks + 1, dtype=int)
    bx = np.array([0.5 * (edges[i] + edges[i + 1] - 1) for i in range(n_blocks)], dtype=float)
    b_hi = np.array([np.max(nh[edges[i]:edges[i + 1]]) for i in range(n_blocks)], dtype=float)
    b_lo = np.array([np.min(nl[edges[i]:edges[i + 1]]) for i in range(n_blocks)], dtype=float)

    up_slope, _, up_r2 = _linreg_slope_r2(bx, b_hi)
    lo_slope, _, lo_r2 = _linreg_slope_r2(bx, b_lo)
    up_slope_2h, _, up_r2_2h = _linreg_slope_r2(bx[6:], b_hi[6:])
    lo_slope_2h, _, lo_r2_2h = _linreg_slope_r2(bx[6:], b_lo[6:])

    # Quadratic curvature (for rounding bottom / cup awareness)
    quad_a, quad_vx, quad_r2 = _quad_fit_r2(x_full, nc)

    start_range = float(np.mean(b_hi[:3] - b_lo[:3]))
    end_range = float(np.mean(b_hi[-3:] - b_lo[-3:]))
    conv_ratio = end_range / (start_range + EPS)
    channel_width_std = float(np.std(b_hi - b_lo))

    v_mean = float(np.mean(volume)) + EPS
    vol_first_half = float(np.mean(volume[: W // 2])) / v_mean
    vol_last_10 = float(np.mean(volume[-10:])) / v_mean
    vol_ratio_end = vol_last_10 / (vol_first_half + EPS)

    raw_ret_full = float(close[-1] / (close[0] + EPS) - 1.0)
    raw_ret_1st = float(close[W // 2] / (close[0] + EPS) - 1.0)
    raw_ret_2nd = float(close[-1] / (close[W // 2] + EPS) - 1.0)
    raw_ret_last10 = float(close[-1] / (close[-10] + EPS) - 1.0)

    top_peaks = sorted(peaks[np.argsort(nh[peaks])[-3:]]) if len(peaks) >= 1 else []
    bot_troughs = sorted(troughs[np.argsort(nl[troughs])[:3]]) if len(troughs) >= 1 else []

    # --- Geometric Classification of the 18 Chart Patterns ---
    label = "none"

    # 1. Triple Top (三重頂) — check before H&S / Double Top
    if len(top_peaks) == 3:
        p1, p2, p3 = top_peaks
        h1, h2, h3 = nh[p1], nh[p2], nh[p3]
        if (
            (p2 - p1 >= 7) and (p3 - p2 >= 7)
            and min(h1, h2, h3) >= 0.78
            and (max(h1, h2, h3) - min(h1, h2, h3) <= 0.13)
            and p3 >= 34
        ):
            v12 = float(np.min(nl[p1:p2 + 1]))
            v23 = float(np.min(nl[p2:p3 + 1]))
            if max(v12, v23) <= 0.58 and nc[-1] <= 0.62:
                label = "triple_top"

    # 2. Triple Bottom (三重底) — check before Inverse H&S / Double Bottom
    if label == "none" and len(bot_troughs) == 3:
        t1, t2, t3 = bot_troughs
        l1, l2, l3 = nl[t1], nl[t2], nl[t3]
        if (
            (t2 - t1 >= 7) and (t3 - t2 >= 7)
            and max(l1, l2, l3) <= 0.22
            and (max(l1, l2, l3) - min(l1, l2, l3) <= 0.13)
            and t3 >= 34
        ):
            pk12 = float(np.max(nh[t1:t2 + 1]))
            pk23 = float(np.max(nh[t2:t3 + 1]))
            if min(pk12, pk23) >= 0.42 and nc[-1] >= 0.38:
                label = "triple_bottom"

    # 3. Head and Shoulders (頭肩頂)
    if label == "none" and len(top_peaks) == 3:
        p1, p2, p3 = top_peaks
        h1, h2, h3 = nh[p1], nh[p2], nh[p3]
        if (
            (p2 - p1 >= 6) and (p3 - p2 >= 6)
            and (h2 >= 0.84)
            and (h2 - max(h1, h3) >= 0.09)
            and (abs(h1 - h3) <= 0.18)
            and (min(h1, h3) >= 0.45)
        ):
            t12 = float(np.min(nl[p1:p2 + 1]))
            t23 = float(np.min(nl[p2:p3 + 1]))
            neck = 0.5 * (t12 + t23)
            if abs(t12 - t23) <= 0.22 and neck <= 0.62 and nc[-1] <= neck + 0.10 and p3 >= 34:
                label = "head_and_shoulders"

    # 4. Inverse Head and Shoulders (頭肩底)
    if label == "none" and len(bot_troughs) == 3:
        t1, t2, t3 = bot_troughs
        l1, l2, l3 = nl[t1], nl[t2], nl[t3]
        if (
            (t2 - t1 >= 6) and (t3 - t2 >= 6)
            and (l2 <= 0.16)
            and (min(l1, l3) - l2 >= 0.09)
            and (abs(l1 - l3) <= 0.18)
            and (max(l1, l3) <= 0.55)
        ):
            p12 = float(np.max(nh[t1:t2 + 1]))
            p23 = float(np.max(nh[t2:t3 + 1]))
            neck = 0.5 * (p12 + p23)
            if abs(p12 - p23) <= 0.22 and neck >= 0.38 and nc[-1] >= neck - 0.10 and t3 >= 34:
                label = "inverse_head_and_shoulders"

    # 5. Cup and Handle (杯柄型態)
    if label == "none":
        left_rim = float(np.max(nh[:16]))
        cup_mid_min = float(np.min(nl[14:42]))
        right_rim = float(np.max(nh[38:52]))
        handle_low = float(np.min(nl[48:]))
        handle_high = float(np.max(nh[48:]))
        if (
            left_rim >= 0.76
            and cup_mid_min <= 0.22
            and right_rim >= 0.72
            and abs(left_rim - right_rim) <= 0.22
            and handle_low >= 0.45
            and handle_low <= right_rim - 0.06
            and handle_high <= right_rim + 0.08
            and nc[-1] >= 0.66
            and nc[-1] >= handle_low + 0.04
        ):
            label = "cup_and_handle"

    # 6. Rounding Bottom (圓弧底) — smooth U-curve without deep handle pullback
    if label == "none":
        if (
            quad_a >= 0.55
            and quad_r2 >= 0.68
            and (-0.35 <= quad_vx <= 0.35)
            and float(np.min(nl[15:45])) <= 0.20
            and float(np.max(nh[:14])) >= 0.55
            and nc[-1] >= 0.62
        ):
            label = "rounding_bottom"

    # 7. Double Bottom (W底)
    if label == "none" and len(bot_troughs) >= 2:
        t_pair = sorted(troughs[np.argsort(nl[troughs])[:2]])
        t1, t2 = int(t_pair[0]), int(t_pair[1])
        if (
            (t2 - t1 >= 10)
            and (nl[t1] <= 0.22) and (nl[t2] <= 0.22)
            and (abs(nl[t1] - nl[t2]) <= 0.12)
            and (t2 >= 26) and (t2 <= W - 4)
        ):
            mid_peak = float(np.max(nh[t1:t2 + 1]))
            if mid_peak >= 0.50 and nc[-1] >= 0.48 and nc[-1] >= nl[t2] + 0.25:
                label = "double_bottom"

    # 8. Double Top (M頭)
    if label == "none" and len(top_peaks) >= 2:
        p_pair = sorted(peaks[np.argsort(nh[peaks])[-2:]])
        p1, p2 = int(p_pair[0]), int(p_pair[1])
        if (
            (p2 - p1 >= 10)
            and (nh[p1] >= 0.78) and (nh[p2] >= 0.78)
            and (abs(nh[p1] - nh[p2]) <= 0.12)
            and (p2 >= 26) and (p2 <= W - 4)
        ):
            mid_trough = float(np.min(nl[p1:p2 + 1]))
            if mid_trough <= 0.50 and nc[-1] <= 0.52 and nc[-1] <= nh[p2] - 0.25:
                label = "double_top"

    # 9. Bull Flag (多頭旗形)
    if label == "none":
        pole_low = float(np.min(nl[:20]))
        pole_high = float(np.max(nh[18:40]))
        flag_low = float(np.min(nl[38:]))
        flag_high = float(np.max(nh[38:]))
        if (
            raw_ret_1st >= 0.08
            and pole_low <= 0.22
            and pole_high >= 0.85
            and flag_low >= 0.45
            and (flag_high - flag_low) <= 0.45
            and (-0.015 <= up_slope_2h <= 0.002)
            and (nc[-1] >= 0.52)
        ):
            label = "bull_flag"

    # 10. Bear Flag (空頭旗形)
    if label == "none":
        pole_high = float(np.max(nh[:20]))
        pole_low = float(np.min(nl[18:40]))
        flag_high = float(np.max(nh[38:]))
        flag_low = float(np.min(nl[38:]))
        if (
            raw_ret_1st <= -0.08
            and pole_high >= 0.78
            and pole_low <= 0.15
            and flag_high <= 0.55
            and (flag_high - flag_low) <= 0.45
            and (-0.002 <= lo_slope_2h <= 0.015)
            and (nc[-1] <= 0.48)
        ):
            label = "bear_flag"

    # 11. Rising Wedge (上升楔形 - both slopes positive, lower steeper -> converging upward)
    if label == "none":
        if (
            up_slope >= 0.0025
            and lo_slope >= up_slope + 0.0025
            and up_r2 >= 0.30
            and lo_r2 >= 0.35
            and conv_ratio <= 0.78
            and nc[-1] >= 0.58
        ):
            label = "rising_wedge"

    # 12. Falling Wedge (下降楔形 - both slopes negative, upper steeper -> converging downward)
    if label == "none":
        if (
            lo_slope <= -0.0025
            and up_slope <= lo_slope - 0.0025
            and up_r2 >= 0.35
            and lo_r2 >= 0.30
            and conv_ratio <= 0.78
            and nc[-1] <= 0.42
        ):
            label = "falling_wedge"

    # 13. Symmetrical Triangle (對稱三角形)
    if label == "none":
        if (
            up_slope <= -0.0012
            and lo_slope >= 0.0012
            and conv_ratio <= 0.80
            and float(np.max(b_hi[:4])) >= 0.72
            and float(np.min(b_lo[:4])) <= 0.28
            and 0.15 <= nc[-1] <= 0.85
        ):
            label = "symmetrical_triangle"

    # 14. Ascending Triangle (上升三角形)
    if label == "none":
        if (
            abs(up_slope) <= 0.0030
            and lo_slope >= 0.0030
            and lo_r2 >= 0.20
            and conv_ratio <= 0.82
            and float(np.max(b_hi[-4:])) >= 0.68
            and nc[-1] >= 0.50
        ):
            label = "ascending_triangle"

    # 15. Descending Triangle (下降三角形)
    if label == "none":
        if (
            abs(lo_slope) <= 0.0030
            and up_slope <= -0.0030
            and up_r2 >= 0.20
            and conv_ratio <= 0.82
            and float(np.min(b_lo[-4:])) <= 0.32
            and nc[-1] <= 0.50
        ):
            label = "descending_triangle"

    # 16. Ascending Channel (上升通道 - parallel rising upper & lower bounds)
    if label == "none":
        if (
            up_slope >= 0.0085
            and lo_slope >= 0.0085
            and abs(up_slope - lo_slope) <= 0.0032
            and up_r2 >= 0.72
            and lo_r2 >= 0.72
            and (0.72 <= conv_ratio <= 1.35)
        ):
            label = "ascending_channel"

    # 17. Descending Channel (下降通道 - parallel falling upper & lower bounds)
    if label == "none":
        if (
            up_slope <= -0.0085
            and lo_slope <= -0.0085
            and abs(up_slope - lo_slope) <= 0.0032
            and up_r2 >= 0.72
            and lo_r2 >= 0.72
            and (0.72 <= conv_ratio <= 1.35)
        ):
            label = "descending_channel"

    # 18. Rectangle Consolidation (箱型整理 - flat top & flat bottom with repeated touches)
    if label == "none":
        high_touches = int(np.sum(b_hi >= 0.80))
        low_touches = int(np.sum(b_lo <= 0.20))
        if (
            abs(up_slope) <= 0.0022
            and abs(lo_slope) <= 0.0022
            and high_touches >= 3
            and low_touches >= 3
            and (0.70 <= conv_ratio <= 1.35)
            and channel_width_std <= 0.20
        ):
            label = "rectangle_consolidation"

    # --- Build ML Structural Feature Dictionary ---
    feats: dict[str, float] = {
        "up_slope": up_slope,
        "up_r2": up_r2,
        "lo_slope": lo_slope,
        "lo_r2": lo_r2,
        "up_slope_2h": up_slope_2h,
        "up_r2_2h": up_r2_2h,
        "lo_slope_2h": lo_slope_2h,
        "lo_r2_2h": lo_r2_2h,
        "quad_a": quad_a,
        "quad_vx": quad_vx,
        "quad_r2": quad_r2,
        "start_range": start_range,
        "end_range": end_range,
        "conv_ratio": conv_ratio,
        "channel_width_std": channel_width_std,
        "vol_ratio_end": vol_ratio_end,
        "raw_ret_full": raw_ret_full,
        "raw_ret_1st": raw_ret_1st,
        "raw_ret_2nd": raw_ret_2nd,
        "raw_ret_last10": raw_ret_last10,
        "end_close_norm": float(nc[-1]),
        "n_peaks": float(len(peaks)),
        "n_troughs": float(len(troughs)),
        "span_pct": span / (float(close[0]) + EPS),
    }

    c20 = _resample(nc, 20)
    h10 = _resample(nh, 10)
    l10 = _resample(nl, 10)
    for i, val in enumerate(c20):
        feats[f"c_shape_{i}"] = float(val)
    for i, val in enumerate(h10):
        feats[f"h_shape_{i}"] = float(val)
    for i, val in enumerate(l10):
        feats[f"l_shape_{i}"] = float(val)

    return feats, label


def scan_chart_patterns_for_df(
    df: pd.DataFrame,
    ticker: str,
    window: int = CHART_WINDOW,
    stride: int = 2,
    min_history: int = 200,
) -> pd.DataFrame:
    """Slide a 60-bar window across a feature-enriched DataFrame to produce chart-pattern samples."""
    high = df["High"].to_numpy(dtype=float)
    low = df["Low"].to_numpy(dtype=float)
    close = df["Close"].to_numpy(dtype=float)
    vol = df["Volume"].to_numpy(dtype=float)
    dates = df.index

    rows = []
    start_idx = max(window, min_history)
    for idx in range(start_idx, len(df), stride):
        w_h = high[idx - window + 1 : idx + 1]
        w_l = low[idx - window + 1 : idx + 1]
        w_c = close[idx - window + 1 : idx + 1]
        w_v = vol[idx - window + 1 : idx + 1]
        feats, label = extract_window_features_and_label(w_h, w_l, w_c, w_v)
        feats["ticker"] = ticker
        feats["date"] = dates[idx]
        feats["chart_pattern"] = label
        feats["chart_bias"] = CHART_PATTERNS[label]["bias"] if label in CHART_PATTERNS else 0
        feats["fwd_ret_20d"] = float(df["fwd_ret_20d"].iloc[idx]) if pd.notna(df["fwd_ret_20d"].iloc[idx]) else np.nan
        feats["fwd_ret_10d"] = float(df["fwd_ret_10d"].iloc[idx]) if pd.notna(df["fwd_ret_10d"].iloc[idx]) else np.nan
        rows.append(feats)

    return pd.DataFrame(rows)
