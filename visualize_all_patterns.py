"""Generate annotated 36-pattern visual galleries (18 short-term + 18 chart patterns) and CNN comparison."""

from __future__ import annotations

import json
import logging
import numpy as np
import pandas as pd
from scipy.signal import argrelextrema
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from config import (
    CHART_PATTERNS,
    CHART_WINDOW,
    OUTPUTS_DIR,
    PLOTS_DIR,
    PROCESSED_DIR,
    RAW_DATA_DIR,
    SHORT_TERM_PATTERNS,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "#fcfcfc",
    "axes.edgecolor": "#cccccc",
    "axes.grid": True,
    "grid.alpha": 0.28,
    "font.size": 9.0,
})

SHORT_BAR_SPAN = {
    "hammer": 1,
    "inverted_hammer": 1,
    "shooting_star": 1,
    "hanging_man": 1,
    "doji": 1,
    "bullish_marubozu": 1,
    "bullish_engulfing": 2,
    "bearish_engulfing": 2,
    "bullish_harami": 2,
    "bearish_harami": 2,
    "piercing_line": 2,
    "dark_cloud_cover": 2,
    "tweezer_bottom": 2,
    "tweezer_top": 2,
    "morning_star": 3,
    "evening_star": 3,
    "three_white_soldiers": 3,
    "three_black_crows": 3,
}


MA_SPECS = [
    ("MA5", 5, "#f9a825", 0.90),
    ("MA20", 20, "#00acc1", 1.00),
    ("MA60", 60, "#8e24aa", 1.10),
    ("MA120", 120, "#455a64", 1.25),
]


def add_ma_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Compute MA5, MA20, MA60, MA120 on the full OHLCV DataFrame before slicing."""
    out = df.copy()
    c = out["Close"]
    for name, win, _, _ in MA_SPECS:
        out[name] = c.rolling(win, min_periods=1).mean()
    return out


def draw_candlesticks(ax, df_slice: pd.DataFrame) -> None:
    x = np.arange(len(df_slice))
    o = df_slice["Open"].to_numpy(dtype=float)
    h = df_slice["High"].to_numpy(dtype=float)
    l = df_slice["Low"].to_numpy(dtype=float)
    c = df_slice["Close"].to_numpy(dtype=float)
    for i in range(len(df_slice)):
        up = c[i] >= o[i]
        color = "#1b9e77" if up else "#d95f02"
        ax.plot([x[i], x[i]], [l[i], h[i]], color=color, lw=0.95, zorder=2)
        bot = min(o[i], c[i])
        ht = max(abs(c[i] - o[i]), (h[i] - l[i]) * 0.04)
        rect = mpatches.Rectangle((x[i] - 0.34, bot), 0.68, ht, facecolor=color, edgecolor=color, lw=0.55, zorder=3)
        ax.add_patch(rect)
    for name, _, col, lw in MA_SPECS:
        if name in df_slice.columns:
            ax.plot(x, df_slice[name].to_numpy(dtype=float), color=col, lw=lw, alpha=0.82, zorder=3.5, label=name)
    # Bullish / Bearish MA20-MA60-MA120 alignment ribbon (MA5 remains independent)
    if all(k in df_slice.columns for k in ("MA20", "MA60", "MA120")):
        ma20 = df_slice["MA20"].to_numpy(dtype=float)
        ma60 = df_slice["MA60"].to_numpy(dtype=float)
        ma120 = df_slice["MA120"].to_numpy(dtype=float)
        bull_align = (ma20 > ma60) & (ma60 > ma120)
        bear_align = (ma120 > ma60) & (ma60 > ma20)
        if np.any(bull_align):
            ax.fill_between(x, ma120, ma20, where=bull_align, interpolate=True, color="#26a69a", alpha=0.14, zorder=1.2)
        if np.any(bear_align):
            ax.fill_between(x, ma20, ma120, where=bear_align, interpolate=True, color="#ef5350", alpha=0.14, zorder=1.2)


def add_ma_figure_legend(fig) -> None:
    handles = [plt.Line2D([0], [0], color=col, lw=lw + 0.6, label=name) for name, _, col, lw in MA_SPECS]
    handles.append(mpatches.Patch(facecolor="#26a69a", edgecolor="none", alpha=0.28, label="Bull Ribbon (MA20>60>120)"))
    handles.append(mpatches.Patch(facecolor="#ef5350", edgecolor="none", alpha=0.28, label="Bear Ribbon (MA120>60>20)"))
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=True, fontsize=9.0, bbox_to_anchor=(0.5, 0.992))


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


def _upper_convex_hull(x: np.ndarray, y: np.ndarray) -> list[int]:
    hull: list[int] = []
    for i in range(len(x)):
        while len(hull) >= 2:
            i1, i2 = hull[-2], hull[-1]
            cross = (x[i2] - x[i1]) * (y[i] - y[i1]) - (y[i2] - y[i1]) * (x[i] - x[i1])
            if cross >= 0:
                hull.pop()
            else:
                break
        hull.append(i)
    return hull


def _lower_convex_hull(x: np.ndarray, y: np.ndarray) -> list[int]:
    hull: list[int] = []
    for i in range(len(x)):
        while len(hull) >= 2:
            i1, i2 = hull[-2], hull[-1]
            cross = (x[i2] - x[i1]) * (y[i] - y[i1]) - (y[i2] - y[i1]) * (x[i] - x[i1])
            if cross <= 0:
                hull.pop()
            else:
                break
        hull.append(i)
    return hull


def _fit_outer_tangent_line(
    x: np.ndarray,
    y: np.ndarray,
    is_upper: bool,
    min_span: int = 8,
) -> tuple[np.ndarray, list[int]]:
    hull = _upper_convex_hull(x, y) if is_upper else _lower_convex_hull(x, y)
    best_line = None
    best_anchors: list[int] = []
    best_cost = np.inf

    for k in range(len(hull) - 1):
        i1, i2 = hull[k], hull[k + 1]
        if (x[i2] - x[i1]) < min_span and len(hull) > 2:
            continue
        slope = (y[i2] - y[i1]) / (x[i2] - x[i1] + 1e-9)
        line = y[i1] + slope * (x - x[i1])
        gap = (line - y) if is_upper else (y - line)
        cost = float(np.mean(np.maximum(gap, 0.0)))
        if cost < best_cost:
            best_cost = cost
            best_line = line
            best_anchors = [i1, i2]

    if best_line is None:
        for k in range(len(hull) - 1):
            i1, i2 = hull[k], hull[k + 1]
            slope = (y[i2] - y[i1]) / (x[i2] - x[i1] + 1e-9)
            line = y[i1] + slope * (x - x[i1])
            gap = (line - y) if is_upper else (y - line)
            cost = float(np.mean(np.maximum(gap, 0.0)))
            if cost < best_cost:
                best_cost = cost
                best_line = line
                best_anchors = [i1, i2]

    if best_line is None:
        const = float(np.max(y) if is_upper else np.min(y))
        return np.full_like(x, const, dtype=float), []
    return best_line, best_anchors


def _fit_parallel_outer_channel(
    x: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    force_horizontal: bool = False,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    if force_horizontal:
        slope = 0.0
    else:
        mid = 0.5 * (high + low)
        slope = float(np.polyfit(x, mid, 1)[0])
    up_residuals = high - slope * x
    lo_residuals = low - slope * x
    up_idx = int(np.argmax(up_residuals))
    lo_idx = int(np.argmin(lo_residuals))
    up_line = slope * x + float(up_residuals[up_idx])
    lo_line = slope * x + float(lo_residuals[lo_idx])
    return up_line, lo_line, up_idx, lo_idx


def _set_date_xticks(ax, dates: pd.DatetimeIndex, n_ticks: int = 5, fmt: str = "%y-%m") -> None:
    """Place clean, non-overlapping date labels on the x-axis."""
    n = len(dates)
    if n == 0:
        return
    idxs = np.linspace(0, n - 1, min(n_ticks, n), dtype=int)
    ax.set_xticks(idxs)
    ax.set_xticklabels([dates[i].strftime(fmt) for i in idxs], fontsize=7.5, rotation=0)


def _draw_chart_overlay(ax, pat: str, win_df: pd.DataFrame, x_offset: int = 0) -> None:
    """Draw outer-edge aligned geometric overlays for all 18 chart patterns (shifted by x_offset)."""
    W = len(win_df)
    h = win_df["High"].to_numpy(dtype=float)
    l = win_df["Low"].to_numpy(dtype=float)
    c = win_df["Close"].to_numpy(dtype=float)
    x = np.arange(W, dtype=float) + float(x_offset)
    x_local = np.arange(W, dtype=float)

    peaks = _clean_extrema(argrelextrema(h, np.greater_equal, order=4)[0], h, True)
    troughs = _clean_extrema(argrelextrema(l, np.less_equal, order=4)[0], l, False)

    if pat in ("ascending_triangle", "descending_triangle", "symmetrical_triangle", "rising_wedge", "falling_wedge"):
        start_i = 0
        if W > 20 and (h[0] > np.max(h[4:]) * 1.015 or l[0] < np.min(l[4:]) * 0.985):
            start_i = 4
        xs, hs, ls = x[start_i:], h[start_i:], l[start_i:]
        up_line, up_anc = _fit_outer_tangent_line(xs, hs, is_upper=True, min_span=8)
        lo_line, lo_anc = _fit_outer_tangent_line(xs, ls, is_upper=False, min_span=8)
        ax.plot(xs, up_line, color="#c62828", ls="-", lw=1.6, zorder=5)
        ax.plot(xs, lo_line, color="#2e7d32", ls="-", lw=1.6, zorder=5)
        ax.fill_between(xs, lo_line, up_line, color="#90caf9", alpha=0.14, zorder=1)
        if up_anc:
            ax.scatter(xs[up_anc], hs[up_anc], color="#c62828", s=24, zorder=6)
        if lo_anc:
            ax.scatter(xs[lo_anc], ls[lo_anc], color="#2e7d32", s=24, zorder=6)

    elif pat in ("ascending_channel", "descending_channel", "rectangle_consolidation"):
        is_rect = pat == "rectangle_consolidation"
        up_line, lo_line, u_idx, l_idx = _fit_parallel_outer_channel(x, h, l, force_horizontal=is_rect)
        col = "#6a1b9a" if is_rect else ("#2e7d32" if pat == "ascending_channel" else "#c62828")
        ax.plot(x, up_line, color=col, ls="-", lw=1.6, zorder=5)
        ax.plot(x, lo_line, color=col, ls="-", lw=1.6, zorder=5)
        ax.fill_between(x, lo_line, up_line, color=col, alpha=0.10, zorder=1)
        ax.scatter([x[u_idx], x[l_idx]], [h[u_idx], l[l_idx]], color=col, s=24, zorder=6)

    elif pat == "double_bottom" and len(troughs) >= 2:
        t_pair = sorted(troughs[np.argsort(l[troughs])[:2]])
        t1, t2 = int(t_pair[0]), int(t_pair[1])
        mid_pk = t1 + int(np.argmax(h[t1:t2 + 1]))
        ax.plot([t1 + x_offset, mid_pk + x_offset, t2 + x_offset], [l[t1], h[mid_pk], l[t2]], color="#1565c0", lw=1.6, alpha=0.85, zorder=5)
        ax.scatter([t1 + x_offset, t2 + x_offset], [l[t1], l[t2]], color="#2e7d32", s=40, zorder=6)
        ax.plot([x[0], x[-1]], [h[mid_pk], h[mid_pk]], color="#6a1b9a", ls="--", lw=1.2, zorder=4)
        for lbl, tx in [("B1", t1), ("B2", t2)]:
            ax.annotate(lbl, (tx + x_offset, l[tx]), textcoords="offset points", xytext=(0, -10), ha="center", fontsize=7.5, fontweight="bold", color="#2e7d32")

    elif pat == "double_top" and len(peaks) >= 2:
        p_pair = sorted(peaks[np.argsort(h[peaks])[-2:]])
        p1, p2 = int(p_pair[0]), int(p_pair[1])
        mid_tr = p1 + int(np.argmin(l[p1:p2 + 1]))
        ax.plot([p1 + x_offset, mid_tr + x_offset, p2 + x_offset], [h[p1], l[mid_tr], h[p2]], color="#c62828", lw=1.6, alpha=0.85, zorder=5)
        ax.scatter([p1 + x_offset, p2 + x_offset], [h[p1], h[p2]], color="#c62828", s=40, zorder=6)
        ax.plot([x[0], x[-1]], [l[mid_tr], l[mid_tr]], color="#6a1b9a", ls="--", lw=1.2, zorder=4)
        for lbl, px in [("T1", p1), ("T2", p2)]:
            ax.annotate(lbl, (px + x_offset, h[px]), textcoords="offset points", xytext=(0, 5), ha="center", fontsize=7.5, fontweight="bold", color="#c62828")

    elif pat == "triple_bottom" and len(troughs) >= 3:
        t3 = sorted(troughs[np.argsort(l[troughs])[:3]])
        t1, t2, t3_i = int(t3[0]), int(t3[1]), int(t3[2])
        pk1 = t1 + int(np.argmax(h[t1:t2 + 1]))
        pk2 = t2 + int(np.argmax(h[t2:t3_i + 1]))
        ax.plot([t1 + x_offset, pk1 + x_offset, t2 + x_offset, pk2 + x_offset, t3_i + x_offset], [l[t1], h[pk1], l[t2], h[pk2], l[t3_i]], color="#1565c0", lw=1.5, zorder=5)
        ax.scatter([t1 + x_offset, t2 + x_offset, t3_i + x_offset], [l[t1], l[t2], l[t3_i]], color="#2e7d32", s=38, zorder=6)
        ax.plot([x[0], x[-1]], [min(l[t1], l[t2], l[t3_i])] * 2, color="#2e7d32", ls="-", lw=1.2, zorder=4)
        ax.plot([x[0], x[-1]], [max(h[pk1], h[pk2])] * 2, color="#6a1b9a", ls="--", lw=1.2, zorder=4)
        for lbl, tx in [("B1", t1), ("B2", t2), ("B3", t3_i)]:
            ax.annotate(lbl, (tx + x_offset, l[tx]), textcoords="offset points", xytext=(0, -10), ha="center", fontsize=7.5, fontweight="bold", color="#2e7d32")

    elif pat == "triple_top" and len(peaks) >= 3:
        p3 = sorted(peaks[np.argsort(h[peaks])[-3:]])
        p1, p2, p3_i = int(p3[0]), int(p3[1]), int(p3[2])
        v1 = p1 + int(np.argmin(l[p1:p2 + 1]))
        v2 = p2 + int(np.argmin(l[p2:p3_i + 1]))
        ax.plot([p1 + x_offset, v1 + x_offset, p2 + x_offset, v2 + x_offset, p3_i + x_offset], [h[p1], l[v1], h[p2], l[v2], h[p3_i]], color="#c62828", lw=1.5, zorder=5)
        ax.scatter([p1 + x_offset, p2 + x_offset, p3_i + x_offset], [h[p1], h[p2], h[p3_i]], color="#c62828", s=38, zorder=6)
        ax.plot([x[0], x[-1]], [max(h[p1], h[p2], h[p3_i])] * 2, color="#c62828", ls="-", lw=1.2, zorder=4)
        ax.plot([x[0], x[-1]], [min(l[v1], l[v2])] * 2, color="#6a1b9a", ls="--", lw=1.2, zorder=4)
        for lbl, px in [("T1", p1), ("T2", p2), ("T3", p3_i)]:
            ax.annotate(lbl, (px + x_offset, h[px]), textcoords="offset points", xytext=(0, 5), ha="center", fontsize=7.5, fontweight="bold", color="#c62828")

    elif pat == "head_and_shoulders" and len(peaks) >= 3:
        p3_list = sorted(peaks[np.argsort(h[peaks])[-3:]])
        p1, p2, p3 = int(p3_list[0]), int(p3_list[1]), int(p3_list[2])
        v1 = p1 + int(np.argmin(l[p1:p2 + 1]))
        v2 = p2 + int(np.argmin(l[p2:p3 + 1]))
        ax.plot([p1 + x_offset, v1 + x_offset, p2 + x_offset, v2 + x_offset, p3 + x_offset], [h[p1], l[v1], h[p2], l[v2], h[p3]], color="#c62828", lw=1.5, alpha=0.8, zorder=5)
        ax.scatter([p1 + x_offset, p2 + x_offset, p3 + x_offset], [h[p1], h[p2], h[p3]], color="#c62828", s=38, zorder=6)
        if v2 > v1:
            nk = np.polyfit([v1, v2], [l[v1], l[v2]], 1)
            sl_x = x_local[max(0, p1 - 3):W]
            ax.plot(sl_x + x_offset, np.polyval(nk, sl_x), color="#6a1b9a", ls="--", lw=1.4, zorder=5)
        for lbl, px in [("LS", p1), ("H", p2), ("RS", p3)]:
            ax.annotate(lbl, (px + x_offset, h[px]), textcoords="offset points", xytext=(0, 5), ha="center", fontsize=7.5, fontweight="bold", color="#c62828")

    elif pat == "inverse_head_and_shoulders" and len(troughs) >= 3:
        t3_list = sorted(troughs[np.argsort(l[troughs])[:3]])
        t1, t2, t3 = int(t3_list[0]), int(t3_list[1]), int(t3_list[2])
        pk1 = t1 + int(np.argmax(h[t1:t2 + 1]))
        pk2 = t2 + int(np.argmax(h[t2:t3 + 1]))
        ax.plot([t1 + x_offset, pk1 + x_offset, t2 + x_offset, pk2 + x_offset, t3 + x_offset], [l[t1], h[pk1], l[t2], h[pk2], l[t3]], color="#1565c0", lw=1.5, alpha=0.8, zorder=5)
        ax.scatter([t1 + x_offset, t2 + x_offset, t3 + x_offset], [l[t1], l[t2], l[t3]], color="#2e7d32", s=38, zorder=6)
        if pk2 > pk1:
            nk = np.polyfit([pk1, pk2], [h[pk1], h[pk2]], 1)
            sl_x = x_local[max(0, t1 - 3):W]
            ax.plot(sl_x + x_offset, np.polyval(nk, sl_x), color="#6a1b9a", ls="--", lw=1.4, zorder=5)
        for lbl, tx in [("LS", t1), ("H", t2), ("RS", t3)]:
            ax.annotate(lbl, (tx + x_offset, l[tx]), textcoords="offset points", xytext=(0, -10), ha="center", fontsize=7.5, fontweight="bold", color="#2e7d32")

    elif pat in ("bull_flag", "bear_flag"):
        is_bull = pat == "bull_flag"
        if is_bull:
            i0 = int(np.argmin(l[:20]))
            i1 = 18 + int(np.argmax(h[18:42]))
            ax.annotate("", xy=(i1 + x_offset, h[i1]), xytext=(i0 + x_offset, l[i0]), arrowprops=dict(arrowstyle="->", color="#2e7d32", lw=2.0), zorder=5)
        else:
            i0 = int(np.argmax(h[:20]))
            i1 = 18 + int(np.argmin(l[18:42]))
            ax.annotate("", xy=(i1 + x_offset, l[i1]), xytext=(i0 + x_offset, h[i0]), arrowprops=dict(arrowstyle="->", color="#c62828", lw=2.0), zorder=5)
        flag_start = min(max(i1, 30), W - 10)
        x2, h2, l2 = x[flag_start:], h[flag_start:], l[flag_start:]
        up2, lo2, u_idx, l_idx = _fit_parallel_outer_channel(x2, h2, l2)
        ax.plot(x2, up2, color="#1565c0", ls="-", lw=1.6, zorder=5)
        ax.plot(x2, lo2, color="#1565c0", ls="-", lw=1.6, zorder=5)
        ax.fill_between(x2, lo2, up2, color="#64b5f6", alpha=0.20, zorder=1)
        ax.scatter([x2[u_idx], x2[l_idx]], [h2[u_idx], l2[l_idx]], color="#1565c0", s=22, zorder=6)

    elif pat == "cup_and_handle":
        xc = x[:49]
        p_cup = np.polyfit(xc, c[:49], 2)
        ax.plot(xc, np.polyval(p_cup, xc), color="#1565c0", lw=1.7, ls="-.", alpha=0.9, zorder=5)
        rim = max(float(np.max(h[:16])), float(np.max(h[38:52])))
        ax.plot([x[0], x[-1]], [rim, rim], color="#2e7d32", ls="--", lw=1.2, zorder=4)
        h_lo, h_hi = float(np.min(l[48:])), float(np.max(h[48:]))
        rect = mpatches.Rectangle((48 + x_offset, h_lo), W - 49, h_hi - h_lo, facecolor="#ffb74d", edgecolor="#e65100", alpha=0.25, lw=1.2, zorder=1)
        ax.add_patch(rect)

    elif pat == "rounding_bottom":
        p_bowl = np.polyfit(x, l, 2)
        curve = np.polyval(p_bowl, x)
        # Shift parabolic curve down to kiss the lowest trough
        shift = float(np.min(l - curve))
        ax.plot(x, curve + shift, color="#1565c0", lw=1.8, ls="-.", zorder=5)
        rim = float(np.max(h[:16]))
        ax.plot([x[0], x[-1]], [rim, rim], color="#2e7d32", ls="--", lw=1.2, zorder=4)


def plot_all_short_term_patterns() -> None:
    short_df = pd.read_pickle(PROCESSED_DIR / "short_dataset.pkl")
    test_df = short_df[(short_df["split"] == "test") & (short_df["short_pattern"] != "none") & short_df["fwd_ret_5d"].notna()]
    patterns = list(SHORT_TERM_PATTERNS.keys())

    ncols = 6
    nrows = int(np.ceil(len(patterns) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(24, 4.1 * nrows))
    axes = np.array(axes).reshape(-1)

    for ax, pat in zip(axes, patterns):
        sub = test_df[test_df["short_pattern"] == pat].copy()
        if sub.empty:
            sub = short_df[short_df["short_pattern"] == pat].copy()
        bias = SHORT_TERM_PATTERNS[pat]["bias"]
        if bias != 0:
            sub["dir_r"] = bias * sub["fwd_ret_5d"]
            good = sub[sub["dir_r"] > 0.015]
            row = good.iloc[-1] if not good.empty else sub.iloc[-1]
        else:
            row = sub.iloc[-1]

        ticker = row["ticker"]
        dt = pd.Timestamp(row["date"])
        raw = add_ma_columns(pd.read_csv(RAW_DATA_DIR / f"{ticker}.csv", index_col=0, parse_dates=True))
        loc = raw.index.get_indexer([dt], method="nearest")[0]
        start = max(0, loc - 25)  # 25 trading days of prior context (~5 weeks)
        end = min(len(raw), loc + 6)
        sl = raw.iloc[start:end]

        draw_candlesticks(ax, sl)
        det_x = loc - start
        span = SHORT_BAR_SPAN.get(pat, 1)
        ax.axvspan(det_x - span + 0.5, det_x + 0.5, color="#ffd54f", alpha=0.35, zorder=1)
        ax.axvline(det_x + 0.5, color="#1565c0", ls="--", lw=1.1, zorder=4)

        bias_tag = "BULL" if bias > 0 else ("BEAR" if bias < 0 else "NEUTRAL")
        fwd5 = float(row["fwd_ret_5d"]) * 100.0 if pd.notna(row["fwd_ret_5d"]) else 0.0
        ax.set_title(
            f"{pat.replace('_', ' ').title()} [{bias_tag}]\n{ticker} ({dt.strftime('%Y-%m-%d')}) | 5d: {fwd5:+.1f}%",
            fontsize=8.8,
            fontweight="bold",
        )
        _set_date_xticks(ax, sl.index, n_ticks=4, fmt="%m/%d")

    for ax in axes[len(patterns):]:
        ax.axis("off")

    fig.suptitle(
        f"All {len(patterns)} Short-Term Candlestick Patterns — Real US Stock Examples (2024–2026)\n(Gold = Signal Candles | Blue Dashed = Detection Day | Right = Next 5 Trading Days)",
        fontsize=13.5,
        fontweight="bold",
        y=1.04,
    )
    add_ma_figure_legend(fig)
    plt.tight_layout(rect=[0, 0, 1, 0.965])
    out = PLOTS_DIR / "all_18_short_term_patterns.png"
    plt.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved {out}")


def plot_all_chart_patterns() -> None:
    chart_df = pd.read_pickle(PROCESSED_DIR / "chart_dataset.pkl")
    test_df = chart_df[(chart_df["split"] == "test") & (chart_df["chart_pattern"] != "none") & chart_df["fwd_ret_20d"].notna()]
    patterns = list(CHART_PATTERNS.keys())

    ncols = 6
    nrows = int(np.ceil(len(patterns) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(25, 4.3 * nrows))
    axes = np.array(axes).reshape(-1)

    for ax, pat in zip(axes, patterns):
        sub = test_df[test_df["chart_pattern"] == pat].copy()
        if sub.empty:
            sub = chart_df[chart_df["chart_pattern"] == pat].copy()
        bias = CHART_PATTERNS[pat]["bias"]
        if bias != 0:
            sub["dir_r"] = bias * sub["fwd_ret_20d"]
            good = sub[sub["dir_r"] > 0.03]
            row = good.iloc[-1] if not good.empty else sub.iloc[-1]
        else:
            row = sub.iloc[-1]

        ticker = row["ticker"]
        dt = pd.Timestamp(row["date"])
        raw = add_ma_columns(pd.read_csv(RAW_DATA_DIR / f"{ticker}.csv", index_col=0, parse_dates=True))
        loc = raw.index.get_indexer([dt], method="nearest")[0]
        win_start = max(0, loc - CHART_WINDOW + 1)
        pre_context = 40  # show 40 extra trading days before the 60-day pattern window
        start = max(0, win_start - pre_context)
        end = min(len(raw), loc + 16)
        sl = raw.iloc[start:end]
        win_sl = raw.iloc[win_start : loc + 1]
        x_offset = win_start - start

        draw_candlesticks(ax, sl)
        _draw_chart_overlay(ax, pat, win_sl, x_offset=x_offset)

        if x_offset > 0:
            ax.axvline(x_offset, color="#9e9e9e", ls=":", lw=1.0, alpha=0.8, zorder=4)
        det_x = loc - start
        ax.axvline(det_x, color="#1565c0", ls="--", lw=1.1, zorder=5)

        bias_tag = "BULL" if bias > 0 else ("BEAR" if bias < 0 else "NEUTRAL")
        fwd20 = float(row["fwd_ret_20d"]) * 100.0 if pd.notna(row["fwd_ret_20d"]) else 0.0
        ax.set_title(
            f"{pat.replace('_', ' ').title()} [{bias_tag}]\n{ticker} ({dt.strftime('%Y-%m-%d')}) | 20d: {fwd20:+.1f}%",
            fontsize=8.8,
            fontweight="bold",
        )
        _set_date_xticks(ax, sl.index, n_ticks=4, fmt="%y-%m")

    for ax in axes[len(patterns):]:
        ax.axis("off")

    fig.suptitle(
        f"All {len(patterns)} Medium/Long-Term Chart Patterns — Outer-Edge Aligned Real US Stock Examples (2024–2026)\n(Convex-Hull & Parallel Outer-Edge Geometry | Blue Dashed = Detection Day | Right = Next 15 Trading Days)",
        fontsize=13.5,
        fontweight="bold",
        y=1.04,
    )
    add_ma_figure_legend(fig)
    plt.tight_layout(rect=[0, 0, 1, 0.965])
    out = PLOTS_DIR / "all_18_chart_patterns_annotated.png"
    plt.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved {out}")


def plot_cnn_vs_lgbm() -> None:
    comp_path = OUTPUTS_DIR / "chart_cnn_comparison.json"
    if not comp_path.exists():
        return
    comp = json.loads(comp_path.read_text(encoding="utf-8"))
    pats = [c for c in comp["classes"] if c != "none"]
    lgb_f1 = [comp["lightgbm"]["report"][p]["f1-score"] for p in pats]
    cnn_f1 = [comp["pytorch_cnn"]["report"][p]["f1-score"] for p in pats]
    ens_f1 = [comp["ensemble"]["report"][p]["f1-score"] for p in pats]

    y = np.arange(len(pats))
    h = 0.27
    fig, ax = plt.subplots(figsize=(12, 9.5))
    ax.barh(y - h, lgb_f1, height=h, label=f"LightGBM Only (Pat Macro-F1 = {comp['lightgbm']['test_pat_only_f1']:.3f})", color="#90a4ae")
    ax.barh(y, cnn_f1, height=h, label=f"PyTorch Multi-Scale 1D-CNN (Pat Macro-F1 = {comp['pytorch_cnn']['test_pat_only_f1']:.3f})", color="#1e88e5")
    ax.barh(y + h, ens_f1, height=h, label=f"CNN + LightGBM Ensemble (Pat Macro-F1 = {comp['ensemble']['test_pat_only_f1']:.3f})", color="#2e7d32")

    ax.set_yticks(y)
    ax.set_yticklabels([p.replace("_", " ").title() for p in pats], fontsize=9.0)
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Test Set F1-Score (2024–2026)")
    ax.set_title(f"{len(pats)} Chart Patterns Recognition: LightGBM vs PyTorch 1D-CNN vs Ensemble", fontsize=12, fontweight="bold")
    ax.legend(loc="lower right", fontsize=9)
    plt.tight_layout()
    out = PLOTS_DIR / "cnn_vs_lgbm_comparison.png"
    plt.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved {out}")


if __name__ == "__main__":
    plot_all_short_term_patterns()
    plot_all_chart_patterns()
    plot_cnn_vs_lgbm()
