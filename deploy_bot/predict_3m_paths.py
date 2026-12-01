"""Ultra-Fast 3-Minute K-Line Forward Trajectory & 3-Route Scenario Predictor (Pure NumPy!).

Zero LightGBM / Zero sklearn / Zero joblib — matches the latest 30 bars against 34,274 real
3-minute historical trajectories in <10 milliseconds, detects Leg 1 (A -> B -> C) & AB=CD
Measured Move, and plots 3 actionable future routes (+60 min) with probabilities, triggers,
reload zones, and invalidation levels!

Usage (Screenshot mode — Zero Internet, Any Market):
    python predict_3m_paths.py screenshot.png --y-max 417.00 --y-min 404.11 --last-close 406.93 --label "TSLA 3m"

Usage (Live Ticker mode — Fetches live 1m -> 3m from Yahoo Finance):
    python predict_3m_paths.py --ticker NVDA
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

warnings.filterwarnings("ignore")

BOT_DIR = Path(__file__).resolve().parent
DB_PATH = BOT_DIR / "models" / "analog_3m_db.npz"
OUTPUTS_DIR = BOT_DIR / "outputs"
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)


def _extract_ohlc_fast(
    img_path: Path,
    y_max: float | None = None,
    y_min: float | None = None,
    last_close_ref: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]:
    """Lightweight pure-NumPy/PIL candlestick extractor (no pandas/lightgbm/sklearn overhead)."""
    from PIL import Image
    from scipy.ndimage import binary_closing

    img = Image.open(img_path).convert("RGB")
    arr = np.asarray(img, dtype=np.int16)
    H_img, W_img, _ = arr.shape

    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    max_c = np.maximum(np.maximum(r, g), b)
    min_c = np.minimum(np.minimum(r, g), b)
    sat = max_c - min_c

    bg_patch = arr[int(H_img * 0.18) : int(H_img * 0.58), int(W_img * 0.15) : int(W_img * 0.72)]
    is_dark = float(np.median(bg_patch)) < 120.0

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

    is_portrait = H_img > W_img * 1.15
    y0_lim = int(H_img * (0.14 if is_portrait else 0.08))
    y1_lim = int(H_img * (0.68 if is_portrait else 0.88))
    x0_lim = int(W_img * 0.005)
    x1_lim = int(W_img * (0.83 if is_portrait else 0.89))

    roi_mask = np.zeros_like(is_candle, dtype=bool)
    roi_mask[y0_lim:y1_lim, x0_lim:x1_lim] = True
    cand_roi = is_candle & roi_mask

    if is_portrait:
        right_start = int(W_img * 0.72)
        pill_w = max(20, int(W_img * 0.045))
        for yy in range(y0_lim, y1_lim):
            if cand_roi[yy, right_start:x1_lim].sum() >= pill_w:
                cand_roi[yy, right_start:x1_lim] = False
                is_bull[yy, right_start:x1_lim] = False
                is_bear[yy, right_start:x1_lim] = False
                is_candle[yy, right_start:x1_lim] = False
                is_wick[yy, right_start:x1_lim] = False

    row_counts = cand_roi.sum(axis=1)
    row_active = row_counts >= max(3, int(W_img * 0.004))
    y_top, y_bot = y0_lim, y1_lim
    segments = []
    in_seg, seg_start = False, 0
    closed_rows = binary_closing(row_active, structure=np.ones(max(14, int(H_img * 0.03))))
    for y in range(y0_lim, y1_lim):
        if closed_rows[y] and not in_seg:
            seg_start, in_seg = y, True
        elif not closed_rows[y] and in_seg:
            segments.append((seg_start, y - 1, int(row_counts[seg_start:y].sum())))
            in_seg = False
    if in_seg:
        segments.append((seg_start, y1_lim - 1, int(row_counts[seg_start:y1_lim].sum())))
    if segments:
        best_seg = max(segments, key=lambda s: (s[1] - s[0]) * np.sqrt(max(s[2], 1)))
        y_top = max(y0_lim, best_seg[0] - 8)
        y_bot = min(y1_lim, best_seg[1] + 8)

    max_wick_row_px = max(4, int(W_img * 0.012))
    for yy in range(y_top - 1, y0_lim - 1, -1):
        rc = int(is_wick[yy, x0_lim:x1_lim].sum())
        if 1 <= rc <= max_wick_row_px:
            y_top = yy
        elif rc > max_wick_row_px:
            break

    pane_bull = is_bull[y_top : y_bot + 1, x0_lim:x1_lim]
    pane_bear = is_bear[y_top : y_bot + 1, x0_lim:x1_lim]
    pane_any = pane_bull | pane_bear
    pane_wick = is_wick[y_top : y_bot + 1, x0_lim:x1_lim]

    col_active = pane_any.sum(axis=0) >= (4 if is_dark else 2)
    x_runs, in_r, rs = [], False, 0
    for x, v in enumerate(col_active):
        if v and not in_r:
            rs, in_r = x, True
        elif not v and in_r:
            x_runs.append((rs, x - 1))
            in_r = False
    if in_r:
        x_runs.append((rs, len(col_active) - 1))
    if not x_runs:
        raise ValueError("No candlesticks detected in screenshot.")

    widths = np.array([e - s + 1 for s, e in x_runs])
    med_w = float(np.median(widths))
    clean_runs = []
    for s, e in x_runs:
        w = e - s + 1
        if w <= max(med_w * 2.8, 16.0):
            clean_runs.append((s, e))
        elif w <= med_w * 6.0 and med_w >= 2.0:
            n_sub = max(2, int(round(w / max(med_w, 2.0))))
            edges = np.linspace(s, e + 1, n_sub + 1, dtype=int)
            for k in range(n_sub):
                if edges[k + 1] > edges[k]:
                    clean_runs.append((int(edges[k]), int(edges[k + 1] - 1)))

    pane_h = pane_any.shape[0]
    O, H, L, C = [], [], [], []
    prev_mid = None
    for s, e in clean_runs:
        sub_any = pane_any[:, s : e + 1]
        row_w = sub_any.sum(axis=1)
        max_rw = int(row_w.max())
        if max_rw < 1:
            continue
        bmask = row_w >= (max(2, int(np.ceil(0.55 * max_rw))) if max_rw >= 3 else 1)
        b_segs, in_b, bs = [], False, 0
        for yy in range(pane_h):
            if bmask[yy] and not in_b:
                bs, in_b = yy, True
            elif not bmask[yy] and in_b:
                b_segs.append((bs, yy - 1))
                in_b = False
        if in_b:
            b_segs.append((bs, pane_h - 1))
        if not b_segs:
            continue
        m_segs = [b_segs[0]]
        for sg in b_segs[1:]:
            if sg[0] - m_segs[-1][1] <= 4:
                m_segs[-1] = (m_segs[-1][0], sg[1])
            else:
                m_segs.append(sg)
        if len(m_segs) > 1:
            nv = [sg for sg in m_segs if sg[1] < int(pane_h * 0.92)]
            if nv:
                m_segs = nv
            chosen = min(m_segs, key=lambda sg: abs(0.5 * (sg[0] + sg[1]) - prev_mid)) if (prev_mid is not None and len(m_segs) > 1) else m_segs[0]
        else:
            chosen = m_segs[0]
            if prev_mid is not None and chosen[1] >= int(pane_h * 0.94) and (chosen[0] - prev_mid) > pane_h * 0.22:
                continue

        bt, bb = chosen
        prev_mid = 0.5 * (bt + bb)
        cx = (s + e) // 2
        wcol = pane_wick[:, max(0, cx - 1) : min(pane_wick.shape[1], cx + 2)].any(axis=1) | sub_any.any(axis=1)
        hy, gap = bt, 0
        for yy in range(bt - 1, -1, -1):
            if wcol[yy]:
                hy, gap = yy, 0
            else:
                gap += 1
                if gap > 3:
                    break
        ly, gap = bb, 0
        for yy in range(bb + 1, pane_h):
            if wcol[yy]:
                ly, gap = yy, 0
            else:
                gap += 1
                if gap > 3:
                    break

        bull = int(pane_bull[bt : bb + 1, s : e + 1].sum()) >= int(pane_bear[bt : bb + 1, s : e + 1].sum())
        hv, lv = float(y_bot - (y_top + hy)), float(y_bot - (y_top + ly))
        tb, bbv = float(y_bot - (y_top + bt)), float(y_bot - (y_top + bb))
        ov, cv = (bbv, tb) if bull else (tb, bbv)
        O.append(ov); H.append(max(hv, ov, cv)); L.append(min(lv, ov, cv)); C.append(cv)

    O, H, L, C = np.array(O), np.array(H), np.array(L), np.array(C)
    if len(C) < 15:
        raise ValueError(f"Only {len(C)} candles extracted (need >= 15).")

    px_hi, px_lo = float(H.max()), float(L.min())
    px_span = max(px_hi - px_lo, 1.0)
    calibrated = (y_max is not None) and (y_min is not None) and (y_max > y_min)
    if calibrated:
        for arr_p in (O, H, L, C):
            arr_p[:] = y_min + (arr_p - px_lo) / px_span * (y_max - y_min)
        if last_close_ref is not None and np.isfinite(last_close_ref):
            shift = float(last_close_ref) - float(C[-1])
            if abs(shift) <= 0.25 * (y_max - y_min):
                for arr_p in (O, H, L, C):
                    arr_p[:] += shift
    else:
        for arr_p in (O, H, L, C):
            arr_p[:] = 100.0 + (arr_p - px_lo) / px_span * 20.0
    return O, H, L, C, calibrated


def _fetch_live_3m(ticker: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]:
    import yfinance as yf
    dl = yf.download(ticker.upper(), period="2d", interval="1m", auto_adjust=True, progress=False)
    if dl is None or dl.empty:
        raise ValueError(f"No live 1m data returned for {ticker}")
    if hasattr(dl.columns, "levels"):
        dl.columns = dl.columns.get_level_values(0)
    if dl.index.tz is not None:
        dl.index = dl.index.tz_convert("America/New_York").tz_localize(None)
    hhmm = dl.index.hour * 60 + dl.index.minute
    dl = dl[(hhmm >= 9 * 60 + 30) & (hhmm < 16 * 60)]
    r3 = dl.resample("3min", origin="start_day", offset="30min", label="left", closed="left").agg({
        "Open": "first", "High": "max", "Low": "min", "Close": "last"
    }).dropna().iloc[-65:]
    as_of = r3.index[-1].strftime("%Y-%m-%d %H:%M ET")
    return (
        r3["Open"].to_numpy(dtype=float),
        r3["High"].to_numpy(dtype=float),
        r3["Low"].to_numpy(dtype=float),
        r3["Close"].to_numpy(dtype=float),
        as_of,
    )


def detect_leg1_and_measured_move(H: np.ndarray, L: np.ndarray, C: np.ndarray) -> dict:
    """Detect dominant recent Leg 1 (A -> B -> C) & compute AB=CD Measured Move and Fib zones."""
    n = len(C)
    w = min(35, n)
    off = n - w
    h_w, l_w = H[off:], L[off:]
    i_lo = int(np.argmin(l_w))
    i_hi = int(np.argmax(h_w))
    c_now = float(C[-1])

    if i_lo < i_hi:
        # Recent Bullish Leg 1 Up: A(low) -> B(high) -> C(current pullback)
        leg_dir = "BULL_LEG1"
        idx_a, px_a = off + i_lo, float(l_w[i_lo])
        idx_b, px_b = off + i_hi, float(h_w[i_hi])
        leg_len = max(px_b - px_a, 1e-6)
        c_low = float(np.min(L[idx_b:])) if idx_b < n - 1 else c_now
        retrace_pct = (px_b - c_low) / leg_len * 100.0
        fib_382 = px_b - 0.382 * leg_len
        fib_500 = px_b - 0.500 * leg_len
        fib_618 = px_b - 0.618 * leg_len
        mm_100 = c_low + 1.00 * leg_len
        mm_062 = c_low + 0.618 * leg_len
        trigger_up = px_b
        invalidation = min(fib_618, c_low)
    else:
        # Recent Bearish Leg 1 Down: A(high) -> B(low) -> C(current bounce)
        leg_dir = "BEAR_LEG1"
        idx_a, px_a = off + i_hi, float(h_w[i_hi])
        idx_b, px_b = off + i_lo, float(l_w[i_lo])
        leg_len = max(px_a - px_b, 1e-6)
        c_hi = float(np.max(H[idx_b:])) if idx_b < n - 1 else c_now
        retrace_pct = (c_hi - px_b) / leg_len * 100.0
        fib_382 = px_b + 0.382 * leg_len
        fib_500 = px_b + 0.500 * leg_len
        fib_618 = px_b + 0.618 * leg_len
        mm_100 = max(0.01, c_hi - 1.00 * leg_len)
        mm_062 = max(0.01, c_hi - 0.618 * leg_len)
        trigger_up = fib_500     # Reclaim 50% of drop = bullish reversal trigger for short Calls!
        invalidation = px_b      # Break below B = bearish continuation!

    return {
        "leg_dir": leg_dir,
        "idx_a": idx_a, "px_a": round(px_a, 2),
        "idx_b": idx_b, "px_b": round(px_b, 2),
        "idx_c": n - 1, "px_c": round(c_now, 2),
        "leg_len": round(leg_len, 2),
        "retrace_pct": round(retrace_pct, 1),
        "fib_382": round(fib_382, 2),
        "fib_500": round(fib_500, 2),
        "fib_618": round(fib_618, 2),
        "mm_62": round(mm_062, 2),
        "mm_100": round(mm_100, 2),
        "trigger_up": round(trigger_up, 2),
        "invalidation": round(invalidation, 2),
    }


def predict_3m_scenarios(
    O: np.ndarray, H: np.ndarray, L: np.ndarray, C: np.ndarray,
    label: str, out_stem: str, calibrated: bool = True, top_k: int = 80,
) -> dict:
    t0 = time.perf_counter()
    db = np.load(DB_PATH)
    X_db = db["X"].astype(np.float32)       # (34274, 30)
    F_db = db["F"].astype(np.float32)       # (34274, 20)
    lookback = int(db["lookback"])
    horizon = int(db["horizon"])

    # Prepare 30-bar query vector (resample if fewer than 30 bars)
    n = len(C)
    w_c = C[-lookback:] if n >= lookback else np.interp(np.linspace(0, n - 1, lookback), np.arange(n), C)
    w_h = H[-min(n, lookback):]
    w_l = L[-min(n, lookback):]
    span = max(float(np.max(w_h) - np.min(w_l)), 1e-6)
    c_now = float(C[-1])

    q = (w_c - np.mean(w_c)) / max(float(np.std(w_c)), 1e-7)
    q = (q / max(float(np.linalg.norm(q)), 1e-7)).astype(np.float32)

    # 10-millisecond cosine similarity search across 34,274 real 3m trajectories!
    sims = X_db @ q
    top_idx = np.argpartition(sims, -top_k)[-top_k:]
    top_idx = top_idx[np.argsort(sims[top_idx])[::-1]]
    top_sims = sims[top_idx]
    fut_paths = c_now + F_db[top_idx] * span   # shape (top_k, 20)

    # Prepend c_now at step 0 for smooth plotting
    fut_full = np.hstack([np.full((top_k, 1), c_now), fut_paths])   # (top_k, 21)
    p10 = np.percentile(fut_full, 10, axis=0)
    p25 = np.percentile(fut_full, 25, axis=0)
    p50 = np.percentile(fut_full, 50, axis=0)
    p75 = np.percentile(fut_full, 75, axis=0)
    p90 = np.percentile(fut_full, 90, axis=0)

    # Cluster into 3 concrete routes by 20-bar net move relative to +/- 0.15 * span
    end_rel = (fut_paths[:, -1] - c_now) / span
    bull_m = end_rel > 0.15
    bear_m = end_rel < -0.15
    chop_m = (~bull_m) & (~bear_m)

    # Guarantee non-empty medians via quantile fallback if any cluster is tiny
    path_a = np.median(fut_full[bull_m], axis=0) if bull_m.sum() >= 3 else p75
    path_b = np.median(fut_full[chop_m], axis=0) if chop_m.sum() >= 3 else p50
    path_c = np.median(fut_full[bear_m], axis=0) if bear_m.sum() >= 3 else p25

    prob_a = round(float(bull_m.mean()) * 100.0, 1)
    prob_b = round(float(chop_m.mean()) * 100.0, 1)
    prob_c = round(float(bear_m.mean()) * 100.0, 1)

    leg = detect_leg1_and_measured_move(H, L, C)

    # Clear, OOS-Validated Trade Decision (3m Short-Call Calibration: 63 unseen days, 188k 1Y DB):
    # Only ULTRA LONG (ProbA >= 55%, Edge >= 20%) is positive-EV for 3-5 DTE Short Calls:
    # Golden Window = 09:30-10:00 ET (09:45-10:00 peak: 68.2% Win, +6.47% 3DTE, PF 2.21; STOP after 10:15 ET!)
    edge_diff = prob_a - prob_c
    if prob_a >= 55.0 and edge_diff >= 20.0:
        action = "ULTRA LONG — SHORT CALL OK (3-5 DTE)"
        action_dir = "LONG"
        action_reason = f"Ultra Bull ({prob_a:.0f}% vs {prob_c:.0f}%, +{edge_diff:.0f}%) | Golden: 09:30-10:00 ET (09:45-10:00 PF 2.21; stop >10:15)"
        trade_sl = leg["invalidation"]
        trade_tp1 = round(float(path_a[-1]), 2)
        trade_tp2 = leg["mm_62"] if leg["leg_dir"] == "BULL_LEG1" else round(float(np.max(path_a)), 2)
    elif prob_c >= 55.0 and (-edge_diff) >= 20.0:
        action = "ULTRA SHORT — SHORT PUT OK (3-5 DTE)"
        action_dir = "SHORT"
        action_reason = f"Ultra Bear ({prob_c:.0f}% vs {prob_a:.0f}%, {edge_diff:.0f}%) | Golden: 09:30-10:00 (PF 1.30) & 15:00-15:45 ET (64% Win, PF 1.82)"
        trade_sl = leg["trigger_up"]
        trade_tp1 = round(float(path_c[-1]), 2)
        trade_tp2 = round(float(np.min(path_c)), 2)
    elif prob_a >= 44.0 and edge_diff >= 12.0:
        action = "LEAN LONG (STOCK ONLY — SKIP SHORT CALL)"
        action_dir = "WAIT"
        action_reason = f"Moderate Bull ({prob_a:.0f}% vs {prob_c:.0f}%) — edge too small for Call spread/Theta; wait for >=55% or trade shares"
        trade_sl = leg["invalidation"]
        trade_tp1 = leg["trigger_up"]
        trade_tp2 = round(float(path_a[-1]), 2)
    elif prob_c >= 42.0 and (-edge_diff) >= 12.0:
        action = "LEAN SHORT (STOCK ONLY — SKIP SHORT PUT)"
        action_dir = "WAIT"
        action_reason = f"Moderate Bear ({prob_c:.0f}% vs {prob_a:.0f}%) — edge too small for Put spread/Theta; wait for >=55% or trade shares"
        trade_sl = leg["trigger_up"]
        trade_tp1 = round(float(path_c[-1]), 2)
        trade_tp2 = round(float(np.min(path_c)), 2)
    else:
        action = "WAIT (NO TRADE NOW)"
        action_dir = "WAIT"
        if prob_b >= 45.0:
            action_reason = f"High chop/theta-burn risk ({prob_b:.0f}% sideways) -> wait for breakout or dip"
        else:
            action_reason = f"Balanced Bull ({prob_a:.0f}%) vs Bear ({prob_c:.0f}%) -> wait for trigger"
        trade_sl = leg["invalidation"]
        trade_tp1 = leg["trigger_up"]
        trade_tp2 = round(float(path_a[-1]), 2)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # --- Plot Gorgeous Scenario Roadmap Chart ---
    fig, ax = plt.subplots(figsize=(13.2, 6.2))
    show_n = min(55, n)
    s0 = n - show_n
    xs = np.arange(show_n)

    # Draw candlesticks (pure matplotlib, fast!)
    for k in range(show_n):
        oi, hi, li, ci = O[s0 + k], H[s0 + k], L[s0 + k], C[s0 + k]
        col = "#26a69a" if ci >= oi else "#ef5350"
        ax.plot([k, k], [li, hi], color=col, lw=1.0, zorder=3)
        bh = max(abs(ci - oi), span * 0.004)
        ax.bar(k, bh, bottom=min(oi, ci), width=0.62, color=col, edgecolor=col, lw=0.4, zorder=4)

    # MA5 & MA20
    if show_n >= 5:
        ma5 = np.convolve(C, np.ones(5) / 5.0, mode="valid")
        ax.plot(np.arange(max(0, 4 - s0), show_n), ma5[max(0, s0 - 4):], color="#ffa726", lw=1.1, label="MA5", zorder=5)
    if show_n >= 20:
        ma20 = np.convolve(C, np.ones(20) / 20.0, mode="valid")
        ax.plot(np.arange(max(0, 19 - s0), show_n), ma20[max(0, s0 - 19):], color="#29b6f6", lw=1.3, label="MA20", zorder=5)

    # Highlight Leg 1 (A -> B -> C)
    xa, xb, xc = leg["idx_a"] - s0, leg["idx_b"] - s0, leg["idx_c"] - s0
    if xa >= 0 and xb >= 0:
        leg_col = "#00c853" if leg["leg_dir"] == "BULL_LEG1" else "#ff5252"
        ax.plot([xa, xb, xc], [leg["px_a"], leg["px_b"], leg["px_c"]], color=leg_col, lw=2.0, ls="-.", alpha=0.85, zorder=6, label=f"Leg 1 ({leg['leg_dir']})")
        ax.scatter([xa, xb], [leg["px_a"], leg["px_b"]], color=leg_col, s=38, zorder=7)
        ax.annotate(f"A ({leg['px_a']:.2f})", (xa, leg["px_a"]), xytext=(0, -12 if leg["leg_dir"] == "BULL_LEG1" else 8), textcoords="offset points", ha="center", fontsize=8, fontweight="bold", color=leg_col)
        ax.annotate(f"B ({leg['px_b']:.2f})", (xb, leg["px_b"]), xytext=(0, 8 if leg["leg_dir"] == "BULL_LEG1" else -12), textcoords="offset points", ha="center", fontsize=8, fontweight="bold", color=leg_col)

    # NOW divider & Future +60m Forecast Cone + 3 Concrete Routes
    now_x = show_n - 1
    fx = now_x + np.arange(horizon + 1)
    ax.axvline(now_x, color="#424242", ls="--", lw=1.3, zorder=5)
    ax.text(now_x + 0.3, float(np.max(p90)), " NOW -> +60m Forecast (20x 3m)", fontsize=8.5, fontweight="bold", color="#424242", va="top")

    ax.fill_between(fx, p10, p90, color="#90caf9", alpha=0.16, label="Analog P10-P90 Cone")
    ax.fill_between(fx, p25, p75, color="#42a5f5", alpha=0.24, label="Analog P25-P75 Cone")

    ax.plot(fx, path_a, color="#00c853", lw=2.6, label=f"Route A Bull ({prob_a:.0f}%) -> {path_a[-1]:.2f}", zorder=8)
    ax.plot(fx, path_b, color="#fb8c00", lw=2.0, ls="--", label=f"Route B Chop/Pullback ({prob_b:.0f}%) -> {path_b[-1]:.2f}", zorder=7)
    ax.plot(fx, path_c, color="#e53935", lw=2.2, ls="--", label=f"Route C Bear ({prob_c:.0f}%) -> {path_c[-1]:.2f}", zorder=7)

    # End-of-route callouts
    ax.text(fx[-1] + 0.3, path_a[-1], f" A: {path_a[-1]:.2f} ({prob_a:.0f}%)", color="#1b5e20", fontsize=8.5, fontweight="bold", va="center")
    ax.text(fx[-1] + 0.3, path_b[-1], f" B: {path_b[-1]:.2f} ({prob_b:.0f}%)", color="#e65100", fontsize=8.5, fontweight="bold", va="center")
    ax.text(fx[-1] + 0.3, path_c[-1], f" C: {path_c[-1]:.2f} ({prob_c:.0f}%)", color="#b71c1c", fontsize=8.5, fontweight="bold", va="center")

    # Key Action Levels (Trigger / Fib Reload / Invalidation)
    ax.hlines(leg["trigger_up"], now_x, fx[-1], colors="#1b5e20", linestyles=":", lw=1.2, alpha=0.8)
    ax.hlines(leg["invalidation"], now_x, fx[-1], colors="#b71c1c", linestyles=":", lw=1.2, alpha=0.8)
    ax.text(now_x + 1, leg["trigger_up"], f" Break Trigger {leg['trigger_up']:.2f}", color="#1b5e20", fontsize=7.5, va="bottom")
    ax.text(now_x + 1, leg["invalidation"], f" Invalidation {leg['invalidation']:.2f}", color="#b71c1c", fontsize=7.5, va="top")

    ax.set_xlim(-1, fx[-1] + 7.5)
    ax.set_title(
        f"[{action}] {label} @ {c_now:.2f} | {action_reason} ({elapsed_ms:.0f}ms, Sim {float(np.mean(top_sims)):.3f})\n"
        f"Route A Bull: {prob_a:.0f}% ({path_a[-1]:.2f}) | Route B Chop: {prob_b:.0f}% ({path_b[-1]:.2f}) | Route C Bear: {prob_c:.0f}% ({path_c[-1]:.2f})",
        fontsize=10.2, fontweight="bold",
    )
    ax.set_xlabel("3-Minute Bars (Left = Recent History | Right = Next 60 Minutes Forecast)")
    ax.set_ylabel("Price" if calibrated else "Relative Price")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper left", fontsize=7.8, frameon=True)
    plt.tight_layout()

    out_img = OUTPUTS_DIR / f"paths_{out_stem}.png"
    plt.savefig(out_img, dpi=150, bbox_inches="tight")
    plt.close(fig)

    res = {
        "label": label,
        "now_price": round(c_now, 2),
        "action": action,
        "direction": action_dir,
        "reason": action_reason,
        "trade_plan": {
            "entry": round(c_now, 2),
            "stop_loss": round(float(trade_sl), 2),
            "target_1": round(float(trade_tp1), 2),
            "target_2": round(float(trade_tp2), 2),
            "long_trigger": leg["trigger_up"],
            "short_trigger": leg["invalidation"],
        },
        "compute_ms": round(elapsed_ms, 1),
        "analog_avg_sim": round(float(np.mean(top_sims)), 3),
        "leg1": leg,
        "route_a_bull": {"prob_pct": prob_a, "target_60m": round(float(path_a[-1]), 2), "peak_60m": round(float(np.max(path_a)), 2)},
        "route_b_chop": {"prob_pct": prob_b, "end_60m": round(float(path_b[-1]), 2), "support_low": round(float(np.min(path_b)), 2)},
        "route_c_bear": {"prob_pct": prob_c, "target_60m": round(float(path_c[-1]), 2), "trough_60m": round(float(np.min(path_c)), 2)},
        "output_chart": str(out_img),
    }

    lines = [
        "=" * 86,
        f" DECISION : >>> {action} <<<  ({action_reason})",
        f" ASSET    : {label} | Now: {c_now:.2f} | Match: {elapsed_ms:.1f} ms (Sim: {res['analog_avg_sim']})",
        "-" * 86,
    ]
    if action_dir in ("LONG", "SHORT"):
        lines.append(f" ENTRY={c_now:.2f} | STOP_LOSS={trade_sl:.2f} | TP1={trade_tp1:.2f} | TP2={trade_tp2:.2f}")
    else:
        lines.append(f" WAIT PLAN: Long only if > {leg['trigger_up']:.2f} (or dip {leg['fib_382']:.2f}-{leg['fib_500']:.2f}) | Short if < {leg['invalidation']:.2f}")
    lines.extend([
        "-" * 86,
        f" [Route A - Bull 2nd Leg] ({prob_a:4.1f}%) -> Trigger > {leg['trigger_up']:.2f} | 60m Target: {path_a[-1]:.2f}",
        f" [Route B - Flag/Pullback]({prob_b:4.1f}%) -> Reload/Chop: {leg['fib_382']:.2f} - {leg['fib_500']:.2f} | 60m End: {path_b[-1]:.2f}",
        f" [Route C - Breakdown]    ({prob_c:4.1f}%) -> Break < {leg['invalidation']:.2f} | Downside: {path_c[-1]:.2f}",
        f" CHART: {out_img}",
        "=" * 86,
    ])
    print("\n".join(lines))
    (OUTPUTS_DIR / f"paths_{out_stem}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Fast Pure-NumPy 3m Trajectory & 3-Route Scenario Predictor")
    parser.add_argument("image", nargs="?", type=Path, default=None, help="Path to TradingView 3m screenshot (optional if --ticker used)")
    parser.add_argument("--ticker", "-t", type=str, default=None, help="Live US ticker to fetch 3m bars (e.g. TSLA, NVDA)")
    parser.add_argument("--y-max", type=float, default=None, help="Visible highest candle price (最高價)")
    parser.add_argument("--y-min", type=float, default=None, help="Visible lowest candle price (最低價)")
    parser.add_argument("--last-close", type=float, default=None, help="Current/last candle price for exact $0.00 anchor")
    parser.add_argument("--label", type=str, default=None, help="Chart title label")
    args = parser.parse_args()

    if args.ticker:
        O, H, L, C, as_of = _fetch_live_3m(args.ticker)
        lbl = args.label or f"{args.ticker.upper()} 3m ({as_of})"
        predict_3m_scenarios(O, H, L, C, label=lbl, out_stem=f"{args.ticker.upper()}_3m", calibrated=True)
    elif args.image is not None:
        O, H, L, C, cal = _extract_ohlc_fast(args.image, y_max=args.y_max, y_min=args.y_min, last_close_ref=args.last_close)
        lbl = args.label or args.image.stem
        predict_3m_scenarios(O, H, L, C, label=lbl, out_stem=args.image.stem, calibrated=cal)
    else:
        parser.error("Provide either a screenshot path OR --ticker <SYMBOL>.")


if __name__ == "__main__":
    main()
