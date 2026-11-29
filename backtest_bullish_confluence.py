"""Comprehensive Backtest of Bullish Signal Confluence (多頭共振效應) on S&P 500 (2024-2026 OOS).

Tests whether simultaneous / near-simultaneous bullish signals (Short+Short, Chart+Short,
Chart+Chart, Total Signal Count 1/2/3/4+, and Dual-ML Consensus) create a genuine resonance
effect across:
  1. Event-Level Signal Statistics (Forward 5d/10d/20d returns + Stock Trade + 65Δ Call Option Trade)
  2. Specific Pattern-Pair Breakdown (Top & Bottom 2-pattern combinations)
  3. 100% Stock Portfolio Backtest (5-slot & 10-slot, Trail2.5x_CloseSL + 40d)
  4. Pure Option Portfolio Backtest (Single 65Δ Call & Smart Hybrid Call/Spread, 60 DTE, SPY Gate)
  5. Full $5,000 Plan B+C Smart Hybrid Account (70% Stock Core + 30% Option Satellite, Monthly Rebal)
"""

from __future__ import annotations

import json
import logging
import warnings
from collections import defaultdict
from dataclasses import dataclass

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analyze_ma_alignment_combos import _score_ml_probs
from backtest_10slot_portfolio import build_spy_gates
from backtest_dual_track_exit import run_dual_track_portfolio
from backtest_rr_exits import compute_structural_sl
from config import CHART_PATTERNS, DATA_DIR, MODELS_DIR, OUTPUTS_DIR, PLOTS_DIR, RAW_DATA_DIR, SHORT_TERM_PATTERNS, VAL_END
from features import REGIME_FEATURE_COLS, add_base_features, compute_atr
from patterns_chart import scan_chart_patterns_for_df
from patterns_short import detect_short_term_patterns
from simulate_5k_account import SINGLE_FEE, SPREAD_FEE, SPREAD_RT_SLIP, _price_pos, run_5k_simulation
from simulate_call_options import OPTION_RT_SPREAD, RISK_FREE_RATE, bs_call_price, strike_for_target_delta
from validate_sp500_and_ew import _equity_stats

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

BULL_SHORT_PATS = [k for k, v in SHORT_TERM_PATTERNS.items() if v["bias"] == 1]
BULL_CHART_PATS = [k for k, v in CHART_PATTERNS.items() if v["bias"] == 1]


def simulate_single_trade_stock_and_option(
    close_arr: np.ndarray,
    high_arr: np.ndarray,
    low_arr: np.ndarray,
    atr_arr: np.ndarray,
    iv_arr: np.ndarray,
    dates_arr: pd.DatetimeIndex,
    idx: int,
    pat: str,
    leg: str,
) -> tuple[float, float]:
    """Simulate 1 stock trade + 1 65Δ 60-DTE Call option trade from bar `idx` using Trail2.5x_CloseSL."""
    n = len(close_arr)
    if idx >= n - 2:
        return np.nan, np.nan
    px = float(close_arr[idx])
    atr = float(atr_arr[idx])
    iv0 = float(iv_arr[idx]) if np.isfinite(iv_arr[idx]) else 0.30
    if not (np.isfinite(px) and np.isfinite(atr) and px > 0 and atr > 0):
        return np.nan, np.nan

    sl_p = compute_structural_sl(pat, leg, px, atr, low_arr, idx)
    risk_r = max(px - sl_p, px * 0.02)
    stag_days = 40 if leg == "chart_long" else 7
    runner_r = 1.5 if leg == "chart_long" else 1.0
    max_days = 60 if leg == "chart_long" else 20

    # Option setup (65Δ Call, 60 DTE)
    T0 = 60.0 / 365.0
    k_long = strike_for_target_delta(px, T0, RISK_FREE_RATE, iv0, 0.65)
    opt_entry = bs_call_price(px, k_long, T0, RISK_FREE_RATE, iv0)
    expiry_dt = dates_arr[idx] + pd.Timedelta(days=60)

    best_h = px
    is_runner = False
    eff_sl = sl_p
    exit_i = min(idx + max_days, n - 1)
    opt_exit_i = exit_i
    opt_exited = False

    for j in range(idx + 1, min(idx + max_days + 1, n)):
        c = float(close_arr[j])
        h = float(high_arr[j])
        if not np.isfinite(c):
            continue
        days_held = j - idx
        cur_sl = eff_sl if not is_runner else max(eff_sl, best_h - 2.5 * atr)

        stock_exit = False
        if c <= cur_sl:
            stock_exit = True
        elif (not is_runner) and (c >= px + runner_r * risk_r):
            is_runner = True
            eff_sl = max(eff_sl, px)

        if (not stock_exit) and (not is_runner) and (days_held >= stag_days):
            stock_exit = True
        if (not stock_exit) and (days_held >= max_days):
            stock_exit = True

        best_h = max(best_h, h)

        cal_dte = (expiry_dt - dates_arr[j]).days
        if (not opt_exited) and (stock_exit or cal_dte <= 7):
            opt_exit_i = j
            opt_exited = True

        if stock_exit:
            exit_i = j
            break

    stock_ret = (float(close_arr[exit_i]) / px) - 1.0 - 0.0010  # 10bps RT cost

    if opt_entry > 0.10:
        c_opt = float(close_arr[opt_exit_i])
        iv_opt = float(iv_arr[opt_exit_i]) if np.isfinite(iv_arr[opt_exit_i]) else iv0
        T_rem = max((expiry_dt - dates_arr[opt_exit_i]).days, 0) / 365.0
        opt_exit = bs_call_price(c_opt, k_long, T_rem, RISK_FREE_RATE, iv_opt)
        hs = 0.5 * OPTION_RT_SPREAD
        cost = 100.0 * opt_entry * (1.0 + hs) + SINGLE_FEE
        proc = max(100.0 * opt_exit * (1.0 - hs) - SINGLE_FEE, 0.0)
        opt_ret = (proc / cost) - 1.0
    else:
        opt_ret = np.nan

    return stock_ret, opt_ret


def summarize_event_df(sub: pd.DataFrame, label: str) -> dict:
    """Compute deduplicated (5-bar cooldown per ticker) event statistics."""
    if sub.empty:
        return {"Group": label, "N": 0}
    sub = sub.sort_values(["ticker", "date"])
    # Deduplicate per ticker within 5 trading days
    kept_idx = []
    last_dt: dict[str, pd.Timestamp] = {}
    for idx_row, row in sub.iterrows():
        tk = row["ticker"]
        dt = row["date"]
        if tk not in last_dt or (dt - last_dt[tk]).days >= 7:
            kept_idx.append(idx_row)
            last_dt[tk] = dt
    d = sub.loc[kept_idx]
    n = len(d)
    if n == 0:
        return {"Group": label, "N": 0}

    s_ret = d["stock_trade_ret"].dropna().to_numpy(dtype=float)
    o_ret = d["opt_trade_ret"].dropna().to_numpy(dtype=float)

    def _pf(arr: np.ndarray) -> float:
        if len(arr) == 0:
            return 0.0
        gp = float(np.sum(arr[arr > 0]))
        gl = float(-np.sum(arr[arr < 0]))
        return round(gp / gl, 2) if gl > 1e-9 else 9.99

    return {
        "Group": label,
        "N": int(n),
        "Fwd5d%": round(float(d["fwd_5d"].mean()) * 100.0, 2),
        "Fwd10d%": round(float(d["fwd_10d"].mean()) * 100.0, 2),
        "Fwd20d%": round(float(d["fwd_20d"].mean()) * 100.0, 2),
        "Win20d%": round(float((d["fwd_20d"] > 0).mean()) * 100.0, 1),
        "StkAvg%": round(float(np.mean(s_ret)) * 100.0, 2) if len(s_ret) else 0.0,
        "StkWin%": round(float(np.mean(s_ret > 0)) * 100.0, 1) if len(s_ret) else 0.0,
        "StkPF": _pf(s_ret),
        "OptAvg%": round(float(np.mean(o_ret)) * 100.0, 2) if len(o_ret) else 0.0,
        "OptWin%": round(float(np.mean(o_ret > 0)) * 100.0, 1) if len(o_ret) else 0.0,
        "OptPF": _pf(o_ret),
    }


def main() -> None:
    spy_gates = build_spy_gates()
    spy_raw = pd.read_csv(RAW_DATA_DIR / "SPY.csv", index_col=0, parse_dates=True)
    all_dates = spy_gates.index[200:]
    val_end_ts = pd.Timestamp(VAL_END)
    test_dates = all_dates[all_dates > val_end_ts]

    sp500_data = pd.read_pickle(DATA_DIR / "sp500_ohlcv_2022_2026.pkl")
    short_meta_31 = joblib.load(MODELS_DIR / "short_term_return_meta.joblib")
    chart_meta_31 = joblib.load(MODELS_DIR / "chart_pattern_return_meta.joblib")
    short_meta_500 = joblib.load(MODELS_DIR / "sp500_short_term_return_meta.joblib")
    chart_meta_500 = joblib.load(MODELS_DIR / "sp500_chart_pattern_return_meta.joblib")

    panels = {"open": {}, "high": {}, "low": {}, "close": {}, "atr": {}}
    iv_dict = {}
    c_rows, s_rows = [], []

    # For fast per-ticker confluence lookup
    ticker_short_events: dict[str, pd.DataFrame] = {}
    ticker_chart_events: dict[str, pd.DataFrame] = {}

    logger.info("Scanning 499 S&P 500 stocks (stride=2 for chart, daily for all 9 short-term patterns)...")
    for t in sorted(sp500_data.keys()):
        raw = sp500_data[t]
        panels["open"][t] = raw["Open"]
        panels["high"][t] = raw["High"]
        panels["low"][t] = raw["Low"]
        panels["close"][t] = raw["Close"]
        panels["atr"][t] = compute_atr(raw, 14)

        rv20 = raw["Close"].pct_change().rolling(20, min_periods=10).std() * np.sqrt(252.0)
        iv_dict[t] = (rv20 * 1.15).clip(lower=0.15, upper=1.00)

        feat_df = add_base_features(raw, spy_df=spy_raw)
        c = raw["Close"]
        ma20 = c.rolling(20, min_periods=20).mean()
        ma60 = c.rolling(60, min_periods=60).mean()
        ma120 = c.rolling(120, min_periods=120).mean()
        ma_reg = pd.Series(
            np.where((ma20 > ma60) & (ma60 > ma120), "bull_ma",
                     np.where((ma120 > ma60) & (ma60 > ma20), "bear_ma", "neutral_ma")),
            index=raw.index,
        )

        # Short-term patterns (all 9 boolean columns!)
        s_df = detect_short_term_patterns(feat_df)
        pat_cols = [f"pat_{p}" for p in BULL_SHORT_PATS]
        s_oos = s_df[s_df.index > val_end_ts].copy()
        if not s_oos.empty:
            # Count distinct short bull patterns on same day, 3d rolling, 5d rolling
            bull_mat = s_oos[pat_cols].astype(int)
            n_short_same = bull_mat.sum(axis=1)
            n_short_3d = (bull_mat.rolling(3, min_periods=1).max() > 0).sum(axis=1)
            n_short_5d = (bull_mat.rolling(5, min_periods=1).max() > 0).sum(axis=1)

            s_oos["n_short_same"] = n_short_same
            s_oos["n_short_3d"] = n_short_3d
            s_oos["n_short_5d"] = n_short_5d
            s_oos["ma_regime"] = ma_reg.reindex(s_oos.index)
            ticker_short_events[t] = s_oos[pat_cols + ["short_pattern", "short_bias", "n_short_same", "n_short_3d", "n_short_5d", "ma_regime"]]

            s_pos = s_oos[s_oos["short_bias"] == 1].copy()
            if not s_pos.empty:
                # Record list of active short pats on same day
                active_same = []
                bm_vals = s_pos[pat_cols].to_numpy(dtype=int)
                for row_v in bm_vals:
                    active_same.append([BULL_SHORT_PATS[k] for k in range(len(BULL_SHORT_PATS)) if row_v[k] == 1])
                s_pos["active_short_pats"] = active_same
                s_pos["ticker"] = t
                s_pos["date"] = s_pos.index
                s_rows.append(s_pos.reset_index(drop=True))

        # Chart patterns (stride=2 for sharp confluence timing)
        oos_pos = np.where(feat_df.index > val_end_ts)[0]
        if len(oos_pos) > 0:
            min_hist = max(200, int(oos_pos[0]))
            c_df = scan_chart_patterns_for_df(feat_df, ticker=t, stride=2, min_history=min_hist)
            c_pos = c_df[c_df["chart_bias"] == 1].copy()
            if not c_pos.empty:
                c_pos["date"] = pd.to_datetime(c_pos["date"])
                reg_sub = feat_df[REGIME_FEATURE_COLS].copy()
                reg_sub["ma_regime"] = ma_reg
                reg_sub["date"] = reg_sub.index
                c_pos = c_pos.merge(reg_sub, on="date", how="left")
                c_rows.append(c_pos)
                ticker_chart_events[t] = c_pos[["date", "chart_pattern"]].copy()

    panel_dfs = {k: pd.DataFrame(v).sort_index() for k, v in panels.items()}
    iv_panel = pd.DataFrame(iv_dict).sort_index()
    c_all = pd.concat(c_rows, ignore_index=True)
    s_all = pd.concat(s_rows, ignore_index=True)
    logger.info(f"Extracted OOS bullish signals: {len(c_all):,} chart rows, {len(s_all):,} short-term rows.")

    # Score BOTH ML models (A1 = 31-stock, B2 = 500-stock)
    c_all["ml_b2"] = _score_ml_probs(c_all, chart_meta_500, "chart_pattern", "chart_bias")
    c_all["ml_a1"] = _score_ml_probs(c_all, chart_meta_31, "chart_pattern", "chart_bias")
    s_all["ml_b2"] = _score_ml_probs(s_all, short_meta_500, "short_pattern", "short_bias")
    s_all["ml_a1"] = _score_ml_probs(s_all, short_meta_31, "short_pattern", "short_bias")

    # =========================================================================
    # Annotate Confluence Features on BOTH c_all and s_all
    # =========================================================================
    logger.info("Computing cross-timeframe and multi-signal confluence tags...")
    # Build fast lookup maps per ticker: date -> (n_short_same, n_short_3d, n_short_5d, short_pat_5d_set)
    # and date -> (n_chart_5d, n_chart_10d, chart_pat_5d_set)
    chart_lookup: dict[str, dict[pd.Timestamp, tuple[int, int, str]]] = {}
    for t, cdf in ticker_chart_events.items():
        dts = cdf["date"].to_list()
        pats = cdf["chart_pattern"].to_list()
        # Map every trading date of ticker t (from short events index) to recent chart patterns
        if t not in ticker_short_events:
            continue
        t_idx = ticker_short_events[t].index
        pos_map = {d: i for i, d in enumerate(t_idx)}
        c_pos_list = [(pos_map[d], p) for d, p in zip(dts, pats) if d in pos_map]
        t_map = {}
        for d_i, dt in enumerate(t_idx):
            p5 = {p for ci, p in c_pos_list if 0 <= (d_i - ci) <= 4}
            p10 = {p for ci, p in c_pos_list if 0 <= (d_i - ci) <= 9}
            same_p = [p for ci, p in c_pos_list if ci == d_i]
            t_map[dt] = (len(p5), len(p10), same_p[0] if same_p else (next(iter(p5)) if p5 else "none"))
        chart_lookup[t] = t_map

    # Enrich c_all with short-term confluence & multi-chart confluence
    c_n_short_same, c_n_short_3d, c_n_short_5d, c_n_chart_10d, c_recent_short_pat = [], [], [], [], []
    for row in c_all.itertuples(index=False):
        t, dt = row.ticker, row.date
        sdf = ticker_short_events.get(t)
        if sdf is not None and dt in sdf.index:
            sr = sdf.loc[dt]
            c_n_short_same.append(int(sr["n_short_same"]))
            c_n_short_3d.append(int(sr["n_short_3d"]))
            c_n_short_5d.append(int(sr["n_short_5d"]))
            # Find most recent short bull pattern in last 5 bars
            loc_i = sdf.index.get_loc(dt)
            sub_s = sdf.iloc[max(0, loc_i - 4) : loc_i + 1]
            sub_b = sub_s[sub_s["short_bias"] == 1]
            c_recent_short_pat.append(str(sub_b["short_pattern"].iloc[-1]) if not sub_b.empty else "none")
        else:
            c_n_short_same.append(0)
            c_n_short_3d.append(0)
            c_n_short_5d.append(0)
            c_recent_short_pat.append("none")
        cl = chart_lookup.get(t, {}).get(dt, (1, 1, row.chart_pattern))
        c_n_chart_10d.append(int(cl[1]))

    c_all["n_short_same"] = c_n_short_same
    c_all["n_short_3d"] = c_n_short_3d
    c_all["n_short_5d"] = c_n_short_5d
    c_all["n_chart_10d"] = c_n_chart_10d
    c_all["recent_short_pat"] = c_recent_short_pat
    c_all["is_cross_0d"] = c_all["n_short_same"] >= 1
    c_all["is_cross_3d"] = c_all["n_short_3d"] >= 1
    c_all["is_cross_5d"] = c_all["n_short_5d"] >= 1
    c_all["is_multi_chart"] = c_all["n_chart_10d"] >= 2
    c_all["total_signals_5d"] = 1 + c_all["n_short_5d"] + (c_all["n_chart_10d"] - 1).clip(lower=0)
    c_all["dual_ml_agree"] = (c_all["ml_b2"] >= 0.52) & (c_all["ml_a1"] >= 0.52)

    # Enrich s_all with chart confluence
    s_n_chart_5d, s_n_chart_10d, s_recent_chart_pat = [], [], []
    for row in s_all.itertuples(index=False):
        cl = chart_lookup.get(row.ticker, {}).get(row.date, (0, 0, "none"))
        s_n_chart_5d.append(int(cl[0]))
        s_n_chart_10d.append(int(cl[1]))
        s_recent_chart_pat.append(str(cl[2]))

    s_all["n_chart_5d"] = s_n_chart_5d
    s_all["n_chart_10d"] = s_n_chart_10d
    s_all["recent_chart_pat"] = s_recent_chart_pat
    s_all["is_cross_5d"] = s_all["n_chart_5d"] >= 1
    s_all["is_multi_short_0d"] = s_all["n_short_same"] >= 2
    s_all["is_multi_short_3d"] = s_all["n_short_3d"] >= 2
    s_all["is_multi_short_5d_3p"] = s_all["n_short_5d"] >= 3
    s_all["total_signals_5d"] = s_all["n_short_5d"] + s_all["n_chart_5d"]
    s_all["dual_ml_agree"] = (s_all["ml_b2"] >= 0.52) & (s_all["ml_a1"] >= 0.52)

    # =========================================================================
    # PART 1: Event-Level Signal Resonance Study (Forward Ret + Stock + Option)
    # =========================================================================
    logger.info("Simulating event-level Stock & 65Δ Option trades for all signals...")
    full_dates = panel_dfs["close"].index
    date_to_idx = {d: i for i, d in enumerate(full_dates)}
    c_arrs = {t: panel_dfs["close"][t].to_numpy(dtype=float) for t in panel_dfs["close"].columns}
    h_arrs = {t: panel_dfs["high"][t].to_numpy(dtype=float) for t in panel_dfs["high"].columns}
    l_arrs = {t: panel_dfs["low"][t].to_numpy(dtype=float) for t in panel_dfs["low"].columns}
    a_arrs = {t: panel_dfs["atr"][t].to_numpy(dtype=float) for t in panel_dfs["atr"].columns}
    iv_arrs = {t: iv_panel[t].to_numpy(dtype=float) for t in iv_panel.columns}

    def _attach_trade_outcomes(df_sig: pd.DataFrame, pat_col: str, leg: str) -> pd.DataFrame:
        f5, f10, f20, s_tr, o_tr = [], [], [], [], []
        n_tot = len(full_dates)
        for row in df_sig.itertuples(index=False):
            t, dt = row.ticker, row.date
            i = date_to_idx.get(dt, -1)
            if i < 0 or t not in c_arrs:
                f5.append(np.nan); f10.append(np.nan); f20.append(np.nan)
                s_tr.append(np.nan); o_tr.append(np.nan)
                continue
            ca = c_arrs[t]
            px = ca[i]
            f5.append((ca[i + 5] / px - 1.0) if (i + 5 < n_tot and np.isfinite(ca[i + 5])) else np.nan)
            f10.append((ca[i + 10] / px - 1.0) if (i + 10 < n_tot and np.isfinite(ca[i + 10])) else np.nan)
            f20.append((ca[i + 20] / px - 1.0) if (i + 20 < n_tot and np.isfinite(ca[i + 20])) else np.nan)
            sr, orr = simulate_single_trade_stock_and_option(
                ca, h_arrs[t], l_arrs[t], a_arrs[t], iv_arrs[t], full_dates, i, getattr(row, pat_col), leg
            )
            s_tr.append(sr)
            o_tr.append(orr)
        out = df_sig.copy()
        out["fwd_5d"] = f5
        out["fwd_10d"] = f10
        out["fwd_20d"] = f20
        out["stock_trade_ret"] = s_tr
        out["opt_trade_ret"] = o_tr
        return out

    c_eval = _attach_trade_outcomes(c_all, "chart_pattern", "chart_long")
    s_eval = _attach_trade_outcomes(s_all, "short_pattern", "short_long")

    # Unified signal table for total-count & cross-category comparison
    event_groups = [
        ("1. Short Only (Single, no Chart)", s_eval[(s_eval["n_short_5d"] == 1) & (s_eval["n_chart_5d"] == 0)]),
        ("2. Multi-Short Same-Day (>=2 Short, Δt=0)", s_eval[s_eval["is_multi_short_0d"]]),
        ("3. Multi-Short 3d Cluster (>=2 Short in 3d)", s_eval[s_eval["is_multi_short_3d"]]),
        ("4. Multi-Short 5d Cluster (>=3 Short in 5d)", s_eval[s_eval["is_multi_short_5d_3p"]]),
        ("5. Chart Only (Single Chart, no Short 5d)", c_eval[(c_eval["n_short_5d"] == 0) & (c_eval["n_chart_10d"] == 1)]),
        ("6. Multi-Chart 10d (>=2 Chart pats in 10d)", c_eval[c_eval["is_multi_chart"]]),
        ("7. Cross-TF Same-Day (Chart + Short, Δt=0)", c_eval[c_eval["is_cross_0d"]]),
        ("8. Cross-TF 3d (Chart + Short within 3d)", c_eval[c_eval["is_cross_3d"]]),
        ("9. Cross-TF 5d (Chart + Short within 5d)", c_eval[c_eval["is_cross_5d"]]),
        ("10. Cross-TF + Multi-Short (Chart + >=2 Short)", c_eval[c_eval["n_short_5d"] >= 2]),
        ("11. Cross-TF 5d + Neutral/Bear MA (Low Base)", c_eval[c_eval["is_cross_5d"] & c_eval["ma_regime"].isin(["neutral_ma", "bear_ma"])]),
        ("12. Cross-TF 5d + Bull MA (High Trend)", c_eval[c_eval["is_cross_5d"] & (c_eval["ma_regime"] == "bull_ma")]),
        ("13. Cross-TF 5d + Dual ML Agree (A1&B2>=0.52)", c_eval[c_eval["is_cross_5d"] & c_eval["dual_ml_agree"]]),
        ("14. Chart Only + Dual ML Agree (A1&B2>=0.52)", c_eval[(c_eval["n_short_5d"] == 0) & c_eval["dual_ml_agree"]]),
    ]
    stat_rows = [summarize_event_df(sub, lbl) for lbl, sub in event_groups]
    stat_df = pd.DataFrame(stat_rows)
    print("\n=== PART 1A: SIGNAL-LEVEL RESONANCE STUDY (499 S&P 500 STOCKS, 2024-2026 OOS) ===")
    print(stat_df.to_string(index=False))

    # Signal count scaling (1 vs 2 vs 3 vs >=4 bullish signals within 5d)
    u_cols = ["ticker", "date", "total_signals_5d", "fwd_5d", "fwd_10d", "fwd_20d", "stock_trade_ret", "opt_trade_ret"]
    # Keep Chart row if both exist on same (ticker, date)
    c_u = c_eval[u_cols].copy()
    c_u["prio"] = 1
    s_u = s_eval[u_cols].copy()
    s_u["prio"] = 0
    u_all = pd.concat([c_u, s_u], ignore_index=True).sort_values("prio", ascending=False).drop_duplicates(["ticker", "date"])
    cnt_rows = [
        summarize_event_df(u_all[u_all["total_signals_5d"] == 1], "Count = 1 Signal"),
        summarize_event_df(u_all[u_all["total_signals_5d"] == 2], "Count = 2 Signals"),
        summarize_event_df(u_all[u_all["total_signals_5d"] == 3], "Count = 3 Signals"),
        summarize_event_df(u_all[u_all["total_signals_5d"] >= 4], "Count >= 4 Signals"),
    ]
    cnt_df = pd.DataFrame(cnt_rows)
    print("\n=== PART 1B: SIGNAL COUNT SCALING (TOTAL DISTINCT BULL SIGNALS IN 5D) ===")
    print(cnt_df.to_string(index=False))

    # Specific 2-pattern combinations (Chart + Short within 5d, and Short + Short same day)
    pair_rows = []
    # Chart + Short pairs
    cs_sub = c_eval[c_eval["recent_short_pat"] != "none"].copy()
    cs_sub["pair"] = cs_sub["chart_pattern"] + " + " + cs_sub["recent_short_pat"]
    for pair_name, g in cs_sub.groupby("pair"):
        if len(g) >= 50:
            r = summarize_event_df(g, f"[C+S] {pair_name}")
            if r["N"] >= 35:
                pair_rows.append(r)

    # Short + Short same-day pairs
    ss_records = []
    for row in s_eval[s_eval["n_short_same"] >= 2].itertuples(index=False):
        ap = sorted(row.active_short_pats)
        for i1 in range(len(ap)):
            for i2 in range(i1 + 1, len(ap)):
                ss_records.append({
                    "pair": f"{ap[i1]} + {ap[i2]}",
                    "ticker": row.ticker,
                    "date": row.date,
                    "fwd_5d": row.fwd_5d,
                    "fwd_10d": row.fwd_10d,
                    "fwd_20d": row.fwd_20d,
                    "stock_trade_ret": row.stock_trade_ret,
                    "opt_trade_ret": row.opt_trade_ret,
                })
    if ss_records:
        ss_df = pd.DataFrame(ss_records)
        for pair_name, g in ss_df.groupby("pair"):
            if len(g) >= 50:
                r = summarize_event_df(g, f"[S+S] {pair_name}")
                if r["N"] >= 35:
                    pair_rows.append(r)

    pair_df = pd.DataFrame(pair_rows).sort_values("OptAvg%", ascending=False) if pair_rows else pd.DataFrame()
    if not pair_df.empty:
        print("\n=== PART 1C: TOP 10 SPECIFIC PATTERN COMBINATIONS (BY OPTION AVG RET, N>=35) ===")
        print(pair_df.head(10).to_string(index=False))
        print("\n=== PART 1C: BOTTOM 5 SPECIFIC PATTERN COMBINATIONS (N>=35) ===")
        print(pair_df.tail(5).to_string(index=False))

    # =========================================================================
    # Helper to build daily candidate maps for Portfolio & Option Backtests
    # =========================================================================
    def _build_maps(mode: str, ml_col: str) -> tuple[dict, dict]:
        cp = c_all.copy()
        sp = s_all.copy()
        cp["ml_prob"] = cp[ml_col]
        sp["ml_prob"] = sp[ml_col]
        ma_bonus_c = 0.15 * cp["ma_regime"].isin(["neutral_ma", "bear_ma"]).astype(int)

        if mode == "baseline":
            cp["rank_score"] = cp["ml_prob"] + ma_bonus_c
            sp["rank_score"] = sp["ml_prob"]
        elif mode == "conf_boost":
            # Soft resonance boost: prioritize confluent setups without starving slots
            c_boost = (
                0.10 * cp["is_cross_5d"].astype(float)
                + 0.05 * cp["is_cross_0d"].astype(float)
                + 0.06 * cp["is_multi_chart"].astype(float)
            )
            s_boost = (
                0.10 * sp["is_cross_5d"].astype(float)
                + 0.08 * sp["is_multi_short_3d"].astype(float)
                + 0.04 * sp["is_multi_short_0d"].astype(float)
            )
            cp["rank_score"] = cp["ml_prob"] + ma_bonus_c + c_boost
            sp["rank_score"] = sp["ml_prob"] + s_boost
        elif mode == "dual_ml_conf_boost":
            c_boost = (
                0.10 * cp["is_cross_5d"].astype(float)
                + 0.06 * cp["is_multi_chart"].astype(float)
                + 0.08 * cp["dual_ml_agree"].astype(float)
            )
            s_boost = (
                0.10 * sp["is_cross_5d"].astype(float)
                + 0.08 * sp["is_multi_short_3d"].astype(float)
                + 0.08 * sp["dual_ml_agree"].astype(float)
            )
            cp["rank_score"] = 0.5 * (cp["ml_b2"] + cp["ml_a1"]) + ma_bonus_c + c_boost
            sp["rank_score"] = 0.5 * (sp["ml_b2"] + sp["ml_a1"]) + s_boost
        elif mode == "strict_cross_5d":
            cp = cp[cp["is_cross_5d"]].copy()
            sp = sp[sp["is_cross_5d"]].copy()
            cp["rank_score"] = cp["ml_prob"] + ma_bonus_c
            sp["rank_score"] = sp["ml_prob"]
        elif mode == "strict_multi_short_3d":
            cp = cp.iloc[0:0].copy()
            sp = sp[sp["is_multi_short_3d"]].copy()
            cp["rank_score"] = pd.Series(dtype=float)
            sp["rank_score"] = sp["ml_prob"] + 0.05 * sp["is_multi_short_0d"].astype(float)
        elif mode == "strict_multi_chart_10d":
            cp = cp[cp["is_multi_chart"]].copy()
            sp = sp.iloc[0:0].copy()
            cp["rank_score"] = cp["ml_prob"] + ma_bonus_c
            sp["rank_score"] = pd.Series(dtype=float)
        elif mode == "strict_any_conf":
            cp = cp[cp["is_cross_5d"] | cp["is_multi_chart"]].copy()
            sp = sp[sp["is_cross_5d"] | sp["is_multi_short_3d"]].copy()
            cp["rank_score"] = cp["ml_prob"] + ma_bonus_c + 0.05 * cp["is_cross_5d"].astype(float)
            sp["rank_score"] = sp["ml_prob"] + 0.05 * sp["is_cross_5d"].astype(float)
        else:
            raise ValueError(mode)

        cm = {
            pd.Timestamp(dt): g.sort_values("rank_score", ascending=False)[
                ["ticker", "chart_pattern", "ma_regime", "ml_prob", "rank_score"]
            ].to_dict("records")
            for dt, g in cp.groupby("date")
        } if not cp.empty else {}
        sm = {
            pd.Timestamp(dt): g.sort_values("rank_score", ascending=False)[
                ["ticker", "short_pattern", "ma_regime", "ml_prob", "rank_score"]
            ].to_dict("records")
            for dt, g in sp.groupby("date")
        } if not sp.empty else {}
        return cm, sm

    # =========================================================================
    # PART 2: 100% STOCK PORTFOLIO BACKTEST (5-Slot & 10-Slot, S&P 500 OOS)
    # =========================================================================
    logger.info("Running Part 2: 100% Stock Portfolio Backtests...")
    kw_stock = dict(close_only_sl=True, stagnation_days_chart=40, runner_r=1.5, tp_r=None, trail_atr=2.5)
    modes = [
        ("Baseline_B2", "baseline", "ml_b2"),
        ("ConfBoost_B2", "conf_boost", "ml_b2"),
        ("DualML_ConfBoost", "dual_ml_conf_boost", "ml_b2"),
        ("Strict_AnyConf_B2", "strict_any_conf", "ml_b2"),
        ("Strict_CrossTF5d_B2", "strict_cross_5d", "ml_b2"),
        ("Strict_MultiShort3d_B2", "strict_multi_short_3d", "ml_b2"),
        ("Strict_MultiChart10d_B2", "strict_multi_chart_10d", "ml_b2"),
    ]

    stock_rows = []
    stock_curves_5 = {}
    maps_b2_cache = {}
    for name, mode, ml_col in modes:
        cm, sm = _build_maps(mode, ml_col)
        maps_b2_cache[name] = (cm, sm)
        for slots in (5, 10):
            if slots == 10 and name not in ("Baseline_B2", "ConfBoost_B2", "DualML_ConfBoost", "Strict_AnyConf_B2"):
                continue
            eq, st = run_dual_track_portfolio(
                test_dates, panel_dfs, spy_gates, cm, sm, use_spy_gate=False, max_slots=slots, **kw_stock
            )
            eq_st = _equity_stats(eq)
            if slots == 5:
                stock_curves_5[name] = (eq, eq_st)
            stock_rows.append({
                "Strategy": f"{name} ({slots}sl)",
                "Trades": st.get("n_trades", 0),
                "Win%": round(st.get("win_rate_pct", 0.0), 1),
                "AnnRet%": eq_st["ann_ret_pct"],
                "Sharpe": eq_st["sharpe"],
                "MaxDD%": eq_st["max_dd_pct"],
                "Calmar": eq_st["calmar"],
                "End_5K": f"${5000.0 * eq.iloc[-1]:,.0f}",
            })

    stock_df = pd.DataFrame(stock_rows)
    print("\n=== PART 2: 100% STOCK PORTFOLIO BACKTEST (S&P 500 OOS 2024-2026) ===")
    print(stock_df.to_string(index=False))

    # =========================================================================
    # PART 3A: PURE OPTION PORTFOLIO BACKTEST (100% Option, $5K, 2-slot, SPY Gate)
    # =========================================================================
    logger.info("Running Part 3A: Pure Option Portfolio Backtests (Single Call & Smart Hybrid)...")
    opt_modes = [
        ("Opt_Baseline_A1", "baseline", "ml_a1"),
        ("Opt_ConfBoost_A1", "conf_boost", "ml_a1"),
        ("Opt_DualML_ConfBoost", "dual_ml_conf_boost", "ml_a1"),
        ("Opt_Strict_AnyConf_A1", "strict_any_conf", "ml_a1"),
        ("Opt_Strict_CrossTF5d_A1", "strict_cross_5d", "ml_a1"),
        ("Opt_Strict_MultiShort3d_A1", "strict_multi_short_3d", "ml_a1"),
    ]
    maps_a1_cache = {}
    opt_rows = []
    opt_hybrid_curves = {}
    flat_core = pd.Series(1.0, index=test_dates)

    for name, mode, ml_col in opt_modes:
        cm, sm = _build_maps(mode, ml_col)
        maps_a1_cache[name] = (cm, sm)
        for otype, omode in [("Single65Δ", "single"), ("HybridBC", "hybrid")]:
            eq_d, st = run_5k_simulation(
                test_dates, panel_dfs, iv_panel, spy_gates, flat_core, cm, sm,
                option_mode=omode, opt_slots=2, long_delta=0.65, short_delta=0.25,
                dte_days=60, initial_capital=5_000.0, w_core=0.0, monthly_rebal=False,
            )
            if omode == "hybrid":
                opt_hybrid_curves[name] = (eq_d, st)
            opt_rows.append({
                "OptionStrategy": f"{name} [{otype}]",
                "Trades": st["opt_trades"],
                "Sgl/Sprd": f"{st['n_single']}/{st['n_spread']}",
                "Win%": st["opt_win_rate"],
                "AnnRet%": st["ann_ret_pct"],
                "Sharpe": st["sharpe"],
                "MaxDD%": st["max_dd_pct"],
                "Calmar": st["calmar"],
                "End_5K": f"${st['final_dollars']:,.0f}",
            })

    opt_df = pd.DataFrame(opt_rows)
    print("\n=== PART 3A: 100% OPTION PORTFOLIO BACKTEST ($5K, 2-SLOT, SPY GATE, 2024-2026 OOS) ===")
    print(opt_df.to_string(index=False))

    # =========================================================================
    # PART 3B: FULL $5,000 PLAN B+C SMART HYBRID (70% STOCK CORE + 30% OPTION)
    # =========================================================================
    logger.info("Running Part 3B: Full $5,000 Plan B+C Smart Hybrid Comparisons...")
    hybrid_combos = [
        ("1. Current Champion (Base Core + Base Opt)", "Baseline_B2", "Opt_Baseline_A1"),
        ("2. ConfBoost Core + ConfBoost Opt", "ConfBoost_B2", "Opt_ConfBoost_A1"),
        ("3. DualML+ConfBoost (Core + Opt)", "DualML_ConfBoost", "Opt_DualML_ConfBoost"),
        ("4. Base Core + Strict AnyConf Opt", "Baseline_B2", "Opt_Strict_AnyConf_A1"),
        ("5. ConfBoost Core + Strict CrossTF Opt", "ConfBoost_B2", "Opt_Strict_CrossTF5d_A1"),
        ("6. Strict AnyConf Core + Strict AnyConf Opt", "Strict_AnyConf_B2", "Opt_Strict_AnyConf_A1"),
        ("7. Base Core + Strict MultiShort Opt", "Baseline_B2", "Opt_Strict_MultiShort3d_A1"),
    ]
    hyb_rows = []
    hyb_curves = {}
    for label, core_k, opt_k in hybrid_combos:
        eq_core_unit = stock_curves_5[core_k][0]
        cm_o, sm_o = maps_a1_cache[opt_k]
        eq_d, st = run_5k_simulation(
            test_dates, panel_dfs, iv_panel, spy_gates, eq_core_unit, cm_o, sm_o,
            option_mode="hybrid", opt_slots=2, long_delta=0.65, short_delta=0.25,
            dte_days=60, initial_capital=5_000.0, w_core=0.70, monthly_rebal=True,
        )
        hyb_curves[label] = (eq_d, st)
        hyb_rows.append({
            "PlanBC_Combo": label,
            "OptTrd": st["opt_trades"],
            "OptWin%": st["opt_win_rate"],
            "AnnRet%": st["ann_ret_pct"],
            "Sharpe": st["sharpe"],
            "MaxDD%": st["max_dd_pct"],
            "Calmar": st["calmar"],
            "Final_USD": f"${st['final_dollars']:,.0f}",
        })

    hyb_df = pd.DataFrame(hyb_rows)
    print("\n=== PART 3B: FULL $5,000 PLAN B+C SMART HYBRID (70% CORE + 30% OPTION, 2024-2026 OOS) ===")
    print(hyb_df.to_string(index=False))

    # =========================================================================
    # Save JSON Results & Generate Two Publication-Ready Summary Charts
    # =========================================================================
    out_json = {
        "signal_stats": stat_rows,
        "count_scaling": cnt_rows,
        "top_pairs": pair_df.head(15).to_dict("records") if not pair_df.empty else [],
        "bottom_pairs": pair_df.tail(5).to_dict("records") if not pair_df.empty else [],
        "stock_portfolios": stock_rows,
        "option_portfolios": opt_rows,
        "hybrid_5k": hyb_rows,
    }
    (OUTPUTS_DIR / "bullish_confluence_results.json").write_text(
        json.dumps(out_json, indent=2), encoding="utf-8"
    )

    # --- Plot 1: Signal-Level Resonance Effect ---
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.2))
    # Left panel: Stock vs Option Avg Trade Return across confluence types
    plot_s = stat_df[stat_df["N"] >= 20].copy()
    y_pos = np.arange(len(plot_s))
    ax = axes[0]
    ax.barh(y_pos - 0.18, plot_s["StkAvg%"], height=0.34, color="#1e88e5", label="Stock Trade Avg %")
    ax.barh(y_pos + 0.18, plot_s["OptAvg%"] / 5.0, height=0.34, color="#fb8c00", label="65Δ Call Avg % (scaled /5)")
    ax.axvline(0, color="#424242", lw=0.9)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"{r['Group']} (n={r['N']})" for _, r in plot_s.iterrows()], fontsize=8.0)
    ax.invert_yaxis()
    ax.set_xlabel("Average Trade Return % (Option bar scaled by 1/5 for visual comparison)")
    ax.set_title("Signal-Level Resonance: Stock vs 65Δ Call Option Avg Return", fontsize=10.5, fontweight="bold")
    ax.grid(True, axis="x", alpha=0.3)
    ax.legend(loc="lower right", fontsize=8.0)

    # Right panel: Signal Count Scaling (1 vs 2 vs 3 vs >=4)
    ax2 = axes[1]
    x_c = np.arange(len(cnt_df))
    w = 0.28
    ax2.bar(x_c - w, cnt_df["StkAvg%"], width=w, color="#1e88e5", label="Stock Avg %")
    ax2.bar(x_c, cnt_df["OptAvg%"] / 5.0, width=w, color="#fb8c00", label="Option Avg % (/5)")
    ax2.bar(x_c + w, cnt_df["StkPF"], width=w, color="#2e7d32", label="Stock Profit Factor")
    for idx_b, r in cnt_df.iterrows():
        ax2.text(idx_b - w, r["StkAvg%"] + 0.1, f"{r['StkAvg%']:+.1f}%", ha="center", va="bottom", fontsize=7.5)
        ax2.text(idx_b, r["OptAvg%"] / 5.0 + 0.1, f"{r['OptAvg%']:+.1f}%", ha="center", va="bottom", fontsize=7.5, color="#e65100")
        ax2.text(idx_b + w, r["StkPF"] + 0.08, f"PF {r['StkPF']:.2f}", ha="center", va="bottom", fontsize=7.5, color="#1b5e20")
    ax2.set_xticks(x_c)
    ax2.set_xticklabels([f"{r['Group']}\n(n={r['N']})" for _, r in cnt_df.iterrows()], fontsize=8.5)
    ax2.axhline(0, color="#424242", lw=0.8)
    ax2.set_title("Resonance Scaling by Number of Distinct Bullish Signals (5d Window)", fontsize=10.5, fontweight="bold")
    ax2.grid(True, axis="y", alpha=0.3)
    ax2.legend(loc="upper left", fontsize=8.0)

    plt.tight_layout()
    p1 = PLOTS_DIR / "confluence_signal_stats.png"
    plt.savefig(p1, dpi=160, bbox_inches="tight")
    plt.close(fig)

    # --- Plot 2: 3-Panel Portfolio Equity Curves (Stock, Pure Option, $5K Plan B+C) ---
    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.6))
    pal = ["#212121", "#1e88e5", "#2e7d32", "#8e24aa", "#fb8c00", "#d81b60", "#00897b"]

    # Panel A: 100% Stock 5-Slot
    ax = axes[0]
    for (name, (eq, st)), col in zip(stock_curves_5.items(), pal):
        ax.plot(eq.index, 5000.0 * eq, color=col, lw=2.0 if "Baseline" in name or "ConfBoost" in name else 1.5,
                label=f"{name} | {st['ann_ret_pct']:+.1f}% Shp {st['sharpe']:.2f}")
    ax.set_title("A. 100% Stock Portfolio (5-Slot, USD 5,000)", fontsize=10, fontweight="bold")
    ax.set_ylabel("Portfolio Value (USD)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", fontsize=7.0)
    ax.tick_params(axis="x", rotation=22)

    # Panel B: 100% Option Hybrid (SPY Gate)
    ax = axes[1]
    for (name, (eq_d, st)), col in zip(opt_hybrid_curves.items(), pal):
        ax.plot(eq_d.index, eq_d, color=col, lw=2.0 if "Baseline" in name or "ConfBoost" in name else 1.5,
                label=f"{name} | {st['ann_ret_pct']:+.1f}% Shp {st['sharpe']:.2f}")
    ax.set_title("B. 100% Option Smart Hybrid (2-Slot, SPY Gate)", fontsize=10, fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", fontsize=7.0)
    ax.tick_params(axis="x", rotation=22)

    # Panel C: Full $5K Plan B+C 70/30 Hybrid
    ax = axes[2]
    for (label, (eq_d, st)), col in zip(hyb_curves.items(), pal):
        short_lbl = label.split(" (")[0] if len(label) > 34 else label
        ax.plot(eq_d.index, eq_d, color=col, lw=2.2 if "1." in label or "2." in label or "3." in label else 1.5,
                label=f"{short_lbl} | USD {st['final_dollars']:,.0f} (Shp {st['sharpe']:.2f})")
    ax.set_title("C. Full USD 5,000 Plan B+C (70% Core + 30% Opt)", fontsize=10, fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", fontsize=7.0)
    ax.tick_params(axis="x", rotation=22)

    plt.tight_layout()
    p2 = PLOTS_DIR / "confluence_portfolio_equity.png"
    plt.savefig(p2, dpi=160, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved confluence charts -> {p1} and {p2}")


if __name__ == "__main__":
    main()
