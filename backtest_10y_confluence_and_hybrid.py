"""10-Year Full-Cycle Backtest (2016-2026) on 498 S&P 500 Stocks:
Bullish Confluence Resonance + 100% Stock + $5,000 Plan B+C Smart Hybrid (70/30).

Includes:
  - Parallel 6-worker scanning of 498 S&P 500 stocks (2016-01-01 to 2026-11-25)
  - Reverse-OOS validation of Golden vs Trap resonance pairs on 2016-2023 (separate from 2024-2026)
  - 10-Year 100% Stock Portfolios (5-slot & 10-slot)
  - 10-Year $5,000 Plan B+C Smart Hybrid (Old Champion vs Upgraded Golden+NoTrap Bot vs DualML+ConfBoost)
  - Year-by-Year Return Table (2016-2026: covers 2018, 2020 COVID, 2022 Bear, 2024-2026 OOS)
"""
from __future__ import annotations

import json
import logging
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analyze_ma_alignment_combos import _score_ml_probs
from backtest_10slot_portfolio import build_spy_gates
from backtest_bullish_confluence import BULL_SHORT_PATS, simulate_single_trade_stock_and_option, summarize_event_df
from backtest_dual_track_exit import run_dual_track_portfolio
from config import DATA_DIR, MODELS_DIR, OUTPUTS_DIR, PLOTS_DIR, RAW_DATA_DIR, VAL_END
from features import REGIME_FEATURE_COLS, add_base_features, compute_atr
from patterns_chart import scan_chart_patterns_for_df
from patterns_short import detect_short_term_patterns
from simulate_5k_account import run_5k_simulation
from validate_sp500_and_ew import _equity_stats
from verify_upgrade_7030 import GOLDEN_CS_PAIRS, TRAP_CS_PAIRS

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

START_10Y = pd.Timestamp("2016-01-01")


def _process_one_ticker(args: tuple[str, pd.DataFrame, pd.DataFrame]) -> dict:
    """Worker function for parallel scanning of one ticker over 2016-2026."""
    t, raw, spy_raw = args
    atr = compute_atr(raw, 14)
    rv20 = raw["Close"].pct_change().rolling(20, min_periods=10).std() * np.sqrt(252.0)
    iv = (rv20 * 1.15).clip(lower=0.15, upper=1.00)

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

    s_df = detect_short_term_patterns(feat_df)
    pat_cols = [f"pat_{p}" for p in BULL_SHORT_PATS]
    s_10y = s_df[s_df.index >= START_10Y].copy()
    s_pos = pd.DataFrame()
    s_meta_tbl = pd.DataFrame()
    if not s_10y.empty:
        bull_mat = s_10y[pat_cols].astype(int)
        s_10y["n_short_same"] = bull_mat.sum(axis=1)
        s_10y["n_short_3d"] = (bull_mat.rolling(3, min_periods=1).max() > 0).sum(axis=1)
        s_10y["n_short_5d"] = (bull_mat.rolling(5, min_periods=1).max() > 0).sum(axis=1)
        s_10y["ma_regime"] = ma_reg.reindex(s_10y.index)
        s_meta_tbl = s_10y[["short_pattern", "short_bias", "n_short_same", "n_short_3d", "n_short_5d"]].copy()

        s_pos = s_10y[s_10y["short_bias"] == 1].copy()
        if not s_pos.empty:
            s_pos["ticker"] = t
            s_pos["date"] = s_pos.index
            s_pos = s_pos.reset_index(drop=True)

    c_pos = pd.DataFrame()
    pos_10y = np.where(feat_df.index >= START_10Y)[0]
    if len(pos_10y) > 0:
        min_hist = max(200, int(pos_10y[0]))
        c_df = scan_chart_patterns_for_df(feat_df, ticker=t, stride=3, min_history=min_hist)
        c_pos = c_df[c_df["chart_bias"] == 1].copy()
        if not c_pos.empty:
            c_pos["date"] = pd.to_datetime(c_pos["date"])
            reg_sub = feat_df[REGIME_FEATURE_COLS].copy()
            reg_sub["ma_regime"] = ma_reg
            reg_sub["date"] = reg_sub.index
            c_pos = c_pos.merge(reg_sub, on="date", how="left")

    # Precompute cross-TF and multi-chart flags inside worker for speed
    if not c_pos.empty and not s_meta_tbl.empty:
        t_idx = s_meta_tbl.index
        pos_map = {d: i for i, d in enumerate(t_idx)}
        c_dates = c_pos["date"].to_list()
        c_pats = c_pos["chart_pattern"].to_list()
        c_pos_list = [(pos_map[d], p) for d, p in zip(c_dates, c_pats) if d in pos_map]

        c_n_same, c_n_3d, c_n_5d, c_n_c10, c_rec_s, c_gold, c_trap = [], [], [], [], [], [], []
        for dt, pat in zip(c_dates, c_pats):
            if dt in pos_map:
                di = pos_map[dt]
                sr = s_meta_tbl.iloc[di]
                c_n_same.append(int(sr["n_short_same"]))
                c_n_3d.append(int(sr["n_short_3d"]))
                c_n_5d.append(int(sr["n_short_5d"]))
                sub_s = s_meta_tbl.iloc[max(0, di - 4) : di + 1]
                sub_b = sub_s[sub_s["short_bias"] == 1]
                rs = str(sub_b["short_pattern"].iloc[-1]) if not sub_b.empty else "none"
                c_rec_s.append(rs)
                c_gold.append((pat, rs) in GOLDEN_CS_PAIRS)
                c_trap.append((pat, rs) in TRAP_CS_PAIRS)
                c_n_c10.append(len({p for ci, p in c_pos_list if 0 <= (di - ci) <= 9}))
            else:
                c_n_same.append(0); c_n_3d.append(0); c_n_5d.append(0)
                c_rec_s.append("none"); c_gold.append(False); c_trap.append(False); c_n_c10.append(1)

        c_pos["n_short_same"] = c_n_same
        c_pos["n_short_3d"] = c_n_3d
        c_pos["n_short_5d"] = c_n_5d
        c_pos["n_chart_10d"] = c_n_c10
        c_pos["recent_short_pat"] = c_rec_s
        c_pos["is_cross_0d"] = [x >= 1 for x in c_n_same]
        c_pos["is_cross_5d"] = [x >= 1 for x in c_n_5d]
        c_pos["is_multi_chart"] = [x >= 2 for x in c_n_c10]
        c_pos["is_golden"] = c_gold
        c_pos["is_trap"] = c_trap

    return {
        "ticker": t,
        "open": raw["Open"],
        "high": raw["High"],
        "low": raw["Low"],
        "close": raw["Close"],
        "atr": atr,
        "iv": iv,
        "c_pos": c_pos,
        "s_pos": s_pos,
    }


def _yearly_returns(eq: pd.Series) -> dict[int, float]:
    out = {}
    for yr, g in eq.groupby(eq.index.year):
        if len(g) >= 2:
            # Use previous year's last value if available
            prev = eq[eq.index < g.index[0]]
            base = float(prev.iloc[-1]) if not prev.empty else float(g.iloc[0])
            out[int(yr)] = round((float(g.iloc[-1]) / base - 1.0) * 100.0, 1)
    return out


def main() -> None:
    spy_gates = build_spy_gates()
    spy_raw = pd.read_csv(RAW_DATA_DIR / "SPY.csv", index_col=0, parse_dates=True)
    all_dates = spy_gates.index[spy_gates.index >= START_10Y]
    val_end_ts = pd.Timestamp(VAL_END)

    sp500_data = pd.read_pickle(DATA_DIR / "sp500_ohlcv_2015_2026.pkl")
    short_meta_31 = joblib.load(MODELS_DIR / "short_term_return_meta.joblib")
    chart_meta_31 = joblib.load(MODELS_DIR / "chart_pattern_return_meta.joblib")
    short_meta_500 = joblib.load(MODELS_DIR / "sp500_short_term_return_meta.joblib")
    chart_meta_500 = joblib.load(MODELS_DIR / "sp500_chart_pattern_return_meta.joblib")

    tickers = sorted(sp500_data.keys())
    logger.info(f"Parallel scanning {len(tickers)} S&P 500 stocks over 10+ years (2016-2026, 6 workers)...")

    panels = {"open": {}, "high": {}, "low": {}, "close": {}, "atr": {}}
    iv_dict = {}
    c_rows, s_rows = [], []

    tasks = [(t, sp500_data[t], spy_raw) for t in tickers]
    with ProcessPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(_process_one_ticker, item) for item in tasks]
        done_cnt = 0
        for fut in as_completed(futs):
            res = fut.result()
            t = res["ticker"]
            panels["open"][t] = res["open"]
            panels["high"][t] = res["high"]
            panels["low"][t] = res["low"]
            panels["close"][t] = res["close"]
            panels["atr"][t] = res["atr"]
            iv_dict[t] = res["iv"]
            if not res["c_pos"].empty:
                c_rows.append(res["c_pos"])
            if not res["s_pos"].empty:
                s_rows.append(res["s_pos"])
            done_cnt += 1
            if done_cnt % 100 == 0:
                logger.info(f"  Scanned {done_cnt}/{len(tickers)} tickers...")

    panel_dfs = {k: pd.DataFrame(v).sort_index() for k, v in panels.items()}
    iv_panel = pd.DataFrame(iv_dict).sort_index()
    c_all = pd.concat(c_rows, ignore_index=True)
    s_all = pd.concat(s_rows, ignore_index=True)
    logger.info(f"10Y scan complete: {len(c_all):,} chart bull rows, {len(s_all):,} short bull rows.")

    c_all["ml_b2"] = _score_ml_probs(c_all, chart_meta_500, "chart_pattern", "chart_bias")
    c_all["ml_a1"] = _score_ml_probs(c_all, chart_meta_31, "chart_pattern", "chart_bias")
    c_all["dual_ml_agree"] = (c_all["ml_b2"] >= 0.52) & (c_all["ml_a1"] >= 0.52)
    s_all["ml_b2"] = _score_ml_probs(s_all, short_meta_500, "short_pattern", "short_bias")
    s_all["ml_a1"] = _score_ml_probs(s_all, short_meta_31, "short_pattern", "short_bias")
    s_all["is_multi_short_3d"] = s_all["n_short_3d"] >= 2
    s_all["dual_ml_agree"] = (s_all["ml_b2"] >= 0.52) & (s_all["ml_a1"] >= 0.52)

    # =========================================================================
    # PART 1: Reverse-OOS Validation of Confluence & Golden/Trap on 2016-2023!
    # =========================================================================
    logger.info("Evaluating 2016-2023 (Reverse-OOS for Confluence/Golden/Trap) signal outcomes...")
    full_dates = panel_dfs["close"].index
    date_to_idx = {d: i for i, d in enumerate(full_dates)}
    c_arrs = {t: panel_dfs["close"][t].to_numpy(dtype=float) for t in panel_dfs["close"].columns}
    h_arrs = {t: panel_dfs["high"][t].to_numpy(dtype=float) for t in panel_dfs["high"].columns}
    l_arrs = {t: panel_dfs["low"][t].to_numpy(dtype=float) for t in panel_dfs["low"].columns}
    a_arrs = {t: panel_dfs["atr"][t].to_numpy(dtype=float) for t in panel_dfs["atr"].columns}
    iv_arrs = {t: iv_panel[t].to_numpy(dtype=float) for t in iv_panel.columns}

    c_pre = c_all[c_all["date"] <= val_end_ts].copy()
    f5, f10, f20, s_tr, o_tr = [], [], [], [], []
    n_tot = len(full_dates)
    for row in c_pre.itertuples(index=False):
        t, dt = row.ticker, row.date
        i = date_to_idx.get(dt, -1)
        if i < 0 or t not in c_arrs:
            f5.append(np.nan); f10.append(np.nan); f20.append(np.nan); s_tr.append(np.nan); o_tr.append(np.nan)
            continue
        ca = c_arrs[t]
        px = ca[i]
        f5.append((ca[i + 5] / px - 1.0) if (i + 5 < n_tot and np.isfinite(ca[i + 5])) else np.nan)
        f10.append((ca[i + 10] / px - 1.0) if (i + 10 < n_tot and np.isfinite(ca[i + 10])) else np.nan)
        f20.append((ca[i + 20] / px - 1.0) if (i + 20 < n_tot and np.isfinite(ca[i + 20])) else np.nan)
        sr, orr = simulate_single_trade_stock_and_option(
            ca, h_arrs[t], l_arrs[t], a_arrs[t], iv_arrs[t], full_dates, i, row.chart_pattern, "chart_long"
        )
        s_tr.append(sr); o_tr.append(orr)
    c_pre["fwd_5d"] = f5; c_pre["fwd_10d"] = f10; c_pre["fwd_20d"] = f20
    c_pre["stock_trade_ret"] = s_tr; c_pre["opt_trade_ret"] = o_tr

    rev_groups = [
        ("1. Chart Only (no Short 5d) [2016-2023]", c_pre[(~c_pre["is_cross_5d"]) & (~c_pre["is_multi_chart"])]),
        ("2. Multi-Chart 10d [2016-2023]", c_pre[c_pre["is_multi_chart"]]),
        ("3. Cross-TF 5d (Chart+Short) [2016-2023]", c_pre[c_pre["is_cross_5d"]]),
        ("4. Cross-TF Same-Day (Δt=0) [2016-2023]", c_pre[c_pre["is_cross_0d"]]),
        ("5. GOLDEN Pairs (discovered 24-26 -> tested 16-23!)", c_pre[c_pre["is_golden"]]),
        ("6. TRAP Pairs (discovered 24-26 -> tested 16-23!)", c_pre[c_pre["is_trap"]]),
    ]
    rev_df = pd.DataFrame([summarize_event_df(sub, lbl) for lbl, sub in rev_groups])
    print("\n=== PART 1: REVERSE-OOS VALIDATION ON 2016-2023 (GOLDEN/TRAP DISCOVERED ON 2024-2026) ===")
    print(rev_df.to_string(index=False))

    # =========================================================================
    # Build Candidate Maps for 10-Year Portfolio Backtests
    # =========================================================================
    def _to_maps(cp, sp):
        cm = {pd.Timestamp(dt): g.sort_values("rank_score", ascending=False)[["ticker", "chart_pattern", "ma_regime", "ml_prob", "rank_score"]].to_dict("records") for dt, g in cp.groupby("date")} if not cp.empty else {}
        sm = {pd.Timestamp(dt): g.sort_values("rank_score", ascending=False)[["ticker", "short_pattern", "ma_regime", "ml_prob", "rank_score"]].to_dict("records") for dt, g in sp.groupby("date")} if not sp.empty else {}
        return cm, sm

    ma_b_c = 0.15 * c_all["ma_regime"].isin(["neutral_ma", "bear_ma"]).astype(int)

    # Core: Base B2
    cp_b2 = c_all.copy(); cp_b2["ml_prob"] = cp_b2["ml_b2"]; cp_b2["rank_score"] = cp_b2["ml_b2"] + ma_b_c
    sp_b2 = s_all.copy(); sp_b2["ml_prob"] = sp_b2["ml_b2"]; sp_b2["rank_score"] = sp_b2["ml_b2"]
    cm_b2, sm_b2 = _to_maps(cp_b2, sp_b2)

    # Core: DualML + ConfBoost
    cp_dm = c_all.copy()
    cp_dm["ml_prob"] = 0.5 * (cp_dm["ml_b2"] + cp_dm["ml_a1"])
    cp_dm["rank_score"] = cp_dm["ml_prob"] + ma_b_c + 0.10 * cp_dm["is_cross_5d"].astype(float) + 0.06 * cp_dm["is_multi_chart"].astype(float) + 0.08 * cp_dm["dual_ml_agree"].astype(float)
    sp_dm = s_all.copy()
    sp_dm["ml_prob"] = 0.5 * (sp_dm["ml_b2"] + sp_dm["ml_a1"])
    sp_dm["rank_score"] = sp_dm["ml_prob"] + 0.08 * sp_dm["is_multi_short_3d"].astype(float) + 0.08 * sp_dm["dual_ml_agree"].astype(float)
    cm_dm, sm_dm = _to_maps(cp_dm, sp_dm)

    # Core: Strict MultiShort 3d
    sp_ms = s_all[s_all["is_multi_short_3d"]].copy(); sp_ms["ml_prob"] = sp_ms["ml_b2"]; sp_ms["rank_score"] = sp_ms["ml_b2"]
    cm_ms, sm_ms = _to_maps(c_all.iloc[0:0].copy(), sp_ms)

    # Core: Strict Cross-TF 5d
    cp_ct = cp_b2[cp_b2["is_cross_5d"]].copy()
    cm_ct, sm_ct = _to_maps(cp_ct, sp_b2.iloc[0:0].copy())

    # Opt: Base A1
    cp_a1 = c_all.copy(); cp_a1["ml_prob"] = cp_a1["ml_a1"]; cp_a1["rank_score"] = cp_a1["ml_a1"] + ma_b_c
    sp_a1 = s_all.copy(); sp_a1["ml_prob"] = sp_a1["ml_a1"]; sp_a1["rank_score"] = sp_a1["ml_a1"]
    cm_a1, sm_a1 = _to_maps(cp_a1, sp_a1)

    # Opt: Upgraded A1 (NoTrap + Golden +0.05) — matches deployed bot!
    cp_a1_up = cp_a1[~cp_a1["is_trap"]].copy()
    cp_a1_up["rank_score"] = cp_a1_up["rank_score"] + 0.05 * cp_a1_up["is_golden"].astype(float)
    cm_a1_up, _ = _to_maps(cp_a1_up, sp_a1)

    # Opt: Strict Cross-TF 5d A1
    cm_a1_ct, _ = _to_maps(cp_a1[cp_a1["is_cross_5d"]].copy(), sp_a1.iloc[0:0].copy())

    # =========================================================================
    # PART 2: 10-Year 100% Stock Portfolios (2016-2026)
    # =========================================================================
    logger.info("Running Part 2: 10-Year 100% Stock Portfolio Backtests (2016-2026)...")
    kw_stock = dict(close_only_sl=True, stagnation_days_chart=40, runner_r=1.5, tp_r=None, trail_atr=2.5)
    spy_eq = spy_gates.loc[all_dates, "spy_close"]
    spy_unit = spy_eq / spy_eq.iloc[0]

    eq_b2_5, _ = run_dual_track_portfolio(all_dates, panel_dfs, spy_gates, cm_b2, sm_b2, use_spy_gate=False, max_slots=5, **kw_stock)
    eq_b2_10, _ = run_dual_track_portfolio(all_dates, panel_dfs, spy_gates, cm_b2, sm_b2, use_spy_gate=False, max_slots=10, **kw_stock)
    eq_dm_5, _ = run_dual_track_portfolio(all_dates, panel_dfs, spy_gates, cm_dm, sm_dm, use_spy_gate=False, max_slots=5, **kw_stock)
    eq_ms_5, _ = run_dual_track_portfolio(all_dates, panel_dfs, spy_gates, cm_ms, sm_ms, use_spy_gate=False, max_slots=5, **kw_stock)
    eq_ct_5, _ = run_dual_track_portfolio(all_dates, panel_dfs, spy_gates, cm_ct, sm_ct, use_spy_gate=False, max_slots=5, **kw_stock)

    stk_list = [
        ("SPY Buy & Hold", spy_unit),
        ("Base_B2 (5-slot)", eq_b2_5),
        ("Base_B2 (10-slot)", eq_b2_10),
        ("DualML+ConfBoost (5-slot)", eq_dm_5),
        ("Strict_MultiShort3d (5-slot)", eq_ms_5),
        ("Strict_CrossTF5d (5-slot)", eq_ct_5),
    ]
    stk_rows = []
    for nm, eq in stk_list:
        s = _equity_stats(eq)
        stk_rows.append({
            "Stock_10Y_Strategy": nm,
            "AnnRet%": s["ann_ret_pct"],
            "Sharpe": s["sharpe"],
            "MaxDD%": s["max_dd_pct"],
            "Calmar": s["calmar"],
            "End_5K": f"${5000.0 * eq.iloc[-1]:,.0f}",
        })
    print("\n=== PART 2: 10-YEAR 100% STOCK PORTFOLIOS (2016-2026, $5,000 START) ===")
    print(pd.DataFrame(stk_rows).to_string(index=False))

    # =========================================================================
    # PART 3: 10-Year $5,000 Plan B+C Smart Hybrid (70/30 Monthly Rebal)
    # =========================================================================
    logger.info("Running Part 3: 10-Year $5,000 Plan B+C Smart Hybrid Simulations (2016-2026)...")
    hyb_specs = [
        ("Old Champion (Base B2 + Base A1)", eq_b2_5, cm_a1, sm_a1),
        ("Upgraded Bot (Base B2 + A1 Golden/NoTrap)", eq_b2_5, cm_a1_up, sm_a1),
        ("DualML+Conf Core + A1 Golden/NoTrap", eq_dm_5, cm_a1_up, sm_a1),
        ("Base B2 Core + Strict CrossTF Opt", eq_b2_5, cm_a1_ct, sm_a1),
    ]
    hyb_rows = []
    hyb_curves = {"SPY Buy & Hold": 5000.0 * spy_unit, "Plan A: 100% Stock B2 (5sl)": 5000.0 * eq_b2_5}
    for nm, eq_c, cm_o, sm_o in hyb_specs:
        eq_d, st = run_5k_simulation(
            all_dates, panel_dfs, iv_panel, spy_gates, eq_c, cm_o, sm_o,
            option_mode="hybrid", opt_slots=2, long_delta=0.65, short_delta=0.25,
            dte_days=60, initial_capital=5_000.0, w_core=0.70, monthly_rebal=True,
        )
        hyb_curves[nm] = eq_d
        hyb_rows.append({
            "10Y_PlanBC_Account": nm,
            "OptTrd": st["opt_trades"],
            "OptWin%": st["opt_win_rate"],
            "AnnRet%": st["ann_ret_pct"],
            "Sharpe": st["sharpe"],
            "MaxDD%": st["max_dd_pct"],
            "Calmar": st["calmar"],
            "Final_USD": f"${st['final_dollars']:,.0f}",
        })
    print("\n=== PART 3: 10-YEAR $5,000 PLAN B+C SMART HYBRID (2016-2026) ===")
    print(pd.DataFrame(hyb_rows).to_string(index=False))

    # Year-by-Year Return Table (2016-2026)
    yr_spy = _yearly_returns(hyb_curves["SPY Buy & Hold"])
    yr_stk = _yearly_returns(hyb_curves["Plan A: 100% Stock B2 (5sl)"])
    yr_old = _yearly_returns(hyb_curves["Old Champion (Base B2 + Base A1)"])
    yr_upg = _yearly_returns(hyb_curves["Upgraded Bot (Base B2 + A1 Golden/NoTrap)"])
    years = sorted(yr_spy.keys())
    yr_rows = []
    for y in years:
        yr_rows.append({
            "Year": f"{y}{'*' if y >= 2024 else ''}",
            "SPY%": yr_spy.get(y, 0.0),
            "StockCore_B2%": yr_stk.get(y, 0.0),
            "OldChamp_70/30%": yr_old.get(y, 0.0),
            "UpgradedBot_70/30%": yr_upg.get(y, 0.0),
        })
    yr_df = pd.DataFrame(yr_rows)
    print("\n=== PART 4: YEAR-BY-YEAR RETURNS 2016-2026 (* = Strict ML Out-of-Sample) ===")
    print(yr_df.to_string(index=False))

    # Save JSON
    out_json = {
        "reverse_oos_2016_2023": rev_df.to_dict("records"),
        "stock_10y": stk_rows,
        "hybrid_10y": hyb_rows,
        "yearly_returns": yr_rows,
    }
    (OUTPUTS_DIR / "backtest_10y_results.json").write_text(json.dumps(out_json, indent=2), encoding="utf-8")

    # =========================================================================
    # Plot 10-Year Log-Scale Equity Curve + Yearly Returns Comparison
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14.5, 9.5), gridspec_kw={"height_ratios": [1.35, 1.0]})

    palette = {
        "SPY Buy & Hold": ("#212121", "--", 1.8),
        "Plan A: 100% Stock B2 (5sl)": ("#1e88e5", "-", 1.8),
        "Old Champion (Base B2 + Base A1)": ("#8e24aa", "-.", 2.0),
        "Upgraded Bot (Base B2 + A1 Golden/NoTrap)": ("#2e7d32", "-", 2.5),
        "DualML+Conf Core + A1 Golden/NoTrap": ("#fb8c00", ":", 1.8),
        "Base B2 Core + Strict CrossTF Opt": ("#00897b", "--", 1.6),
    }
    for nm, eq_s in hyb_curves.items():
        col, ls, lw = palette[nm]
        st = _equity_stats(eq_s / 5000.0)
        lbl = f"{nm} | End USD {eq_s.iloc[-1]:,.0f} (Ann {st['ann_ret_pct']:+.1f}%, Shp {st['sharpe']:.2f}, DD {st['max_dd_pct']:.1f}%)"
        ax1.plot(eq_s.index, eq_s, color=col, ls=ls, lw=lw, label=lbl)

    ax1.axvline(pd.Timestamp("2024-01-01"), color="#d32f2f", ls="--", lw=1.3, alpha=0.8)
    ax1.text(pd.Timestamp("2024-02-01"), ax1.get_ylim()[1] * 0.55 if ax1.get_ylim()[1] > 10 else 10000, "Strict ML OOS\n(2024-2026) ->", color="#d32f2f", fontsize=8.5, fontweight="bold")
    ax1.set_yscale("log")
    ax1.set_title("10-Year Full-Cycle Backtest (2016-2026, Log Scale, USD 5,000 Start) | 498 S&P 500 Stocks", fontsize=11.5, fontweight="bold")
    ax1.set_ylabel("Account Value (USD, Log Scale)")
    ax1.grid(True, which="both", alpha=0.25)
    ax1.legend(loc="upper left", fontsize=8.0, frameon=True)

    # Bottom panel: Year-by-year bar chart
    x = np.arange(len(years))
    w = 0.25
    ax2.bar(x - w, [yr_spy[y] for y in years], width=w, color="#424242", label="SPY Buy & Hold")
    ax2.bar(x, [yr_stk[y] for y in years], width=w, color="#1e88e5", label="100% Stock Core (B2)")
    ax2.bar(x + w, [yr_upg[y] for y in years], width=w, color="#2e7d32", label="Upgraded Bot 70/30 (Plan B+C)")
    ax2.axhline(0, color="#212121", lw=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{y}{'*' if y >= 2024 else ''}" for y in years], fontsize=9.0)
    ax2.set_ylabel("Annual Return (%)")
    ax2.set_title("Year-by-Year Performance (2016-2026) | * = Strict ML Out-of-Sample", fontsize=11.0, fontweight="bold")
    ax2.grid(True, axis="y", alpha=0.3)
    ax2.legend(loc="upper right", fontsize=8.5)

    plt.tight_layout()
    out_img = PLOTS_DIR / "backtest_10y_confluence_hybrid.png"
    plt.savefig(out_img, dpi=160, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved 10-year plot -> {out_img}")


if __name__ == "__main__":
    main()
