"""10-Year Full-Cycle Stress Test (2016-2026) & 3-Year Strict OOS (2024-2026):
Testing Macro SPY Trend Gate (SPY > MA60) + One-Way Profit Lock + Cross-TF Option Filtering
on 498 S&P 500 stocks ($5,000 start).

Caches the 10-year 498-stock scan to `data/sp500_10y_scan_stride3.pkl` for instant future reuse.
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
from backtest_10y_confluence_and_hybrid import START_10Y, _process_one_ticker, _yearly_returns
from backtest_dual_track_exit import run_dual_track_portfolio
from backtest_rr_exits import compute_structural_sl
from config import DATA_DIR, MODELS_DIR, OUTPUTS_DIR, PLOTS_DIR, RAW_DATA_DIR, VAL_END
from simulate_5k_account import Opt5KPos, SINGLE_FEE, SPREAD_FEE, SPREAD_RT_SLIP, _price_pos
from simulate_call_options import OPTION_RT_SPREAD, RISK_FREE_RATE, bs_call_price, strike_for_target_delta
from validate_sp500_and_ew import _equity_stats

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

CACHE_PATH = DATA_DIR / "sp500_10y_scan_stride3.pkl"


def load_or_build_10y_scan(spy_raw: pd.DataFrame) -> dict:
    if CACHE_PATH.exists():
        logger.info(f"Loading cached 10Y scan from {CACHE_PATH}...")
        return pd.read_pickle(CACHE_PATH)

    sp500_data = pd.read_pickle(DATA_DIR / "sp500_ohlcv_2015_2026.pkl")
    tickers = sorted(sp500_data.keys())
    logger.info(f"Parallel scanning {len(tickers)} S&P 500 stocks over 10+ years (6 workers, caching for reuse)...")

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

    bundle = {
        "panel_dfs": {k: pd.DataFrame(v).sort_index() for k, v in panels.items()},
        "iv_panel": pd.DataFrame(iv_dict).sort_index(),
        "c_all": pd.concat(c_rows, ignore_index=True),
        "s_all": pd.concat(s_rows, ignore_index=True),
    }
    pd.to_pickle(bundle, CACHE_PATH)
    logger.info(f"Saved 10Y scan cache -> {CACHE_PATH}")
    return bundle


def run_smart_hybrid_sim(
    dates: pd.DatetimeIndex,
    panels: dict[str, pd.DataFrame],
    iv_panel: pd.DataFrame,
    spy_gates: pd.DataFrame,
    spy_macro_ok: pd.Series,
    eq_core_unit: pd.Series,
    cm_opt: dict,
    sm_opt: dict,
    w_core: float = 0.85,
    opt_slots: int = 2,
    rebal_mode: str = "one_way_lock",   # "two_way", "one_way_lock", "one_way_green_refill"
    use_macro_gate: bool = True,
    initial_capital: float = 5_000.0,
    dte_days: int = 60,
    long_delta: float = 0.65,
    short_delta: float = 0.25,
    ml_floor_short: float = 0.48,
) -> tuple[pd.Series, dict]:
    full_dates = panels["close"].index
    full_date_to_idx = {d: i for i, d in enumerate(full_dates)}
    low_arrays = {t: panels["low"][t].to_numpy(dtype=float) for t in panels["low"].columns}

    H = panels["high"].reindex(dates)
    C = panels["close"].reindex(dates)
    A = panels["atr"].reindex(dates)
    IV = iv_panel.reindex(dates).ffill().fillna(0.30)
    gates = spy_gates.reindex(dates).fillna(False)
    macro_ok = spy_macro_ok.reindex(dates).fillna(False)
    r_core = eq_core_unit.reindex(dates).pct_change().fillna(0.0).to_numpy(dtype=float)

    core_val = initial_capital * w_core
    opt_cash = initial_capital * (1.0 - w_core)
    positions: dict[str, Opt5KPos] = {}
    eq_dollars = np.full(len(dates), initial_capital, dtype=float)
    closed_trades = []
    n_single, n_spread = 0, 0

    for i, dt in enumerate(dates):
        if i > 0:
            core_val *= (1.0 + r_core[i])

        # Mark-to-market & exits
        to_close = []
        if i > 0:
            for tk, pos in positions.items():
                curr_h = float(H.at[dt, tk])
                curr_c = float(C.at[dt, tk])
                curr_iv = float(IV.at[dt, tk])
                if not (np.isfinite(curr_c) and curr_c > 0):
                    continue
                pos.days_held += 1
                cal_dte_left = (pos.expiry_date - dt).days
                T_rem = max(cal_dte_left, 0) / 365.0
                pos.curr_px = _price_pos(curr_c, pos.k_long, pos.k_short, T_rem, curr_iv)

                eff_sl = pos.sl_stock_px
                if pos.is_runner:
                    eff_sl = max(eff_sl, pos.best_stock_px - pos.trail_atr * pos.entry_atr)

                should_exit = False
                if curr_c <= eff_sl or cal_dte_left <= 7:
                    should_exit = True
                elif (not pos.is_runner) and (curr_c >= pos.entry_stock_px + pos.runner_threshold_r * pos.risk_r):
                    pos.is_runner = True
                    pos.sl_stock_px = max(pos.sl_stock_px, pos.entry_stock_px)

                if (not should_exit) and pos.is_spread and pos.k_short is not None:
                    max_width = max(pos.k_short - pos.k_long, 0.5)
                    if pos.curr_px >= 0.80 * max_width:
                        should_exit = True

                if (not should_exit) and (not pos.is_runner) and (pos.days_held >= pos.stagnation_days):
                    should_exit = True
                if (not should_exit) and (pos.days_held >= pos.max_runner_days):
                    should_exit = True

                pos.best_stock_px = max(pos.best_stock_px, curr_h)

                if should_exit:
                    hs = 0.5 * (SPREAD_RT_SLIP if pos.is_spread else OPTION_RT_SPREAD)
                    fee = SPREAD_FEE if pos.is_spread else SINGLE_FEE
                    proceeds = pos.contracts * 100.0 * pos.curr_px * (1.0 - hs) - pos.contracts * fee
                    opt_cash += max(proceeds, 0.0)
                    cost_basis = pos.contracts * 100.0 * pos.entry_px * (1.0 + hs) + pos.contracts * fee
                    net_ret = (max(proceeds, 0.0) / cost_basis) - 1.0
                    closed_trades.append(net_ret)
                    to_close.append(tk)

            for tk in to_close:
                del positions[tk]

        spy_s_bear = bool(gates.at[dt, "spy_short_bear"])
        spy_c_bear = bool(gates.at[dt, "spy_chart_bear"])
        is_macro_green = bool(macro_ok.at[dt]) if use_macro_gate else True
        opt_allowed = (not spy_c_bear) and is_macro_green

        # Monthly Rebalancing
        opt_mv = sum(p.contracts * 100.0 * p.curr_px for p in positions.values())
        if i > 0 and dates[i].month != dates[i - 1].month:
            total_eq = core_val + opt_cash + opt_mv
            target_core = total_eq * w_core
            diff_core = target_core - core_val
            if diff_core > 0:
                # Option sleeve outperformed -> ALWAYS lock profits back into Stock Core!
                transfer = min(diff_core, opt_cash)
                core_val += transfer
                opt_cash -= transfer
            else:
                # Option sleeve underperformed -> depends on rebal_mode!
                if rebal_mode == "two_way":
                    transfer = min(-diff_core, core_val * 0.5)
                    core_val -= transfer
                    opt_cash += transfer
                elif rebal_mode == "one_way_green_refill":
                    # Only gently refill up to target ONLY when SPY is in confirmed Macro Green trend
                    if opt_allowed:
                        transfer = min(-diff_core, core_val * 0.08)
                        core_val -= transfer
                        opt_cash += transfer
                # "one_way_lock": NEVER drain Stock Core to refill losing options!

        # Open new options ONLY when Gate is GREEN
        full_i = full_date_to_idx[dt]
        opt_sleeve_eq = opt_cash + sum(p.contracts * 100.0 * p.curr_px for p in positions.values())
        slot_budget = opt_sleeve_eq / float(opt_slots)

        def _try_open(cand_list: list[dict], leg: str, pat_key: str) -> None:
            nonlocal opt_cash, n_single, n_spread
            for row in cand_list:
                if len(positions) >= opt_slots or opt_cash < 50.0:
                    break
                tk = row["ticker"]
                if tk in positions:
                    continue
                if leg == "short_long" and float(row["ml_prob"]) < ml_floor_short:
                    continue
                px = float(C.at[dt, tk])
                atr = float(A.at[dt, tk])
                iv = float(IV.at[dt, tk])
                if not (np.isfinite(px) and np.isfinite(atr) and np.isfinite(iv) and px > 0 and atr > 0):
                    continue

                T0 = dte_days / 365.0
                k_long = strike_for_target_delta(px, T0, RISK_FREE_RATE, iv, long_delta)
                k_short_cand = strike_for_target_delta(px, T0, RISK_FREE_RATE, iv, short_delta)
                avail = min(opt_cash, slot_budget * 1.15)

                chosen_spread = False
                entry_px = 0.0
                k_short_use = None
                one_cost = 1e9

                p_single = bs_call_price(px, k_long, T0, RISK_FREE_RATE, iv)
                c_single = 100.0 * p_single * (1.0 + 0.5 * OPTION_RT_SPREAD) + SINGLE_FEE
                if p_single > 0.10 and c_single <= avail:
                    chosen_spread = False
                    entry_px = p_single
                    k_short_use = None
                    one_cost = c_single
                elif k_short_cand > k_long * 1.01:
                    p_sp = _price_pos(px, k_long, k_short_cand, T0, iv)
                    c_sp = 100.0 * p_sp * (1.0 + 0.5 * SPREAD_RT_SLIP) + SPREAD_FEE
                    if p_sp > 0.15 and c_sp <= avail:
                        chosen_spread = True
                        entry_px = p_sp
                        k_short_use = k_short_cand
                        one_cost = c_sp

                if entry_px == 0.0 or one_cost > avail:
                    continue
                n_contracts = int(avail // one_cost)
                if n_contracts < 1:
                    continue

                opt_cash -= n_contracts * one_cost
                if chosen_spread:
                    n_spread += 1
                else:
                    n_single += 1
                pat = row[pat_key]
                sl_p = compute_structural_sl(pat, leg, px, atr, low_arrays[tk], full_i)
                risk_r = max(px - sl_p, px * 0.02)
                positions[tk] = Opt5KPos(
                    ticker=tk,
                    leg=leg,
                    is_spread=chosen_spread,
                    contracts=n_contracts,
                    entry_stock_px=px,
                    entry_px=entry_px,
                    curr_px=entry_px,
                    k_long=k_long,
                    k_short=k_short_use,
                    expiry_date=dt + pd.Timedelta(days=dte_days),
                    entry_atr=atr,
                    risk_r=risk_r,
                    sl_stock_px=sl_p,
                    stagnation_days=40 if leg == "chart_long" else 7,
                    runner_threshold_r=1.5 if leg == "chart_long" else 1.0,
                    max_runner_days=60 if leg == "chart_long" else 20,
                    trail_atr=2.5,
                    best_stock_px=px,
                )

        if opt_allowed and dt in cm_opt:
            _try_open(cm_opt[dt], "chart_long", "chart_pattern")
        if opt_allowed and (not spy_s_bear) and len(positions) < opt_slots and dt in sm_opt:
            _try_open(sm_opt[dt], "short_long", "short_pattern")

        opt_mv_end = sum(p.contracts * 100.0 * p.curr_px for p in positions.values())
        eq_dollars[i] = max(core_val + opt_cash + opt_mv_end, 1.0)

    eq_s = pd.Series(eq_dollars, index=dates)
    st = _equity_stats(eq_s / initial_capital)
    st["final_dollars"] = round(float(eq_s.iloc[-1]), 2)
    st["opt_trades"] = int(len(closed_trades))
    st["opt_win_rate"] = round(float(np.mean(np.array(closed_trades) > 0)) * 100.0, 1) if closed_trades else 0.0
    st["sgl_sprd"] = f"{n_single}/{n_spread}"
    return eq_s, st


def main() -> None:
    spy_gates = build_spy_gates()
    spy_raw = pd.read_csv(RAW_DATA_DIR / "SPY.csv", index_col=0, parse_dates=True)
    all_dates = spy_gates.index[spy_gates.index >= START_10Y]
    oos_dates = spy_gates.index[spy_gates.index > pd.Timestamp(VAL_END)]

    # Macro SPY Trend Gate: SPY Close > MA60
    spy_c = spy_raw["Close"]
    spy_ma60 = spy_c.rolling(60, min_periods=60).mean()
    spy_gt_ma60 = (spy_c > spy_ma60).reindex(spy_gates.index).fillna(False)

    bundle = load_or_build_10y_scan(spy_raw)
    panel_dfs = bundle["panel_dfs"]
    iv_panel = bundle["iv_panel"]
    c_all = bundle["c_all"].copy()
    s_all = bundle["s_all"].copy()

    short_meta_31 = joblib.load(MODELS_DIR / "short_term_return_meta.joblib")
    chart_meta_31 = joblib.load(MODELS_DIR / "chart_pattern_return_meta.joblib")
    short_meta_500 = joblib.load(MODELS_DIR / "sp500_short_term_return_meta.joblib")
    chart_meta_500 = joblib.load(MODELS_DIR / "sp500_chart_pattern_return_meta.joblib")

    c_all["ml_b2"] = _score_ml_probs(c_all, chart_meta_500, "chart_pattern", "chart_bias")
    c_all["ml_a1"] = _score_ml_probs(c_all, chart_meta_31, "chart_pattern", "chart_bias")
    s_all["ml_b2"] = _score_ml_probs(s_all, short_meta_500, "short_pattern", "short_bias")
    s_all["ml_a1"] = _score_ml_probs(s_all, short_meta_31, "short_pattern", "short_bias")

    def _to_maps(cp, sp):
        cm = {pd.Timestamp(dt): g.sort_values("rank_score", ascending=False)[["ticker", "chart_pattern", "ma_regime", "ml_prob", "rank_score"]].to_dict("records") for dt, g in cp.groupby("date")} if not cp.empty else {}
        sm = {pd.Timestamp(dt): g.sort_values("rank_score", ascending=False)[["ticker", "short_pattern", "ma_regime", "ml_prob", "rank_score"]].to_dict("records") for dt, g in sp.groupby("date")} if not sp.empty else {}
        return cm, sm

    ma_b_c = 0.15 * c_all["ma_regime"].isin(["neutral_ma", "bear_ma"]).astype(int)

    # Stock Core: Base B2
    cp_b2 = c_all.copy(); cp_b2["ml_prob"] = cp_b2["ml_b2"]; cp_b2["rank_score"] = cp_b2["ml_b2"] + ma_b_c
    sp_b2 = s_all.copy(); sp_b2["ml_prob"] = sp_b2["ml_b2"]; sp_b2["rank_score"] = sp_b2["ml_b2"]
    cm_b2, sm_b2 = _to_maps(cp_b2, sp_b2)

    # Option maps
    cp_a1 = c_all.copy(); cp_a1["ml_prob"] = cp_a1["ml_a1"]; cp_a1["rank_score"] = cp_a1["ml_a1"] + ma_b_c
    sp_a1 = s_all.copy(); sp_a1["ml_prob"] = sp_a1["ml_a1"]; sp_a1["rank_score"] = sp_a1["ml_a1"]
    cm_a1, sm_a1 = _to_maps(cp_a1, sp_a1)

    cp_a1_up = cp_a1[~cp_a1["is_trap"]].copy()
    cp_a1_up["rank_score"] = cp_a1_up["rank_score"] + 0.05 * cp_a1_up["is_golden"].astype(float)
    cm_a1_up, _ = _to_maps(cp_a1_up, sp_a1)

    cp_a1_ct = cp_a1[cp_a1["is_cross_5d"] & (~cp_a1["is_trap"])].copy()
    cp_a1_ct["rank_score"] = cp_a1_ct["rank_score"] + 0.05 * cp_a1_ct["is_golden"].astype(float)
    cm_a1_ct, _ = _to_maps(cp_a1_ct, sp_a1.iloc[0:0].copy())

    kw_stock = dict(close_only_sl=True, stagnation_days_chart=40, runner_r=1.5, tp_r=None, trail_atr=2.5)
    eq_b2_5_10y, _ = run_dual_track_portfolio(all_dates, panel_dfs, spy_gates, cm_b2, sm_b2, use_spy_gate=False, max_slots=5, **kw_stock)
    eq_b2_5_oos, _ = run_dual_track_portfolio(oos_dates, panel_dfs, spy_gates, cm_b2, sm_b2, use_spy_gate=False, max_slots=5, **kw_stock)

    spy_10y = 5000.0 * (spy_gates.loc[all_dates, "spy_close"] / spy_gates.loc[all_dates, "spy_close"].iloc[0])
    spy_oos = 5000.0 * (spy_gates.loc[oos_dates, "spy_close"] / spy_gates.loc[oos_dates, "spy_close"].iloc[0])

    specs = [
        ("1. Old 70/30 TwoWay (Base A1, No MA60)", cm_a1, sm_a1, dict(w_core=0.70, rebal_mode="two_way", use_macro_gate=False)),
        ("2. 70/30 + SPY>MA60 + OneWayLock (Base A1)", cm_a1, sm_a1, dict(w_core=0.70, rebal_mode="one_way_lock", use_macro_gate=True)),
        ("3. 80/20 + SPY>MA60 + OneWayLock (Golden/NoTrap)", cm_a1_up, sm_a1, dict(w_core=0.80, rebal_mode="one_way_lock", use_macro_gate=True)),
        ("4. 80/20 + SPY>MA60 + OneWayLock (CrossTF)", cm_a1_ct, {}, dict(w_core=0.80, rebal_mode="one_way_lock", use_macro_gate=True)),
        ("5. 85/15 + SPY>MA60 + OneWayLock (CrossTF)", cm_a1_ct, {}, dict(w_core=0.85, rebal_mode="one_way_lock", use_macro_gate=True)),
        ("6. 80/20 + SPY>MA60 + GreenRefill (CrossTF)", cm_a1_ct, {}, dict(w_core=0.80, rebal_mode="one_way_green_refill", use_macro_gate=True)),
        ("7. 85/15 + SPY>MA60 + GreenRefill (CrossTF)", cm_a1_ct, {}, dict(w_core=0.85, rebal_mode="one_way_green_refill", use_macro_gate=True)),
        ("8. 80/20 + SPY>MA60 + GreenRefill (Golden/NoTrap)", cm_a1_up, sm_a1, dict(w_core=0.80, rebal_mode="one_way_green_refill", use_macro_gate=True)),
    ]

    rows_10y, rows_oos = [], []
    curves_10y = {"SPY Buy & Hold": spy_10y, "100% Stock Core B2 (5sl)": 5000.0 * eq_b2_5_10y}

    for nm, eq_s in [("SPY Buy & Hold", spy_10y), ("100% Stock Core B2 (5sl)", 5000.0 * eq_b2_5_10y)]:
        st = _equity_stats(eq_s / 5000.0)
        rows_10y.append({"Strategy": nm, "Trd": 0, "Win%": 0.0, "Ann10Y%": st["ann_ret_pct"], "Shp10Y": st["sharpe"], "DD10Y%": st["max_dd_pct"], "Calmar": st["calmar"], "End10Y": f"${eq_s.iloc[-1]:,.0f}"})
    for nm, eq_s in [("SPY Buy & Hold", spy_oos), ("100% Stock Core B2 (5sl)", 5000.0 * eq_b2_5_oos)]:
        st = _equity_stats(eq_s / 5000.0)
        rows_oos.append({"Strategy": nm, "Trd": 0, "Win%": 0.0, "AnnOOS%": st["ann_ret_pct"], "ShpOOS": st["sharpe"], "DDOOS%": st["max_dd_pct"], "Calmar": st["calmar"], "EndOOS": f"${eq_s.iloc[-1]:,.0f}"})

    for nm, cm_o, sm_o, kw in specs:
        eq10, st10 = run_smart_hybrid_sim(all_dates, panel_dfs, iv_panel, spy_gates, spy_gt_ma60, eq_b2_5_10y, cm_o, sm_o, **kw)
        eq3, st3 = run_smart_hybrid_sim(oos_dates, panel_dfs, iv_panel, spy_gates, spy_gt_ma60, eq_b2_5_oos, cm_o, sm_o, **kw)
        curves_10y[nm] = eq10
        rows_10y.append({
            "Strategy": nm, "Trd": st10["opt_trades"], "Win%": st10["opt_win_rate"],
            "Ann10Y%": st10["ann_ret_pct"], "Shp10Y": st10["sharpe"], "DD10Y%": st10["max_dd_pct"],
            "Calmar": st10["calmar"], "End10Y": f"${st10['final_dollars']:,.0f}",
        })
        rows_oos.append({
            "Strategy": nm, "Trd": st3["opt_trades"], "Win%": st3["opt_win_rate"],
            "AnnOOS%": st3["ann_ret_pct"], "ShpOOS": st3["sharpe"], "DDOOS%": st3["max_dd_pct"],
            "Calmar": st3["calmar"], "EndOOS": f"${st3['final_dollars']:,.0f}",
        })

    print("\n=== 10-YEAR FULL CYCLE (2016-2026, $5,000 START) — MACRO SPY>MA60 GATE + ONE-WAY LOCK ===")
    print(pd.DataFrame(rows_10y).to_string(index=False))
    print("\n=== 3-YEAR STRICT OOS (2024-2026, $5,000 START) — SAME CONFIGS ===")
    print(pd.DataFrame(rows_oos).to_string(index=False))

    # Year-by-year table for best candidates
    yr_spy = _yearly_returns(curves_10y["SPY Buy & Hold"])
    yr_stk = _yearly_returns(curves_10y["100% Stock Core B2 (5sl)"])
    yr_4 = _yearly_returns(curves_10y["4. 80/20 + SPY>MA60 + OneWayLock (CrossTF)"])
    yr_6 = _yearly_returns(curves_10y["6. 80/20 + SPY>MA60 + GreenRefill (CrossTF)"])
    yr_7 = _yearly_returns(curves_10y["7. 85/15 + SPY>MA60 + GreenRefill (CrossTF)"])
    yr_rows = [
        {"Year": f"{y}{'*' if y >= 2024 else ''}", "SPY%": yr_spy[y], "StockB2%": yr_stk[y], "80/20_OneWay%": yr_4[y], "80/20_GrnRefill%": yr_6[y], "85/15_GrnRefill%": yr_7[y]}
        for y in sorted(yr_spy.keys())
    ]
    print("\n=== YEAR-BY-YEAR RETURNS (2016-2026) ===")
    print(pd.DataFrame(yr_rows).to_string(index=False))

    # Plot 10Y comparison
    fig, ax = plt.subplots(figsize=(14.5, 6.8))
    plot_keys = [
        ("SPY Buy & Hold", "#212121", "--", 1.8),
        ("100% Stock Core B2 (5sl)", "#1e88e5", "-", 2.0),
        ("1. Old 70/30 TwoWay (Base A1, No MA60)", "#9e9e9e", ":", 1.5),
        ("4. 80/20 + SPY>MA60 + OneWayLock (CrossTF)", "#2e7d32", "-", 2.4),
        ("5. 85/15 + SPY>MA60 + OneWayLock (CrossTF)", "#00897b", "-.", 2.1),
        ("6. 80/20 + SPY>MA60 + GreenRefill (CrossTF)", "#8e24aa", "-", 2.2),
        ("7. 85/15 + SPY>MA60 + GreenRefill (CrossTF)", "#fb8c00", "--", 2.0),
    ]
    for k, col, ls, lw in plot_keys:
        eq_s = curves_10y[k]
        st = _equity_stats(eq_s / 5000.0)
        ax.plot(eq_s.index, eq_s, color=col, ls=ls, lw=lw,
                label=f"{k} | USD {eq_s.iloc[-1]:,.0f} (Ann {st['ann_ret_pct']:+.1f}%, Shp {st['sharpe']:.2f}, DD {st['max_dd_pct']:.1f}%)")
    ax.axvline(pd.Timestamp("2024-01-01"), color="#d32f2f", ls="--", lw=1.2, alpha=0.8)
    ax.set_yscale("log")
    ax.set_title("10-Year Stress Test (2016-2026, Log Scale, USD 5,000): Macro SPY>MA60 Gate + One-Way Lock + Cross-TF Options", fontsize=11.0, fontweight="bold")
    ax.set_ylabel("Account Value (USD, Log Scale)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="upper left", fontsize=8.0, frameon=True)
    plt.tight_layout()
    out_img = PLOTS_DIR / "backtest_10y_macro_gate.png"
    plt.savefig(out_img, dpi=160, bbox_inches="tight")
    plt.close(fig)
    (OUTPUTS_DIR / "backtest_10y_macro_gate.json").write_text(
        json.dumps({"10y": rows_10y, "oos": rows_oos, "yearly": yr_rows}, indent=2), encoding="utf-8"
    )
    logger.info(f"Saved macro gate plot -> {out_img}")


if __name__ == "__main__":
    main()
