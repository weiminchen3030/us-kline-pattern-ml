"""Fast 10-Year (2016-2026) & 3-Year Strict OOS (2024-2026) Backtest using cached 10Y scan:
Tests the realistic $5,000 Profit-Pool Option Engine (never drains principal, never starves in bull years!)
and Spread-Only low-cost contracts, with Dual SPY Gate (SPY > MA60 + Pattern Bear Cooldown).
"""
from __future__ import annotations

import json
import logging
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analyze_ma_alignment_combos import _score_ml_probs
from backtest_10slot_portfolio import build_spy_gates
from backtest_10y_confluence_and_hybrid import START_10Y, _yearly_returns
from backtest_10y_macro_gate import CACHE_PATH
from backtest_dual_track_exit import run_dual_track_portfolio
from backtest_rr_exits import compute_structural_sl
from config import MODELS_DIR, OUTPUTS_DIR, PLOTS_DIR, RAW_DATA_DIR, VAL_END
from simulate_5k_account import Opt5KPos, SINGLE_FEE, SPREAD_FEE, SPREAD_RT_SLIP, _price_pos
from simulate_call_options import OPTION_RT_SPREAD, RISK_FREE_RATE, bs_call_price, strike_for_target_delta
from validate_sp500_and_ew import _equity_stats

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def run_profit_pool_sim(
    dates: pd.DatetimeIndex,
    panels: dict[str, pd.DataFrame],
    iv_panel: pd.DataFrame,
    spy_gates: pd.DataFrame,
    spy_gt_ma60: pd.Series,
    eq_core_unit: pd.Series,
    cm_opt: dict,
    sm_opt: dict,
    initial_capital: float = 5_000.0,
    init_opt_frac: float = 0.0,         # 0.0 = start 100% in Stock Core, fund options purely from profits!
    profit_skim_pct: float = 0.25,      # Skim 25% of positive monthly Stock Core gains into Option Profit Pool
    max_opt_share: float = 0.20,        # Cap Option Pool at 20% of total equity (lock excess back to Stock Core!)
    unlock_equity: float = 5_000.0,     # Only skim/open options when total equity >= unlock_equity
    spread_only: bool = False,          # True = always use Bull Call Spread (65Δ/25Δ) to keep contract cost low
    opt_slots: int = 2,
    dte_days: int = 60,
    long_delta: float = 0.65,
    short_delta: float = 0.25,
) -> tuple[pd.Series, dict]:
    full_dates = panels["close"].index
    full_date_to_idx = {d: i for i, d in enumerate(full_dates)}
    low_arrays = {t: panels["low"][t].to_numpy(dtype=float) for t in panels["low"].columns}

    H = panels["high"].reindex(dates)
    C = panels["close"].reindex(dates)
    A = panels["atr"].reindex(dates)
    IV = iv_panel.reindex(dates).ffill().fillna(0.30)
    gates = spy_gates.reindex(dates).fillna(False)
    macro_ok = spy_gt_ma60.reindex(dates).fillna(False)
    r_core = eq_core_unit.reindex(dates).pct_change().fillna(0.0).to_numpy(dtype=float)

    core_val = initial_capital * (1.0 - init_opt_frac)
    opt_cash = initial_capital * init_opt_frac
    core_month_start = core_val
    positions: dict[str, Opt5KPos] = {}
    eq_dollars = np.full(len(dates), initial_capital, dtype=float)

    closed_trades = []
    trades_by_year: dict[int, int] = {}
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
                    closed_trades.append((max(proceeds, 0.0) / cost_basis) - 1.0)
                    to_close.append(tk)

            for tk in to_close:
                del positions[tk]

        spy_s_bear = bool(gates.at[dt, "spy_short_bear"])
        spy_c_bear = bool(gates.at[dt, "spy_chart_bear"])
        is_macro_green = bool(macro_ok.at[dt])
        opt_allowed = (not spy_c_bear) and is_macro_green

        # Month-start Profit-Pool Skim & Cap Lock
        opt_mv = sum(p.contracts * 100.0 * p.curr_px for p in positions.values())
        if i > 0 and dates[i].month != dates[i - 1].month:
            total_eq = core_val + opt_cash + opt_mv
            opt_tot = opt_cash + opt_mv
            cap_opt = total_eq * max_opt_share

            # 1) If Option Pool > max_opt_share -> lock excess profits into Stock Core!
            if opt_tot > cap_opt:
                excess = min(opt_tot - cap_opt, opt_cash)
                core_val += excess
                opt_cash -= excess
            # 2) Else if Stock Core made a profit last month & total_eq >= unlock_equity & SPY > MA60:
            #    skim `profit_skim_pct` of Stock Core's monthly profit into Option Profit Pool (never touches principal!)
            elif (core_val > core_month_start) and (total_eq >= unlock_equity) and opt_allowed:
                monthly_gain = core_val - core_month_start
                skim = min(monthly_gain * profit_skim_pct, max(cap_opt - opt_tot, 0.0))
                if skim > 0:
                    core_val -= skim
                    opt_cash += skim
            core_month_start = core_val

        # Open new option trades ONLY on Dual Green Gate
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

                if not spread_only:
                    p_single = bs_call_price(px, k_long, T0, RISK_FREE_RATE, iv)
                    c_single = 100.0 * p_single * (1.0 + 0.5 * OPTION_RT_SPREAD) + SINGLE_FEE
                    if p_single > 0.10 and c_single <= avail:
                        chosen_spread = False
                        entry_px = p_single
                        k_short_use = None
                        one_cost = c_single

                if entry_px == 0.0 and k_short_cand > k_long * 1.01:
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
                trades_by_year[dt.year] = trades_by_year.get(dt.year, 0) + 1

                pat = row[pat_key]
                sl_p = compute_structural_sl(pat, leg, px, atr, low_arrays[tk], full_i)
                risk_r = max(px - sl_p, px * 0.02)
                positions[tk] = Opt5KPos(
                    ticker=tk, leg=leg, is_spread=chosen_spread, contracts=n_contracts,
                    entry_stock_px=px, entry_px=entry_px, curr_px=entry_px,
                    k_long=k_long, k_short=k_short_use, expiry_date=dt + pd.Timedelta(days=dte_days),
                    entry_atr=atr, risk_r=risk_r, sl_stock_px=sl_p,
                    stagnation_days=40 if leg == "chart_long" else 7,
                    runner_threshold_r=1.5 if leg == "chart_long" else 1.0,
                    max_runner_days=60 if leg == "chart_long" else 20,
                    trail_atr=2.5, best_stock_px=px,
                )

        if opt_allowed and (core_val + opt_cash + opt_mv >= unlock_equity) and dt in cm_opt:
            _try_open(cm_opt[dt], "chart_long", "chart_pattern")
        if opt_allowed and (not spy_s_bear) and (core_val + opt_cash + opt_mv >= unlock_equity) and len(positions) < opt_slots and dt in sm_opt:
            _try_open(sm_opt[dt], "short_long", "short_pattern")

        opt_mv_end = sum(p.contracts * 100.0 * p.curr_px for p in positions.values())
        eq_dollars[i] = max(core_val + opt_cash + opt_mv_end, 1.0)

    eq_s = pd.Series(eq_dollars, index=dates)
    st = _equity_stats(eq_s / initial_capital)
    st["final_dollars"] = round(float(eq_s.iloc[-1]), 2)
    st["opt_trades"] = int(len(closed_trades))
    st["opt_win_rate"] = round(float(np.mean(np.array(closed_trades) > 0)) * 100.0, 1) if closed_trades else 0.0
    st["active_years"] = len([y for y, c in trades_by_year.items() if c > 0])
    st["sgl_sprd"] = f"{n_single}/{n_spread}"
    return eq_s, st


def main() -> None:
    spy_gates = build_spy_gates()
    spy_raw = pd.read_csv(RAW_DATA_DIR / "SPY.csv", index_col=0, parse_dates=True)
    all_dates = spy_gates.index[spy_gates.index >= START_10Y]
    oos_dates = spy_gates.index[spy_gates.index > pd.Timestamp(VAL_END)]

    spy_c = spy_raw["Close"]
    spy_gt_ma60 = (spy_c > spy_c.rolling(60, min_periods=60).mean()).reindex(spy_gates.index).fillna(False)

    bundle = pd.read_pickle(CACHE_PATH)
    panel_dfs, iv_panel = bundle["panel_dfs"], bundle["iv_panel"]
    c_all, s_all = bundle["c_all"].copy(), bundle["s_all"].copy()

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
    cp_b2 = c_all.copy(); cp_b2["ml_prob"] = cp_b2["ml_b2"]; cp_b2["rank_score"] = cp_b2["ml_b2"] + ma_b_c
    sp_b2 = s_all.copy(); sp_b2["ml_prob"] = sp_b2["ml_b2"]; sp_b2["rank_score"] = sp_b2["ml_b2"]
    cm_b2, sm_b2 = _to_maps(cp_b2, sp_b2)

    cp_a1 = c_all.copy(); cp_a1["ml_prob"] = cp_a1["ml_a1"]; cp_a1["rank_score"] = cp_a1["ml_a1"] + ma_b_c
    sp_a1 = s_all.copy(); sp_a1["ml_prob"] = sp_a1["ml_a1"]; sp_a1["rank_score"] = sp_a1["ml_a1"]

    cp_a1_up = cp_a1[~cp_a1["is_trap"]].copy()
    cp_a1_up["rank_score"] = cp_a1_up["rank_score"] + 0.05 * cp_a1_up["is_golden"].astype(float)
    cm_a1_up, sm_a1_up = _to_maps(cp_a1_up, sp_a1)

    cp_a1_ct = cp_a1[cp_a1["is_cross_5d"] & (~cp_a1["is_trap"])].copy()
    cp_a1_ct["rank_score"] = cp_a1_ct["rank_score"] + 0.05 * cp_a1_ct["is_golden"].astype(float)
    cm_a1_ct, _ = _to_maps(cp_a1_ct, sp_a1.iloc[0:0].copy())

    kw_stock = dict(close_only_sl=True, stagnation_days_chart=40, runner_r=1.5, tp_r=None, trail_atr=2.5)
    eq_b2_10y, _ = run_dual_track_portfolio(all_dates, panel_dfs, spy_gates, cm_b2, sm_b2, use_spy_gate=False, max_slots=5, **kw_stock)
    eq_b2_oos, _ = run_dual_track_portfolio(oos_dates, panel_dfs, spy_gates, cm_b2, sm_b2, use_spy_gate=False, max_slots=5, **kw_stock)

    spy_10y = 5000.0 * (spy_gates.loc[all_dates, "spy_close"] / spy_gates.loc[all_dates, "spy_close"].iloc[0])
    spy_oos = 5000.0 * (spy_gates.loc[oos_dates, "spy_close"] / spy_gates.loc[oos_dates, "spy_close"].iloc[0])

    specs = [
        ("1. ProfitPool(Skim25%,Cap15%) Hybrid [CrossTF]", cm_a1_ct, {}, dict(init_opt_frac=0.0, profit_skim_pct=0.25, max_opt_share=0.15, spread_only=False)),
        ("2. ProfitPool(Skim25%,Cap15%) SpreadOnly [CrossTF]", cm_a1_ct, {}, dict(init_opt_frac=0.0, profit_skim_pct=0.25, max_opt_share=0.15, spread_only=True)),
        ("3. ProfitPool(Skim25%,Cap15%) SpreadOnly [Golden]", cm_a1_up, sm_a1_up, dict(init_opt_frac=0.0, profit_skim_pct=0.25, max_opt_share=0.15, spread_only=True)),
        ("4. ProfitPool(Skim20%,Cap10%) SpreadOnly [CrossTF]", cm_a1_ct, {}, dict(init_opt_frac=0.0, profit_skim_pct=0.20, max_opt_share=0.10, spread_only=True)),
        ("5. ProfitPool(Skim20%,Cap10%) Hybrid [Golden]", cm_a1_up, sm_a1_up, dict(init_opt_frac=0.0, profit_skim_pct=0.20, max_opt_share=0.10, spread_only=False)),
        ("6. Unlock@$10K(Skim25%,Cap15%) SpreadOnly [CrossTF]", cm_a1_ct, {}, dict(init_opt_frac=0.0, profit_skim_pct=0.25, max_opt_share=0.15, unlock_equity=10_000.0, spread_only=True)),
    ]

    r10, r3 = [], []
    for nm, eq_s in [("SPY Buy & Hold", spy_10y), ("100% Stock Core B2 (5sl)", 5000.0 * eq_b2_10y)]:
        st = _equity_stats(eq_s / 5000.0)
        r10.append({"Strategy": nm, "Trd": 0, "ActYr": 0, "Win%": 0.0, "Ann10Y%": st["ann_ret_pct"], "Shp10Y": st["sharpe"], "DD10Y%": st["max_dd_pct"], "Calmar": st["calmar"], "End10Y": f"${eq_s.iloc[-1]:,.0f}"})
    for nm, eq_s in [("SPY Buy & Hold", spy_oos), ("100% Stock Core B2 (5sl)", 5000.0 * eq_b2_oos)]:
        st = _equity_stats(eq_s / 5000.0)
        r3.append({"Strategy": nm, "Trd": 0, "ActYr": 0, "Win%": 0.0, "AnnOOS%": st["ann_ret_pct"], "ShpOOS": st["sharpe"], "DDOOS%": st["max_dd_pct"], "Calmar": st["calmar"], "EndOOS": f"${eq_s.iloc[-1]:,.0f}"})

    curves = {"SPY Buy & Hold": spy_10y, "100% Stock Core B2 (5sl)": 5000.0 * eq_b2_10y}
    for nm, cm_o, sm_o, kw in specs:
        eq10, st10 = run_profit_pool_sim(all_dates, panel_dfs, iv_panel, spy_gates, spy_gt_ma60, eq_b2_10y, cm_o, sm_o, **kw)
        eq3, st3 = run_profit_pool_sim(oos_dates, panel_dfs, iv_panel, spy_gates, spy_gt_ma60, eq_b2_oos, cm_o, sm_o, **kw)
        curves[nm] = eq10
        r10.append({"Strategy": nm, "Trd": st10["opt_trades"], "ActYr": st10["active_years"], "Win%": st10["opt_win_rate"], "Ann10Y%": st10["ann_ret_pct"], "Shp10Y": st10["sharpe"], "DD10Y%": st10["max_dd_pct"], "Calmar": st10["calmar"], "End10Y": f"${st10['final_dollars']:,.0f}"})
        r3.append({"Strategy": nm, "Trd": st3["opt_trades"], "ActYr": st3["active_years"], "Win%": st3["opt_win_rate"], "AnnOOS%": st3["ann_ret_pct"], "ShpOOS": st3["sharpe"], "DDOOS%": st3["max_dd_pct"], "Calmar": st3["calmar"], "EndOOS": f"${st3['final_dollars']:,.0f}"})

    print("\n=== 10-YEAR PROFIT-POOL & SPREAD-ONLY ENGINE (2016-2026, $5,000 START, SPY>MA60) ===")
    print(pd.DataFrame(r10).to_string(index=False))
    print("\n=== 3-YEAR STRICT OOS (2024-2026, $5,000 START, SPY>MA60) ===")
    print(pd.DataFrame(r3).to_string(index=False))


if __name__ == "__main__":
    main()
