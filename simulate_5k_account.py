"""Realistic $5,000 Account Simulator: Plan A (100% Stock), Plan B (Single Call), Plan C (Bull Call Spread), Plan B+C Hybrid.

Exact integer-contract pricing on 499 S&P 500 stocks (2024-2026 OOS):
- Single Call: $0.65/contract/side + 2.0% round-trip spread
- Bull Call Spread (Buy 65Δ Call, Sell 25Δ Call, 60 DTE): $1.30/spread/side (2 legs) + 2.5% round-trip spread
- Monthly rebalancing back to 70% Stock Core (5 slots) / 30% Option Satellite
"""

from __future__ import annotations

import json
import logging
import warnings
from dataclasses import dataclass
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import DATA_DIR, MODELS_DIR, OUTPUTS_DIR, PLOTS_DIR, RAW_DATA_DIR, VAL_END
from analyze_ma_alignment_combos import _score_ml_probs
from backtest_10slot_portfolio import build_spy_gates
from backtest_dual_track_exit import run_dual_track_portfolio
from backtest_rr_exits import compute_structural_sl
from features import REGIME_FEATURE_COLS, add_base_features, compute_atr
from patterns_chart import scan_chart_patterns_for_df
from patterns_short import detect_short_term_patterns
from simulate_call_options import OPTION_RT_SPREAD, RISK_FREE_RATE, bs_call_price, strike_for_target_delta
from validate_sp500_and_ew import _equity_stats

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

SINGLE_FEE = 0.65
SPREAD_FEE = 1.30          # 2 legs x $0.65
SPREAD_RT_SLIP = 0.025     # 2.5% round-trip bid-ask slippage on 2-leg spread


@dataclass
class Opt5KPos:
    ticker: str
    leg: str
    is_spread: bool
    contracts: int
    entry_stock_px: float
    entry_px: float            # option or spread price per share
    curr_px: float
    k_long: float
    k_short: float | None      # None for single Call, strike for Bull Call Spread
    expiry_date: pd.Timestamp
    entry_atr: float
    risk_r: float
    sl_stock_px: float
    stagnation_days: int
    runner_threshold_r: float
    max_runner_days: int
    trail_atr: float
    best_stock_px: float
    is_runner: bool = False
    days_held: int = 0


def _price_pos(S: float, k_long: float, k_short: float | None, T: float, iv: float) -> float:
    c_long = bs_call_price(S, k_long, T, RISK_FREE_RATE, iv)
    if k_short is None:
        return c_long
    c_short = bs_call_price(S, k_short, T, RISK_FREE_RATE, iv)
    return max(c_long - c_short, 0.01)


def run_5k_simulation(
    dates: pd.DatetimeIndex,
    panels: dict[str, pd.DataFrame],
    iv_panel: pd.DataFrame,
    spy_gates: pd.DataFrame,
    eq_core_unit: pd.Series,
    cm_opt: dict,
    sm_opt: dict,
    option_mode: str,          # "single", "spread", or "hybrid"
    opt_slots: int = 2,
    long_delta: float = 0.65,
    short_delta: float = 0.25,
    dte_days: int = 60,
    initial_capital: float = 5_000.0,
    w_core: float = 0.70,
    monthly_rebal: bool = True,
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
    r_core = eq_core_unit.reindex(dates).pct_change().fillna(0.0).to_numpy(dtype=float)

    core_val = initial_capital * w_core
    opt_cash = initial_capital * (1.0 - w_core)
    positions: dict[str, Opt5KPos] = {}
    eq_dollars = np.full(len(dates), initial_capital, dtype=float)

    closed_trades = []
    skipped_expensive = 0
    n_single_opened = 0
    n_spread_opened = 0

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

                # For Bull Call Spread: take profit if >= 80% of max spread value captured!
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
                    closed_trades.append({"ticker": tk, "is_spread": pos.is_spread, "net_ret": net_ret})
                    to_close.append(tk)

            for tk in to_close:
                del positions[tk]

        # Monthly Rebalance (70% Core / 30% Option)
        opt_mv = sum(p.contracts * 100.0 * p.curr_px for p in positions.values())
        if monthly_rebal and i > 0 and dates[i].month != dates[i - 1].month:
            total_eq = core_val + opt_cash + opt_mv
            target_core = total_eq * w_core
            diff_core = target_core - core_val
            if diff_core > 0:
                transfer = min(diff_core, opt_cash)
                core_val += transfer
                opt_cash -= transfer
            else:
                transfer = min(-diff_core, core_val * 0.5)
                core_val -= transfer
                opt_cash += transfer

        # Open new positions when SPY Green Light is ON
        spy_s_bear = bool(gates.at[dt, "spy_short_bear"])
        spy_c_bear = bool(gates.at[dt, "spy_chart_bear"])
        full_i = full_date_to_idx[dt]
        opt_sleeve_eq = opt_cash + sum(p.contracts * 100.0 * p.curr_px for p in positions.values())
        slot_budget = opt_sleeve_eq / float(opt_slots)

        def _try_open(cand_list: list[dict], leg: str, pat_key: str) -> None:
            nonlocal opt_cash, skipped_expensive, n_single_opened, n_spread_opened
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

                if option_mode in ("single", "hybrid"):
                    p_single = bs_call_price(px, k_long, T0, RISK_FREE_RATE, iv)
                    c_single = 100.0 * p_single * (1.0 + 0.5 * OPTION_RT_SPREAD) + SINGLE_FEE
                    if p_single > 0.10 and c_single <= avail:
                        chosen_spread = False
                        entry_px = p_single
                        k_short_use = None
                        one_cost = c_single

                if (option_mode == "spread") or (option_mode == "hybrid" and entry_px == 0.0):
                    if k_short_cand > k_long * 1.01:
                        p_sp = _price_pos(px, k_long, k_short_cand, T0, iv)
                        c_sp = 100.0 * p_sp * (1.0 + 0.5 * SPREAD_RT_SLIP) + SPREAD_FEE
                        if p_sp > 0.15 and c_sp <= avail:
                            chosen_spread = True
                            entry_px = p_sp
                            k_short_use = k_short_cand
                            one_cost = c_sp

                if entry_px == 0.0 or one_cost > avail:
                    skipped_expensive += 1
                    continue

                n_contracts = int(avail // one_cost)
                if n_contracts < 1:
                    skipped_expensive += 1
                    continue

                opt_cash -= n_contracts * one_cost
                if chosen_spread:
                    n_spread_opened += 1
                else:
                    n_single_opened += 1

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

        if (not spy_c_bear) and dt in cm_opt:
            _try_open(cm_opt[dt], "chart_long", "chart_pattern")
        if (not spy_s_bear) and (not spy_c_bear) and len(positions) < opt_slots and dt in sm_opt:
            _try_open(sm_opt[dt], "short_long", "short_pattern")

        opt_mv_end = sum(p.contracts * 100.0 * p.curr_px for p in positions.values())
        eq_dollars[i] = max(core_val + opt_cash + opt_mv_end, 1.0)

    eq_s = pd.Series(eq_dollars, index=dates)
    st = _equity_stats(eq_s / initial_capital)
    st["final_dollars"] = round(float(eq_s.iloc[-1]), 2)
    st["opt_trades"] = int(len(closed_trades))
    st["n_single"] = int(n_single_opened)
    st["n_spread"] = int(n_spread_opened)
    st["skipped_expensive"] = int(skipped_expensive)
    if closed_trades:
        rets = np.array([t["net_ret"] for t in closed_trades], dtype=float)
        st["opt_win_rate"] = round(float(np.mean(rets > 0)) * 100.0, 1)
    else:
        st["opt_win_rate"] = 0.0
    return eq_s, st


def main() -> None:
    spy_gates = build_spy_gates()
    spy_raw = pd.read_csv(RAW_DATA_DIR / "SPY.csv", index_col=0, parse_dates=True)
    all_dates = spy_gates.index[200:]
    test_dates = all_dates[all_dates > pd.Timestamp(VAL_END)]

    sp500_data = pd.read_pickle(DATA_DIR / "sp500_ohlcv_2022_2026.pkl")
    short_meta_31 = joblib.load(MODELS_DIR / "short_term_return_meta.joblib")
    chart_meta_31 = joblib.load(MODELS_DIR / "chart_pattern_return_meta.joblib")
    short_meta_500 = joblib.load(MODELS_DIR / "sp500_short_term_return_meta.joblib")
    chart_meta_500 = joblib.load(MODELS_DIR / "sp500_chart_pattern_return_meta.joblib")

    panels = {"open": {}, "high": {}, "low": {}, "close": {}, "atr": {}}
    iv_dict = {}
    c_rows, s_rows = [], []
    val_end_ts = pd.Timestamp(VAL_END)
    logger.info("Loading 499 S&P 500 OOS setups for $5,000 Plan B & Plan C simulation...")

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

        s_df = detect_short_term_patterns(feat_df)
        s_pos = s_df[(s_df.index > val_end_ts) & (s_df["short_bias"] == 1)].copy()
        if not s_pos.empty:
            s_pos["ma_regime"] = ma_reg.reindex(s_pos.index)
            s_pos["ticker"] = t
            s_pos["date"] = s_pos.index
            s_rows.append(s_pos.reset_index(drop=True))

        oos_pos = np.where(feat_df.index > val_end_ts)[0]
        if len(oos_pos) > 0:
            min_hist = max(200, int(oos_pos[0]))
            c_df = scan_chart_patterns_for_df(feat_df, ticker=t, stride=3, min_history=min_hist)
            c_pos = c_df[c_df["chart_bias"] == 1].copy()
            if not c_pos.empty:
                c_pos["date"] = pd.to_datetime(c_pos["date"])
                reg_sub = feat_df[REGIME_FEATURE_COLS].copy()
                reg_sub["ma_regime"] = ma_reg
                reg_sub["date"] = reg_sub.index
                c_pos = c_pos.merge(reg_sub, on="date", how="left")
                c_rows.append(c_pos)

    panel_dfs = {k: pd.DataFrame(v).sort_index() for k, v in panels.items()}
    iv_panel = pd.DataFrame(iv_dict).sort_index()
    c_all = pd.concat(c_rows, ignore_index=True)
    s_all = pd.concat(s_rows, ignore_index=True)

    def _make_maps(c_meta, s_meta):
        cp = c_all.copy()
        cp["ml_prob"] = _score_ml_probs(cp, c_meta, "chart_pattern", "chart_bias")
        cp["rank_score"] = cp["ml_prob"] + 0.15 * cp["ma_regime"].isin(["neutral_ma", "bear_ma"]).astype(int)
        sp = s_all.copy()
        sp["ml_prob"] = _score_ml_probs(sp, s_meta, "short_pattern", "short_bias")
        cm = {pd.Timestamp(dt): g.sort_values("rank_score", ascending=False)[["ticker", "chart_pattern", "ma_regime", "ml_prob", "rank_score"]].to_dict("records") for dt, g in cp.groupby("date")}
        sm = {pd.Timestamp(dt): g.sort_values("ml_prob", ascending=False)[["ticker", "short_pattern", "ma_regime", "ml_prob"]].to_dict("records") for dt, g in sp.groupby("date")}
        return cm, sm

    cm_31, sm_31 = _make_maps(chart_meta_31, short_meta_31)
    cm_500, sm_500 = _make_maps(chart_meta_500, short_meta_500)

    kw_stock = dict(close_only_sl=True, stagnation_days_chart=40, runner_r=1.5, tp_r=None, trail_atr=2.5)
    eq_b2_5, _ = run_dual_track_portfolio(test_dates, panel_dfs, spy_gates, cm_500, sm_500, use_spy_gate=False, max_slots=5, **kw_stock)

    spy_eq = spy_gates.loc[test_dates, "spy_close"]
    spy_5k = 5_000.0 * (spy_eq / spy_eq.iloc[0])
    plan_a_5k = 5_000.0 * eq_b2_5

    runs = [
        ("5K_SPY_BuyHold", spy_5k, {**_equity_stats(spy_5k / 5_000.0), "final_dollars": round(float(spy_5k.iloc[-1]), 2), "opt_trades": 0, "opt_win_rate": 0.0, "skipped_expensive": 0, "n_single": 0, "n_spread": 0}),
        ("PlanA_100%_Stock_B2(5slots)", plan_a_5k, {**_equity_stats(plan_a_5k / 5_000.0), "final_dollars": round(float(plan_a_5k.iloc[-1]), 2), "opt_trades": 0, "opt_win_rate": 0.0, "skipped_expensive": 0, "n_single": 0, "n_spread": 0}),
    ]

    configs = [
        ("PlanB1_SingleCall(2slots,65Δ,60d)", dict(option_mode="single", opt_slots=2, long_delta=0.65, dte_days=60)),
        ("PlanB2_SingleCall(2slots,55Δ,60d)", dict(option_mode="single", opt_slots=2, long_delta=0.55, dte_days=60)),
        ("PlanC1_BullSpread(2slots,65/25Δ,60d)", dict(option_mode="spread", opt_slots=2, long_delta=0.65, short_delta=0.25, dte_days=60)),
        ("PlanC2_BullSpread(3slots,65/25Δ,60d)", dict(option_mode="spread", opt_slots=3, long_delta=0.65, short_delta=0.25, dte_days=60)),
        ("PlanBC_Hybrid(2slots,65Δ_or_Spread)", dict(option_mode="hybrid", opt_slots=2, long_delta=0.65, short_delta=0.25, dte_days=60)),
    ]

    for name, kw in configs:
        eq_d, st = run_5k_simulation(test_dates, panel_dfs, iv_panel, spy_gates, eq_b2_5, cm_31, sm_31, **kw)
        runs.append((name, eq_d, st))

    rows = []
    res_json = {}
    for name, _, st in runs:
        res_json[name] = st
        rows.append({
            "Portfolio": name,
            "OptTrades": st["opt_trades"],
            "Sgl/Sprd": f"{st['n_single']}/{st['n_spread']}",
            "OptWin%": st["opt_win_rate"],
            "Skipped": st["skipped_expensive"],
            "AnnRet%": st["ann_ret_pct"],
            "Sharpe": st["sharpe"],
            "MaxDD%": st["max_dd_pct"],
            "Calmar": st["calmar"],
            "Final_USD": f"${st['final_dollars']:,.0f}",
        })

    print("\n=== REALISTIC $5,000 ACCOUNT SIMULATION: PLAN A vs B vs C vs B+C (S&P 500 OOS 2024-2026) ===")
    print(pd.DataFrame(rows).to_string(index=False))

    fig, ax = plt.subplots(figsize=(13.0, 6.2))
    palette = ["#212121", "#757575", "#1e88e5", "#fb8c00", "#2e7d32", "#00897b", "#8e24aa"]
    lss = ["--", ":", "-", "-.", "-", "--", "-"]
    for (name, eq_d, st), col, ls in zip(runs, palette, lss):
        lbl = f"{name} | End USD {st['final_dollars']:,.0f} (Ann {st['ann_ret_pct']:+.1f}%, Shp {st['sharpe']:.2f}, DD {st['max_dd_pct']:.1f}%)"
        ax.plot(eq_d.index, eq_d, color=col, ls=ls, lw=2.3 if "PlanC" in name or "PlanBC" in name else 1.8, label=lbl)
    ax.set_title("Realistic USD 5,000 Account: Single Call (Plan B) vs Bull Call Spread (Plan C) vs Hybrid (2024-2026)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Account Value (USD)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", fontsize=8.0, frameon=True)
    ax.tick_params(axis="x", rotation=20)
    plt.tight_layout()
    out_img = PLOTS_DIR / "realistic_5k_simulation.png"
    plt.savefig(out_img, dpi=160, bbox_inches="tight")
    plt.close(fig)
    (OUTPUTS_DIR / "realistic_5k_results.json").write_text(json.dumps(res_json, indent=2), encoding="utf-8")
    logger.info(f"Saved realistic $5K plot -> {out_img}")


if __name__ == "__main__":
    main()
