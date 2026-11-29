"""Realistic $10,000 Account Simulator with INTEGER Option Contracts (1 contract = 100 shares).

Enforces real-world $10K constraints on 499 S&P 500 stocks (2024-2026 OOS):
- Starting capital: $10,000 ($7,000 Stock Core + $3,000 Green-Light Call Satellite)
- Option contracts MUST be integers >= 1 (cost = opt_px * 100 * contracts + $0.65/contract commission + 1% half-spread)
- If 1 contract costs > available slot budget, SKIP ticker and look down the ranked S&P 500 list for an affordable candidate!
- Exact monthly rebalancing between Stock Core (70%) and Call Satellite (30%)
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

from config import DATA_DIR, MODELS_DIR, OUTPUTS_DIR, PLOTS_DIR, RAW_DATA_DIR, TRANSACTION_COST, VAL_END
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

PER_CONTRACT_FEE = 0.65  # IBKR / Schwab standard ~$0.65 per option contract per side


@dataclass
class IntOptionPos:
    ticker: str
    leg: str
    contracts: int             # strictly integer >= 1
    entry_stock_px: float
    entry_opt_px: float
    curr_opt_px: float
    strike: float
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


def run_integer_10k_core_satellite(
    dates: pd.DatetimeIndex,
    panels: dict[str, pd.DataFrame],
    iv_panel: pd.DataFrame,
    spy_gates: pd.DataFrame,
    eq_core_unit: pd.Series,   # normalized ($1.00) daily equity curve of 7-slot Stock Core
    cm_opt: dict,
    sm_opt: dict,
    initial_capital: float = 10_000.0,
    w_core: float = 0.70,
    opt_slots: int = 3,
    target_delta: float = 0.70,
    dte_days: int = 60,
    monthly_rebal: bool = True,
    ml_floor_short: float = 0.48,
) -> tuple[pd.Series, dict]:
    """Simulate exact $10,000 account with fractional/whole Stock Core + INTEGER-CONTRACT Call Satellite."""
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
    positions: dict[str, IntOptionPos] = {}
    eq_dollars = np.full(len(dates), initial_capital, dtype=float)

    half_spread = 0.5 * OPTION_RT_SPREAD
    closed_opt_trades = []
    skipped_too_expensive = 0
    opened_count = 0

    for i, dt in enumerate(dates):
        # 1. Update Stock Core sleeve
        if i > 0:
            core_val *= (1.0 + r_core[i])

        # 2. Mark-to-market & exit existing INTEGER Call positions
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
                pos.curr_opt_px = bs_call_price(curr_c, pos.strike, T_rem, RISK_FREE_RATE, curr_iv)

                eff_sl = pos.sl_stock_px
                if pos.is_runner:
                    eff_sl = max(eff_sl, pos.best_stock_px - pos.trail_atr * pos.entry_atr)

                should_exit = False
                if curr_c <= eff_sl or cal_dte_left <= 7:
                    should_exit = True
                elif (not pos.is_runner) and (curr_c >= pos.entry_stock_px + pos.runner_threshold_r * pos.risk_r):
                    pos.is_runner = True
                    pos.sl_stock_px = max(pos.sl_stock_px, pos.entry_stock_px)

                if (not should_exit) and (not pos.is_runner) and (pos.days_held >= pos.stagnation_days):
                    should_exit = True
                if (not should_exit) and (pos.days_held >= pos.max_runner_days):
                    should_exit = True

                pos.best_stock_px = max(pos.best_stock_px, curr_h)

                if should_exit:
                    proceeds = pos.contracts * 100.0 * pos.curr_opt_px * (1.0 - half_spread) - pos.contracts * PER_CONTRACT_FEE
                    opt_cash += max(proceeds, 0.0)
                    cost_basis = pos.contracts * 100.0 * pos.entry_opt_px * (1.0 + half_spread) + pos.contracts * PER_CONTRACT_FEE
                    net_ret = (max(proceeds, 0.0) / cost_basis) - 1.0
                    closed_opt_trades.append({"ticker": tk, "contracts": pos.contracts, "net_ret": net_ret, "cost": cost_basis})
                    to_close.append(tk)

            for tk in to_close:
                del positions[tk]

        # 3. Monthly Rebalance between Stock Core (70%) and Option Cash/MV (30%)
        opt_mv = sum(p.contracts * 100.0 * p.curr_opt_px for p in positions.values())
        if monthly_rebal and i > 0 and dates[i].month != dates[i - 1].month:
            total_eq = core_val + opt_cash + opt_mv
            target_core = total_eq * w_core
            # Transfer cash between core and opt_cash (cannot withdraw locked option MV; only sweep available cash)
            diff_core = target_core - core_val  # >0 means sweep excess option cash into core
            if diff_core > 0:
                transfer = min(diff_core, opt_cash)
                core_val += transfer
                opt_cash -= transfer
            else:
                # Top up option cash from core back to 30% target
                transfer = min(-diff_core, core_val * 0.5)
                core_val -= transfer
                opt_cash += transfer

        # 4. Open new INTEGER Call positions when SPY Green Light is ON
        spy_s_bear = bool(gates.at[dt, "spy_short_bear"])
        spy_c_bear = bool(gates.at[dt, "spy_chart_bear"])
        full_i = full_date_to_idx[dt]
        opt_sleeve_eq = opt_cash + sum(p.contracts * 100.0 * p.curr_opt_px for p in positions.values())
        slot_budget = opt_sleeve_eq / float(opt_slots)

        def _try_open(cand_list: list[dict], leg: str, pat_key: str) -> None:
            nonlocal opt_cash, skipped_too_expensive, opened_count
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
                K = strike_for_target_delta(px, T0, RISK_FREE_RATE, iv, target_delta)
                opt0 = bs_call_price(px, K, T0, RISK_FREE_RATE, iv)
                if opt0 <= 0.10:
                    continue

                one_contract_cost = 100.0 * opt0 * (1.0 + half_spread) + PER_CONTRACT_FEE
                avail = min(opt_cash, slot_budget * 1.15)  # allow slight 15% flex so a $1,050 contract fits a $1,000 slot
                n_contracts = int(avail // one_contract_cost)
                if n_contracts < 1:
                    skipped_too_expensive += 1
                    continue

                total_cost = n_contracts * one_contract_cost
                opt_cash -= total_cost
                opened_count += 1

                pat = row[pat_key]
                sl_p = compute_structural_sl(pat, leg, px, atr, low_arrays[tk], full_i)
                risk_r = max(px - sl_p, px * 0.02)
                positions[tk] = IntOptionPos(
                    ticker=tk,
                    leg=leg,
                    contracts=n_contracts,
                    entry_stock_px=px,
                    entry_opt_px=opt0,
                    curr_opt_px=opt0,
                    strike=K,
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

        opt_mv_end = sum(p.contracts * 100.0 * p.curr_opt_px for p in positions.values())
        eq_dollars[i] = max(core_val + opt_cash + opt_mv_end, 1.0)

    eq_s = pd.Series(eq_dollars, index=dates)
    st = _equity_stats(eq_s / initial_capital)
    st["final_dollars"] = round(float(eq_s.iloc[-1]), 2)
    st["opt_trades"] = int(len(closed_opt_trades))
    st["skipped_expensive"] = int(skipped_too_expensive)
    if closed_opt_trades:
        rets = np.array([t["net_ret"] for t in closed_opt_trades], dtype=float)
        st["opt_win_rate"] = round(float(np.mean(rets > 0)) * 100.0, 1)
        st["opt_avg_cost$"] = round(float(np.mean([t["cost"] for t in closed_opt_trades])), 0)
    else:
        st["opt_win_rate"] = 0.0
        st["opt_avg_cost$"] = 0.0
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
    logger.info(f"Loading 499 S&P 500 OOS setups for $10,000 integer-contract simulation...")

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
    eq_b2_10, _ = run_dual_track_portfolio(test_dates, panel_dfs, spy_gates, cm_500, sm_500, use_spy_gate=False, max_slots=10, **kw_stock)
    eq_b2_7, _ = run_dual_track_portfolio(test_dates, panel_dfs, spy_gates, cm_500, sm_500, use_spy_gate=False, max_slots=7, **kw_stock)

    spy_eq = spy_gates.loc[test_dates, "spy_close"]
    spy_10k = 10_000.0 * (spy_eq / spy_eq.iloc[0])
    b2_10k = 10_000.0 * eq_b2_10

    runs = [
        ("$10K_SPY_BuyHold", spy_10k, {**_equity_stats(spy_10k / 10_000.0), "final_dollars": round(float(spy_10k.iloc[-1]), 2), "opt_trades": 0, "opt_win_rate": 0.0, "skipped_expensive": 0}),
        ("$10K_100%_Stock_B2", b2_10k, {**_equity_stats(b2_10k / 10_000.0), "final_dollars": round(float(b2_10k.iloc[-1]), 2), "opt_trades": 0, "opt_win_rate": 0.0, "skipped_expensive": 0}),
    ]

    configs = [
        ("$10K_70%B2 + 30%Call(3slots,70Δ,60d)", dict(opt_slots=3, target_delta=0.70, dte_days=60, monthly_rebal=True)),
        ("$10K_70%B2 + 30%Call(3slots,55Δ,60d)", dict(opt_slots=3, target_delta=0.55, dte_days=60, monthly_rebal=True)),
        ("$10K_70%B2 + 30%Call(2slots,70Δ,60d)", dict(opt_slots=2, target_delta=0.70, dte_days=60, monthly_rebal=True)),
        ("$10K_70%B2 + 30%Call(2slots,55Δ,60d)", dict(opt_slots=2, target_delta=0.55, dte_days=60, monthly_rebal=True)),
        ("$50K_70%B2 + 30%Call(3slots,70Δ,60d)", dict(initial_capital=50_000.0, opt_slots=3, target_delta=0.70, dte_days=60, monthly_rebal=True)),
    ]

    for name, kw in configs:
        cap = kw.pop("initial_capital", 10_000.0)
        eq_d, st = run_integer_10k_core_satellite(test_dates, panel_dfs, iv_panel, spy_gates, eq_b2_7, cm_31, sm_31, initial_capital=cap, **kw)
        # Scale $50K curve to $10K base ONLY for plotting on the same axis while printing true dollars
        runs.append((name, eq_d if cap == 10_000.0 else eq_d / 5.0, st))

    rows = []
    res_json = {}
    for name, _, st in runs:
        res_json[name] = st
        rows.append({
            "Portfolio": name,
            "OptTrades": st["opt_trades"],
            "OptWin%": st["opt_win_rate"],
            "Skipped(>Slot$)": st["skipped_expensive"],
            "AnnRet%": st["ann_ret_pct"],
            "Sharpe": st["sharpe"],
            "MaxDD%": st["max_dd_pct"],
            "Calmar": st["calmar"],
            "Final$": f"${st['final_dollars']:,.0f}",
        })

    print("\n=== REALISTIC $10K INTEGER-CONTRACT SIMULATION (S&P 500 OOS 2024-2026) ===")
    print(pd.DataFrame(rows).to_string(index=False))

    fig, ax = plt.subplots(figsize=(12.5, 6.2))
    palette = ["#212121", "#757575", "#2e7d32", "#1e88e5", "#8e24aa", "#fb8c00", "#00897b"]
    lss = ["--", ":", "-", "-", "-", "-.", "--"]
    for (name, eq_d, st), col, ls in zip(runs, palette, lss):
        safe_name = name.replace("$", "USD ")
        end_str = f"USD {st['final_dollars']:,.0f}"
        lbl = f"{safe_name} | End {end_str} (Ann {st['ann_ret_pct']:+.1f}%, Shp {st['sharpe']:.2f}, DD {st['max_dd_pct']:.1f}%)"
        ax.plot(eq_d.index, eq_d, color=col, ls=ls, lw=2.2 if "70%B2" in name else 1.7, label=lbl)
    ax.set_title("Realistic $10,000 Account: Integer Call Contracts (100 sh/contract + $0.65 fee + 2% spread)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Account Value ($ USD, normalized to $10K start)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", fontsize=8.0, frameon=True)
    ax.tick_params(axis="x", rotation=20)
    plt.tight_layout()
    out_img = PLOTS_DIR / "realistic_10k_simulation.png"
    plt.savefig(out_img, dpi=160, bbox_inches="tight")
    plt.close(fig)
    (OUTPUTS_DIR / "realistic_10k_results.json").write_text(json.dumps(res_json, indent=2), encoding="utf-8")
    logger.info(f"Saved realistic $10K plot -> {out_img}")


if __name__ == "__main__":
    main()
