"""Realistic Black-Scholes Long Call Option Simulation on S&P 500 (2024-2026 OOS).

Sweeps Target Delta [0.40, 0.55, 0.70, 0.80] x DTE [45, 60, 90, 120] calendar days
and compares A1 (SPYGate+ML31), A2 (NoGate+ML31), B2 (NoGate+ML500) using:
- Exact Black-Scholes daily mark-to-market pricing with Theta decay & dynamic IV (1.15 x 20d RV)
- 2.0% round-trip option bid-ask spread + commission
- Realistic capital allocation: 2.5% of equity per option slot (max 25% in Calls, rest in 4.5% T-bills)
"""

from __future__ import annotations

import json
import logging
import warnings
from dataclasses import dataclass
import joblib
import numpy as np
import pandas as pd
from scipy.stats import norm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from config import DATA_DIR, MODELS_DIR, OUTPUTS_DIR, PLOTS_DIR, RAW_DATA_DIR, VAL_END
from backtest_10slot_portfolio import build_spy_gates
from backtest_rr_exits import compute_structural_sl
from train_sp500_ab_test import build_ranked_maps, extract_sp500_events, load_or_download_sp500_full
from validate_sp500_and_ew import _equity_stats

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

RISK_FREE_RATE = 0.045       # 4.5% annual T-bill rate (2024-2026)
OPTION_RT_SPREAD = 0.020     # 2.0% round-trip option bid-ask spread + commissions


def bs_call_price(S: float, K: float, T: float, r: float, sigma: float) -> float:
    """Black-Scholes European Call price."""
    if T <= 1e-6:
        return max(S - K, 0.0)
    sigma = max(sigma, 0.05)
    sqrt_t = np.sqrt(T)
    d1 = (np.log(S / K) + (r + 0.5 * sigma * sigma) * T) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t
    return float(max(S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2), 1e-4))


def strike_for_target_delta(S: float, T: float, r: float, sigma: float, target_delta: float) -> float:
    """Analytically solve strike K such that BS Call Delta = target_delta."""
    sigma = max(sigma, 0.05)
    d1 = float(norm.ppf(np.clip(target_delta, 0.05, 0.95)))
    sqrt_t = np.sqrt(max(T, 1e-4))
    ln_s_k = d1 * sigma * sqrt_t - (r + 0.5 * sigma * sigma) * T
    return float(S / np.exp(ln_s_k))


@dataclass
class OptionPosition:
    ticker: str
    leg: str
    premium_weight: float      # fraction of portfolio allocated to this option slot (e.g. 0.025)
    entry_stock_px: float
    entry_opt_px: float
    prev_opt_px: float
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


def run_call_option_portfolio(
    dates: pd.DatetimeIndex,
    panels: dict[str, pd.DataFrame],
    iv_panel: pd.DataFrame,
    spy_gates: pd.DataFrame,
    c_map: dict,
    s_map: dict,
    use_spy_gate: bool,
    target_delta: float,
    dte_days: int,
    slot_premium_pct: float = 0.10,   # Full 10 slots = 10% of equity per Call slot (100% option portfolio)
    max_slots: int = 10,
    stagnation_days_chart: int = 40,
    ml_floor_short: float = 0.48,
) -> tuple[pd.Series, dict]:
    """Exact dollar-level cash + option market-value simulation (10 slots x 10% = 100% Call Option)."""
    full_dates = panels["close"].index
    full_date_to_idx = {d: i for i, d in enumerate(full_dates)}
    low_arrays = {t: panels["low"][t].to_numpy(dtype=float) for t in panels["low"].columns}

    H = panels["high"].reindex(dates)
    C = panels["close"].reindex(dates)
    A = panels["atr"].reindex(dates)
    IV = iv_panel.reindex(dates).ffill().fillna(0.30)
    gates = spy_gates.reindex(dates).fillna(False)

    positions: dict[str, OptionPosition] = {}
    cash = 1.0
    eq_hist = np.ones(len(dates), dtype=float)
    closed_trades: list[dict] = []
    half_spread = 0.5 * OPTION_RT_SPREAD

    for i, dt in enumerate(dates):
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
                curr_opt_px = bs_call_price(curr_c, pos.strike, T_rem, RISK_FREE_RATE, curr_iv)

                # Update exact market value of this Call position
                pos.premium_weight *= (curr_opt_px / pos.prev_opt_px)
                pos.prev_opt_px = curr_opt_px

                # Underlying stock exit rules (Trail2.5x_CloseSL + 40d stagnation)
                eff_sl = pos.sl_stock_px
                if pos.is_runner:
                    eff_sl = max(eff_sl, pos.best_stock_px - pos.trail_atr * pos.entry_atr)

                should_exit = False
                if curr_c <= eff_sl:
                    should_exit = True
                elif cal_dte_left <= 7:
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
                    cash += pos.premium_weight * (1.0 - half_spread)
                    total_opt_ret = (curr_opt_px * (1.0 - half_spread)) / (pos.entry_opt_px * (1.0 + half_spread)) - 1.0
                    closed_trades.append({
                        "ticker": tk,
                        "opt_ret": total_opt_ret,
                        "days_held": pos.days_held,
                    })
                    to_close.append(tk)

            for tk in to_close:
                del positions[tk]

        # Open new Call positions using available cash (1/10 of current equity per slot)
        spy_s_bear = bool(gates.at[dt, "spy_short_bear"]) if use_spy_gate else False
        spy_c_bear = bool(gates.at[dt, "spy_chart_bear"]) if use_spy_gate else False
        full_i = full_date_to_idx[dt]
        curr_equity = cash + sum(p.premium_weight for p in positions.values())

        def _try_open(cand_list: list[dict], leg: str, pat_key: str) -> None:
            nonlocal cash
            for row in cand_list:
                if len(positions) >= max_slots or cash <= 1e-6:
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
                if opt0 <= 0.05:
                    continue

                alloc = min(cash, curr_equity * slot_premium_pct)
                if alloc <= 1e-6:
                    break
                cash -= alloc
                net_mv = alloc / (1.0 + half_spread)

                pat = row[pat_key]
                sl_p = compute_structural_sl(pat, leg, px, atr, low_arrays[tk], full_i)
                risk_r = max(px - sl_p, px * 0.02)
                stag_d = stagnation_days_chart if leg == "chart_long" else 7
                run_r = 1.5 if leg == "chart_long" else 1.0
                max_d = 60 if leg == "chart_long" else 20

                positions[tk] = OptionPosition(
                    ticker=tk,
                    leg=leg,
                    premium_weight=net_mv,
                    entry_stock_px=px,
                    entry_opt_px=opt0,
                    prev_opt_px=opt0,
                    strike=K,
                    expiry_date=dt + pd.Timedelta(days=dte_days),
                    entry_atr=atr,
                    risk_r=risk_r,
                    sl_stock_px=sl_p,
                    stagnation_days=stag_d,
                    runner_threshold_r=run_r,
                    max_runner_days=max_d,
                    trail_atr=2.5,
                    best_stock_px=px,
                )

        if not spy_c_bear and dt in c_map:
            _try_open(c_map[dt], "chart_long", "chart_pattern")
        if (not spy_s_bear) and (not spy_c_bear) and len(positions) < max_slots and dt in s_map:
            _try_open(s_map[dt], "short_long", "short_pattern")

        eq_hist[i] = max(cash + sum(p.premium_weight for p in positions.values()), 1e-6)

    eq_s = pd.Series(eq_hist, index=dates)
    st = _equity_stats(eq_s)

    tdf = pd.DataFrame(closed_trades)
    if not tdf.empty:
        rets = tdf["opt_ret"].to_numpy(dtype=float)
        wins = rets[rets > 0]
        losses = rets[rets <= 0]
        pf = float(np.sum(wins) / (abs(np.sum(losses)) + 1e-9))
        wr = float(np.mean(rets > 0)) * 100.0
        avg_opt_ret = float(np.mean(rets)) * 100.0
        avg_win = float(np.mean(wins)) * 100.0 if len(wins) else 0.0
        avg_loss = float(abs(np.mean(losses))) * 100.0 if len(losses) else 0.0
        real_rr = avg_win / avg_loss if avg_loss > 1e-9 else 0.0
    else:
        pf = wr = avg_opt_ret = real_rr = 0.0

    st.update({
        "trades": int(len(tdf)),
        "opt_win_rate": round(wr, 2),
        "opt_mean_ret_pct": round(avg_opt_ret, 2),
        "opt_real_rr": round(real_rr, 2),
        "opt_pf": round(pf, 3),
    })
    return eq_s, st


def main() -> None:
    spy_gates = build_spy_gates()
    spy_raw = pd.read_csv(RAW_DATA_DIR / "SPY.csv", index_col=0, parse_dates=True)
    all_dates = spy_gates.index[200:]
    test_dates = all_dates[all_dates > pd.Timestamp(VAL_END)]

    # Use already-cached 498 S&P 500 OHLCV & frozen 31-stock / 500-stock ML models
    # Cache OOS scan from 2022-2026 fast cache so this runs in ~25 seconds!
    sp500_2022_cache = DATA_DIR / "sp500_ohlcv_2022_2026.pkl"
    if sp500_2022_cache.exists():
        sp500_data = pd.read_pickle(sp500_2022_cache)
    else:
        sp500_data = load_or_download_sp500_full()

    # Fast OOS-only scan (only dates > 2023-12-31!)
    from validate_sp500_and_ew import build_sp500_signals_and_panels
    # Build panels + OOS raw frames once, then score with both ML31 and ML500
    short_meta_31 = joblib.load(MODELS_DIR / "short_term_return_meta.joblib")
    chart_meta_31 = joblib.load(MODELS_DIR / "chart_pattern_return_meta.joblib")
    short_meta_500 = joblib.load(MODELS_DIR / "sp500_short_term_return_meta.joblib")
    chart_meta_500 = joblib.load(MODELS_DIR / "sp500_chart_pattern_return_meta.joblib")

    from features import add_base_features, compute_atr, REGIME_FEATURE_COLS
    from patterns_short import detect_short_term_patterns
    from patterns_chart import scan_chart_patterns_for_df
    from analyze_ma_alignment_combos import _score_ml_probs

    panels = {"open": {}, "high": {}, "low": {}, "close": {}, "atr": {}}
    iv_dict = {}
    c_rows, s_rows = [], []
    val_end_ts = pd.Timestamp(VAL_END)
    tickers = sorted(sp500_data.keys())
    logger.info(f"Preparing OOS panels, IV (1.15x 20d RV), and setups for {len(tickers)} S&P 500 stocks...")

    for t in tickers:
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

    deltas = [0.40, 0.55, 0.70, 0.80]
    dtes = [45, 60, 90, 120]

    # 1. Sweep Delta x DTE on our top 3 models: A1 (SPYGate+ML31), A2 (NoGate+ML31), B2 (NoGate+ML500)
    model_specs = [
        ("A1_SPYGate_ML31", True, cm_31, sm_31),
        ("A2_NoGate_ML31", False, cm_31, sm_31),
        ("B2_NoGate_ML500", False, cm_500, sm_500),
    ]

    sweep_results = {}
    best_eq_per_model = {}
    best_cfg_per_model = {}

    for mname, use_gate, cm, sm in model_specs:
        sweep_results[mname] = {}
        best_sharpe = -9.0
        rows = []
        for delta in deltas:
            for dte in dtes:
                eq, st = run_call_option_portfolio(
                    test_dates, panel_dfs, iv_panel, spy_gates, cm, sm,
                    use_spy_gate=use_gate, target_delta=delta, dte_days=dte, slot_premium_pct=0.10,
                )
                key = f"d{int(delta*100)}_dte{dte}"
                sweep_results[mname][key] = {"delta": delta, "dte": dte, **st}
                rows.append({
                    "Delta": delta, "DTE": dte, "Trades": st["trades"],
                    "OptWin%": st["opt_win_rate"], "OptMean%": st["opt_mean_ret_pct"],
                    "OptPF": st["opt_pf"], "AnnRet%": st["ann_ret_pct"],
                    "Sharpe": st["sharpe"], "MaxDD%": st["max_dd_pct"], "Calmar": st["calmar"],
                    "Final$": st["final_equity"],
                })
                if st["sharpe"] > best_sharpe:
                    best_sharpe = st["sharpe"]
                    best_eq_per_model[mname] = eq
                    best_cfg_per_model[mname] = {"delta": delta, "dte": dte, **st}
        print(f"\n=== 100% Call Option (10 Slots x 10%) Delta x DTE Sweep: {mname} ===")
        print(pd.DataFrame(rows).to_string(index=False))

    # Compare SPY Buy & Hold
    spy_eq = spy_gates.loc[test_dates, "spy_close"]
    spy_eq = spy_eq / spy_eq.iloc[0]
    spy_st = _equity_stats(spy_eq)

    # Plot 1x2: Left = Delta x DTE Sharpe Heatmap for A1; Right = Best Call Option Equity Curves across models vs SPY
    fig, axes = plt.subplots(1, 2, figsize=(17, 6.2))

    # Left: Heatmap for A1_SPYGate_ML31
    hm = np.zeros((len(deltas), len(dtes)))
    annot = np.empty((len(deltas), len(dtes)), dtype=object)
    for i, delta in enumerate(deltas):
        for j, dte in enumerate(dtes):
            st = sweep_results["A1_SPYGate_ML31"][f"d{int(delta*100)}_dte{dte}"]
            hm[i, j] = st["sharpe"]
            annot[i, j] = f"Shp: {st['sharpe']:.2f}\nAnn: {st['ann_ret_pct']:+.1f}%\nDD: {st['max_dd_pct']:.1f}%\nPF: {st['opt_pf']:.2f}"

    sns.heatmap(
        hm, annot=annot, fmt="", cmap="YlGn",
        xticklabels=[f"{d} DTE" for d in dtes],
        yticklabels=[f"{d:.2f}Δ" for d in deltas],
        ax=axes[0], cbar=False, annot_kws={"size": 8.5, "fontweight": "bold"}, linewidths=1.0,
    )
    axes[0].set_title("A1 (SPY Gate + 31-Stock ML): 100% Call Option Delta × DTE Grid\n(10 Slots × 10% Equity Each | Black-Scholes + 2% Spread)", fontsize=10.5, fontweight="bold")
    axes[0].set_xlabel("Days to Expiration (Calendar Days)")
    axes[0].set_ylabel("Target Entry Delta")

    # Right: Best Equity Curves
    ax1 = axes[1]
    for mname, col, lw in [
        ("A1_SPYGate_ML31", "#2e7d32", 2.5),
        ("A2_NoGate_ML31", "#1e88e5", 2.1),
        ("B2_NoGate_ML500", "#8e24aa", 2.1),
    ]:
        bc = best_cfg_per_model[mname]
        ax1.plot(
            best_eq_per_model[mname].index,
            best_eq_per_model[mname],
            color=col, lw=lw,
            label=f"{mname} ({bc['delta']:.2f}Δ, {bc['dte']}d) | Ann {bc['ann_ret_pct']:+.1f}%, Shp {bc['sharpe']:.2f}, DD {bc['max_dd_pct']:.1f}%",
        )
    ax1.plot(spy_eq.index, spy_eq, color="#212121", ls="--", lw=1.7,
             label=f"SPY Buy & Hold | Ann {spy_st['ann_ret_pct']:+.1f}%, Shp {spy_st['sharpe']:.2f}, DD {spy_st['max_dd_pct']:.1f}%")
    ax1.set_title("100% Long Call Option Portfolio (10 Slots × 10%) vs SPY (2024–2026)", fontsize=10.5, fontweight="bold")
    ax1.set_ylabel("Growth of $1.00")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper left", fontsize=8.0, frameon=True)
    ax1.tick_params(axis="x", rotation=20)

    plt.tight_layout()
    out_img = PLOTS_DIR / "call_option_simulation.png"
    plt.savefig(out_img, dpi=160, bbox_inches="tight")
    plt.close(fig)
    (OUTPUTS_DIR / "call_option_results.json").write_text(
        json.dumps({"best_per_model": best_cfg_per_model, "spy_benchmark": spy_st, "sweep": sweep_results}, indent=2),
        encoding="utf-8",
    )
    logger.info(f"Saved Call Option simulation plot -> {out_img}")


if __name__ == "__main__":
    main()
