"""Core-Satellite Backtest: 70% Stock Core (7 slots) + 30% SPY Green-Light Call Option Satellite (3 slots).

Tests on 499 S&P 500 stocks (2024-2026 Out-of-Sample) comparing:
- Pure Stock Baselines (SPY, 100% A1 Stock, 100% B2 Stock)
- 70/30 Core-Satellite (Monthly Rebalanced Profit-Sweep vs Unrebalanced) across (A1/B2 Core) x (0.55Δ/0.70Δ/0.80Δ Calls)
"""

from __future__ import annotations

import json
import logging
import warnings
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
from features import REGIME_FEATURE_COLS, add_base_features, compute_atr
from patterns_chart import scan_chart_patterns_for_df
from patterns_short import detect_short_term_patterns
from simulate_call_options import run_call_option_portfolio
from validate_sp500_and_ew import _equity_stats

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def combine_core_satellite(
    eq_core: pd.Series,
    eq_sat: pd.Series,
    w_core: float = 0.70,
    rebalance: str = "monthly",
) -> tuple[pd.Series, dict]:
    """Combine Core (70%) and Satellite (30%) equity curves with monthly or no rebalancing."""
    dates = eq_core.index
    r_c = eq_core.pct_change().fillna(0.0).to_numpy(dtype=float)
    r_s = eq_sat.pct_change().fillna(0.0).to_numpy(dtype=float)

    v_c = w_core
    v_s = 1.0 - w_core
    eq = np.ones(len(dates), dtype=float)

    for i in range(1, len(dates)):
        v_c *= (1.0 + r_c[i])
        v_s *= (1.0 + r_s[i])
        tot = v_c + v_s
        eq[i] = tot
        if rebalance == "monthly" and dates[i].month != dates[i - 1].month:
            v_c = tot * w_core
            v_s = tot * (1.0 - w_core)

    eq_s = pd.Series(eq, index=dates)
    return eq_s, _equity_stats(eq_s)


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
    tickers = sorted(sp500_data.keys())
    logger.info(f"Building OOS panels & setups for {len(tickers)} S&P 500 stocks...")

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

    # 1. Core Stock sleeves (7 slots for 70% core, plus 10-slot pure stock baselines)
    kw_stock = dict(close_only_sl=True, stagnation_days_chart=40, runner_r=1.5, tp_r=None, trail_atr=2.5)
    eq_stock_a1_10, st_a1_10 = run_dual_track_portfolio(test_dates, panel_dfs, spy_gates, cm_31, sm_31, use_spy_gate=True, max_slots=10, **kw_stock)
    eq_stock_b2_10, st_b2_10 = run_dual_track_portfolio(test_dates, panel_dfs, spy_gates, cm_500, sm_500, use_spy_gate=False, max_slots=10, **kw_stock)

    eq_core_a1_7, _ = run_dual_track_portfolio(test_dates, panel_dfs, spy_gates, cm_31, sm_31, use_spy_gate=True, max_slots=7, **kw_stock)
    eq_core_b2_7, _ = run_dual_track_portfolio(test_dates, panel_dfs, spy_gates, cm_500, sm_500, use_spy_gate=False, max_slots=7, **kw_stock)

    # 2. Satellite Green-Light Call Option sleeves (3 slots x 33.3% of satellite = 30% of total account)
    eq_opt_70_60, _ = run_call_option_portfolio(test_dates, panel_dfs, iv_panel, spy_gates, cm_31, sm_31, use_spy_gate=True, target_delta=0.70, dte_days=60, slot_premium_pct=1.0/3.0, max_slots=3)
    eq_opt_55_60, _ = run_call_option_portfolio(test_dates, panel_dfs, iv_panel, spy_gates, cm_31, sm_31, use_spy_gate=True, target_delta=0.55, dte_days=60, slot_premium_pct=1.0/3.0, max_slots=3)
    eq_opt_80_90, _ = run_call_option_portfolio(test_dates, panel_dfs, iv_panel, spy_gates, cm_31, sm_31, use_spy_gate=True, target_delta=0.80, dte_days=90, slot_premium_pct=1.0/3.0, max_slots=3)

    spy_eq = spy_gates.loc[test_dates, "spy_close"]
    spy_eq = spy_eq / spy_eq.iloc[0]

    portfolios = [
        ("SPY_BuyHold", spy_eq, _equity_stats(spy_eq)),
        ("100%_Stock_B2 (500ML NoGate)", eq_stock_b2_10, _equity_stats(eq_stock_b2_10)),
        ("100%_Stock_A1 (31ML SPYGate)", eq_stock_a1_10, _equity_stats(eq_stock_a1_10)),
    ]

    combos = [
        ("70%B2_Stock + 30%A1_Call(70Δ,60d) [MonthlyRebal]", eq_core_b2_7, eq_opt_70_60, "monthly"),
        ("70%A1_Stock + 30%A1_Call(70Δ,60d) [MonthlyRebal]", eq_core_a1_7, eq_opt_70_60, "monthly"),
        ("70%B2_Stock + 30%A1_Call(55Δ,60d) [MonthlyRebal]", eq_core_b2_7, eq_opt_55_60, "monthly"),
        ("70%A1_Stock + 30%A1_Call(80Δ,90d) [MonthlyRebal]", eq_core_a1_7, eq_opt_80_90, "monthly"),
        ("70%B2_Stock + 30%A1_Call(70Δ,60d) [NoRebal]", eq_core_b2_7, eq_opt_70_60, "none"),
        ("70%A1_Stock + 30%A1_Call(70Δ,60d) [NoRebal]", eq_core_a1_7, eq_opt_70_60, "none"),
    ]

    for name, ec, es, reb in combos:
        eq_p, st_p = combine_core_satellite(ec, es, w_core=0.70, rebalance=reb)
        portfolios.append((name, eq_p, st_p))

    rows = []
    res_json = {}
    for name, _, st in portfolios:
        res_json[name] = st
        rows.append({
            "Portfolio": name,
            "AnnRet%": st["ann_ret_pct"],
            "Sharpe": st["sharpe"],
            "MaxDD%": st["max_dd_pct"],
            "Calmar": st["calmar"],
            "Final$": st["final_equity"],
        })

    print("\n=== 70% Stock Core + 30% Green-Light Call Satellite (S&P 500 OOS 2024-2026) ===")
    print(pd.DataFrame(rows).to_string(index=False))

    # Plot 1x2: Left = Linear Equity Curve; Right = Log-Scale Equity Curve (easier to compare Stock vs Call-boosted)
    fig, axes = plt.subplots(1, 2, figsize=(17.5, 6.2))
    plot_keys = [
        ("SPY_BuyHold", "#212121", "--", 1.6),
        ("100%_Stock_B2 (500ML NoGate)", "#90a4ae", ":", 1.8),
        ("100%_Stock_A1 (31ML SPYGate)", "#1e88e5", "--", 2.0),
        ("70%B2_Stock + 30%A1_Call(70Δ,60d) [MonthlyRebal]", "#2e7d32", "-", 2.4),
        ("70%A1_Stock + 30%A1_Call(70Δ,60d) [MonthlyRebal]", "#8e24aa", "-", 2.4),
        ("70%B2_Stock + 30%A1_Call(55Δ,60d) [MonthlyRebal]", "#fb8c00", "-", 2.1),
        ("70%A1_Stock + 30%A1_Call(80Δ,90d) [MonthlyRebal]", "#00897b", "-.", 2.1),
    ]
    eq_lookup = {name: eq for name, eq, _ in portfolios}

    for ax, use_log, title in [
        (axes[0], False, "70% Stock Core + 30% Green-Light Call Options (Linear Scale, 2024–2026)"),
        (axes[1], True, "70% Stock Core + 30% Green-Light Call Options (Log Scale, 2024–2026)"),
    ]:
        for k, col, ls, lw in plot_keys:
            st = res_json[k]
            ax.plot(eq_lookup[k].index, eq_lookup[k], color=col, ls=ls, lw=lw,
                    label=f"{k.replace(' [MonthlyRebal]', '')} (Ann {st['ann_ret_pct']:+.1f}%, Shp {st['sharpe']:.2f}, DD {st['max_dd_pct']:.1f}%)")
        if use_log:
            ax.set_yscale("log")
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_ylabel("Growth of $1.00")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper left", fontsize=7.6, frameon=True)
        ax.tick_params(axis="x", rotation=20)

    plt.tight_layout()
    out_img = PLOTS_DIR / "core_satellite_70_30.png"
    plt.savefig(out_img, dpi=160, bbox_inches="tight")
    plt.close(fig)
    (OUTPUTS_DIR / "core_satellite_70_30.json").write_text(json.dumps(res_json, indent=2), encoding="utf-8")
    logger.info(f"Saved Core-Satellite plot -> {out_img}")


if __name__ == "__main__":
    main()
