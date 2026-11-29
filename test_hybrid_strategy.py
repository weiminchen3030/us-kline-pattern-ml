"""Test user's hybrid cross-horizon strategy:
Leg A: Medium/Long-Term Chart Long on (Neutral or Bear MA) [20-day hold]
Leg B: Short-Term Candlestick Short on (Bull MA) [5-day hold] — raw, ML-filtered, and RSI>70 overbought-filtered
Plus combined portfolio vs SPY Buy & Hold on both Out-of-Sample (2024-2026) and Full 10-Year (2016-2026).
"""

from __future__ import annotations

import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import (
    CHART_HORIZON,
    MODELS_DIR,
    OUTPUTS_DIR,
    PLOTS_DIR,
    PROCESSED_DIR,
    SHORT_HORIZON,
    TRANSACTION_COST,
)
from analyze_ma_alignment_combos import build_ma_regime_table, _score_ml_probs
from train_return_and_backtest import _simulate_daily_equity, _trade_metrics


def _combine_daily_returns(eq_a: pd.Series, eq_b: pd.Series, w_a: float = 0.7, w_b: float = 0.3) -> tuple[pd.Series, dict]:
    ra = eq_a.pct_change().fillna(0.0)
    rb = eq_b.pct_change().fillna(0.0)
    rc = w_a * ra + w_b * rb
    eq = (1.0 + rc).cumprod()
    n_days = len(rc)
    ann_ret = float(eq.iloc[-1] ** (252.0 / max(n_days, 1)) - 1.0)
    vol = float(rc.std() * np.sqrt(252.0))
    sharpe = ann_ret / vol if vol > 1e-9 else 0.0
    max_dd = float((eq / eq.cummax() - 1.0).min())
    return eq, {
        "ann_ret_pct": round(ann_ret * 100.0, 2),
        "sharpe": round(sharpe, 3),
        "max_dd_pct": round(max_dd * 100.0, 2),
        "final_equity": round(float(eq.iloc[-1]), 4),
    }


def run_hybrid_study(period_name: str, split_filter: list[str]) -> tuple[dict, pd.DataFrame]:
    ma_df, daily_ret_mat = build_ma_regime_table()
    short_df = pd.read_pickle(PROCESSED_DIR / "short_dataset.pkl")
    chart_df = pd.read_pickle(PROCESSED_DIR / "chart_dataset.pkl")

    short_meta = joblib.load(MODELS_DIR / "short_term_return_meta.joblib")
    chart_meta = joblib.load(MODELS_DIR / "chart_pattern_return_meta.joblib")

    # Prepare Chart Longs (Neutral or Bear MA)
    c_sub = chart_df[(chart_df["chart_pattern"] != "none") & (chart_df["chart_bias"] == 1) & chart_df["fwd_ret_20d"].notna()].copy()
    c_sub["date"] = pd.to_datetime(c_sub["date"])
    c_sub = c_sub.merge(ma_df, on=["ticker", "date"], how="left")
    c_sub["dir_net_ret"] = c_sub["fwd_ret_20d"] - TRANSACTION_COST
    c_sub["ml_prob"] = _score_ml_probs(c_sub, chart_meta, "chart_pattern", "chart_bias")
    c_sub = c_sub[c_sub["split"].isin(split_filter)]

    # Prepare Short-Term Shorts (Bull MA)
    s_sub = short_df[(short_df["short_pattern"] != "none") & (short_df["short_bias"] == -1) & short_df["fwd_ret_5d"].notna()].copy()
    s_sub["date"] = pd.to_datetime(s_sub["date"])
    s_sub = s_sub.merge(ma_df, on=["ticker", "date"], how="left")
    s_sub["dir_net_ret"] = -s_sub["fwd_ret_5d"] - TRANSACTION_COST
    s_sub["ml_prob"] = _score_ml_probs(s_sub, short_meta, "short_pattern", "short_bias")
    s_sub = s_sub[s_sub["split"].isin(split_filter)]

    spy_sub = short_df[(short_df["ticker"] == "SPY") & (short_df["split"].isin(split_filter))].sort_values("date")
    spy_series = pd.Series(spy_sub["Close"].to_numpy(dtype=float), index=pd.to_datetime(spy_sub["date"]))
    spy_dates = spy_series.index
    spy_eq = spy_series / spy_series.iloc[0]
    spy_ret = spy_eq.pct_change().fillna(0.0)
    spy_ann = float(spy_eq.iloc[-1] ** (252.0 / max(len(spy_eq), 1)) - 1.0)
    spy_stats = {
        "n_trades": 0, "win_rate": 0.0, "mean_ret_pct": 0.0, "profit_factor": 0.0,
        "ann_ret_pct": round(spy_ann * 100.0, 2),
        "sharpe": round(spy_ann / (float(spy_ret.std() * np.sqrt(252.0)) + 1e-9), 3),
        "max_dd_pct": round(float((spy_eq / spy_eq.cummax() - 1.0).min()) * 100.0, 2),
        "final_equity": round(float(spy_eq.iloc[-1]), 4),
    }

    # Define legs
    leg_a_raw = c_sub[c_sub["ma_regime"].isin(["neutral_ma", "bear_ma"])]
    leg_a_ml = leg_a_raw[leg_a_raw["ml_prob"] >= float(chart_meta["threshold"])]

    leg_b_raw = s_sub[s_sub["ma_regime"] == "bull_ma"]
    leg_b_rsi70 = leg_b_raw[leg_b_raw["rsi_14"] >= 70.0]
    leg_b_ml = leg_b_raw[leg_b_raw["ml_prob"] >= float(short_meta["threshold"])]

    results = {"SPY_BuyHold": spy_stats}
    eq_map = {"SPY_BuyHold": spy_eq}

    for name, grp, bcol, hor in [
        ("LegA_ChartLong_NeutralOrBear", leg_a_raw, "chart_bias", CHART_HORIZON),
        ("LegA_ChartLong_NeutralOrBear+ML", leg_a_ml, "chart_bias", CHART_HORIZON),
        ("LegB_ShortTermShort_BullMA_Raw", leg_b_raw, "short_bias", SHORT_HORIZON),
        ("LegB_ShortTermShort_BullMA_RSI70", leg_b_rsi70, "short_bias", SHORT_HORIZON),
        ("LegB_ShortTermShort_BullMA+ML", leg_b_ml, "short_bias", SHORT_HORIZON),
    ]:
        tm = _trade_metrics(grp["dir_net_ret"].to_numpy(dtype=float))
        eq, pm = _simulate_daily_equity(grp, bcol, hor, spy_dates, daily_ret_mat)
        results[name] = {**tm, **pm}
        eq_map[name] = eq

    # Combined Portfolios (70% Leg A + 30% Leg B)
    for cname, ka, kb, ga, gb in [
        ("Hybrid_70A_30B_Raw", "LegA_ChartLong_NeutralOrBear", "LegB_ShortTermShort_BullMA_Raw", leg_a_raw, leg_b_raw),
        ("Hybrid_70A_30B_RSI70", "LegA_ChartLong_NeutralOrBear", "LegB_ShortTermShort_BullMA_RSI70", leg_a_raw, leg_b_rsi70),
        ("Hybrid_70AML_30BRSI70", "LegA_ChartLong_NeutralOrBear+ML", "LegB_ShortTermShort_BullMA_RSI70", leg_a_ml, leg_b_rsi70),
    ]:
        eq_c, pm_c = _combine_daily_returns(eq_map[ka], eq_map[kb], w_a=0.7, w_b=0.3)
        all_rets = np.concatenate([ga["dir_net_ret"].to_numpy(dtype=float), gb["dir_net_ret"].to_numpy(dtype=float)])
        tm_c = _trade_metrics(all_rets)
        results[cname] = {**tm_c, **pm_c}
        eq_map[cname] = eq_c

    print(f"\n=== Hybrid Strategy Study: {period_name} ===")
    rows = []
    for k, v in results.items():
        rows.append({
            "Strategy": k,
            "N": v["n_trades"],
            "Win%": v["win_rate"],
            "MeanRet%": v["mean_ret_pct"],
            "PF": v["profit_factor"],
            "AnnRet%": v["ann_ret_pct"],
            "Sharpe": v["sharpe"],
            "MaxDD%": v["max_dd_pct"],
        })
    print(pd.DataFrame(rows).to_string(index=False))
    return results, pd.DataFrame(eq_map)


if __name__ == "__main__":
    res_test, eq_test = run_hybrid_study("Out-of-Sample Test (2024-2026)", ["test"])
    res_full, eq_full = run_hybrid_study("Full 10-Year History (2016-2026)", ["train", "val", "test"])

    fig, axes = plt.subplots(1, 2, figsize=(16.5, 5.8))
    for ax, eq_df, res, title in [
        (axes[0], eq_test, res_test, "Out-of-Sample Test (2024–2026)"),
        (axes[1], eq_full, res_full, "Full 10-Year History (2016–2026, incl. 2022 Bear)"),
    ]:
        specs = [
            ("LegA_ChartLong_NeutralOrBear", "#2e7d32", "-", 2.3),
            ("LegA_ChartLong_NeutralOrBear+ML", "#00897b", "--", 2.1),
            ("LegB_ShortTermShort_BullMA_Raw", "#e53935", ":", 1.6),
            ("LegB_ShortTermShort_BullMA_RSI70", "#fb8c00", "-.", 1.6),
            ("Hybrid_70A_30B_Raw", "#1e88e5", "-", 1.9),
            ("Hybrid_70A_30B_RSI70", "#6a1b9a", "-", 2.0),
            ("SPY_BuyHold", "#424242", "--", 1.5),
        ]
        for k, col, ls, lw in specs:
            st = res[k]
            ax.plot(eq_df.index, eq_df[k], color=col, ls=ls, lw=lw, label=f"{k} (Sharpe {st['sharpe']:.2f}, DD {st['max_dd_pct']:.1f}%)")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_ylabel("Growth of $1.00")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper left", fontsize=7.6, frameon=True)
        ax.tick_params(axis="x", rotation=20)

    plt.tight_layout()
    out = PLOTS_DIR / "hybrid_strategy_backtest.png"
    plt.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    (OUTPUTS_DIR / "hybrid_strategy_results.json").write_text(
        json.dumps({"test_2024_2026": res_test, "full_2016_2026": res_full}, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved plot -> {out}")
