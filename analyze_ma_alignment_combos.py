"""Combinatorial backtest of Pattern Setups x MA20/MA60/MA120 Alignment (Bull/Neutral/Bear) + ML Filter."""

from __future__ import annotations

import json
import logging
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from config import (
    CHART_HORIZON,
    MODELS_DIR,
    OUTPUTS_DIR,
    PLOTS_DIR,
    PROCESSED_DIR,
    RAW_DATA_DIR,
    SHORT_HORIZON,
    TRANSACTION_COST,
)
from train_return_and_backtest import _simulate_daily_equity, _trade_metrics

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def build_ma_regime_table() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (ma_regime_long_df, daily_ret_matrix) across all cached tickers."""
    rows = []
    close_dict = {}
    for p in sorted(RAW_DATA_DIR.glob("*.csv")):
        ticker = p.stem
        raw = pd.read_csv(p, index_col=0, parse_dates=True)
        c = raw["Close"]
        close_dict[ticker] = c
        ma20 = c.rolling(20, min_periods=20).mean()
        ma60 = c.rolling(60, min_periods=60).mean()
        ma120 = c.rolling(120, min_periods=120).mean()

        regime = np.where(
            (ma20 > ma60) & (ma60 > ma120),
            "bull_ma",
            np.where((ma120 > ma60) & (ma60 > ma20), "bear_ma", "neutral_ma"),
        )
        sub = pd.DataFrame({"ticker": ticker, "date": raw.index, "ma_regime": regime})
        rows.append(sub)

    ma_df = pd.concat(rows, ignore_index=True)
    price_mat = pd.DataFrame(close_dict).sort_index()
    daily_ret_mat = price_mat.pct_change().fillna(0.0)
    return ma_df, daily_ret_mat


def _score_ml_probs(events: pd.DataFrame, meta_bundle: dict, pattern_col: str, bias_col: str) -> np.ndarray:
    feat_cols = meta_bundle["feature_cols"]
    pat_dummies = pd.get_dummies(events[pattern_col], prefix="pat", dtype=float)
    X_mat = np.zeros((len(events), len(feat_cols)), dtype=float)
    for j, c in enumerate(feat_cols):
        if c in pat_dummies.columns:
            X_mat[:, j] = pat_dummies[c].to_numpy(dtype=float)
        elif c == bias_col:
            X_mat[:, j] = events[bias_col].to_numpy(dtype=float)
        elif c in events.columns:
            vals = events[c].to_numpy(dtype=float)
            X_mat[:, j] = np.where(np.isfinite(vals), vals, 0.0)
    return meta_bundle["model"].predict_proba(X_mat)[:, 1]


def evaluate_task(
    df: pd.DataFrame,
    ma_df: pd.DataFrame,
    daily_ret_mat: pd.DataFrame,
    spy_test_series: pd.Series,
    pattern_col: str,
    bias_col: str,
    fwd_ret_col: str,
    horizon: int,
    task_name: str,
) -> tuple[dict, pd.DataFrame]:
    meta_bundle = joblib.load(MODELS_DIR / f"{task_name}_return_meta.joblib")
    thr = float(meta_bundle["threshold"])

    sub = df[(df[pattern_col] != "none") & (df[bias_col] != 0) & df[fwd_ret_col].notna()].copy()
    sub["date"] = pd.to_datetime(sub["date"])
    sub = sub.merge(ma_df, on=["ticker", "date"], how="left")
    sub["ma_regime"] = sub["ma_regime"].fillna("neutral_ma")
    sub["dir_net_ret"] = sub[bias_col] * sub[fwd_ret_col] - TRANSACTION_COST
    sub["ml_prob"] = _score_ml_probs(sub, meta_bundle, pattern_col, bias_col)
    sub["ml_pass"] = sub["ml_prob"] >= thr

    test = sub[sub["split"] == "test"].copy()
    spy_dates = spy_test_series.index

    # 1. Complete 2x3 Matrix (Test 2024-2026 & Full 2016-2026)
    matrix_test = {}
    matrix_full = {}
    for side_name, bias_val in [("Long", 1), ("Short", -1)]:
        for reg in ["bull_ma", "neutral_ma", "bear_ma"]:
            key = f"{side_name}_x_{reg}"
            g_t = test[(test[bias_col] == bias_val) & (test["ma_regime"] == reg)]
            g_f = sub[(sub[bias_col] == bias_val) & (sub["ma_regime"] == reg)]
            _, p_t = _simulate_daily_equity(g_t, bias_col, horizon, spy_dates, daily_ret_mat)
            matrix_test[key] = {**_trade_metrics(g_t["dir_net_ret"].to_numpy(dtype=float)), **p_t}
            matrix_full[key] = _trade_metrics(g_f["dir_net_ret"].to_numpy(dtype=float))

    # 2. Named Strategy Combinations (Out-of-Sample Test 2024-2026)
    combos_def = {
        "All_Raw": test,
        "Trend_Aligned (L+Bull & S+Bear)": test[
            ((test[bias_col] == 1) & (test["ma_regime"] == "bull_ma"))
            | ((test[bias_col] == -1) & (test["ma_regime"] == "bear_ma"))
        ],
        "Counter_Trend (L+Bear & S+Bull)": test[
            ((test[bias_col] == 1) & (test["ma_regime"] == "bear_ma"))
            | ((test[bias_col] == -1) & (test["ma_regime"] == "bull_ma"))
        ],
        "Long_Bull_Only": test[(test[bias_col] == 1) & (test["ma_regime"] == "bull_ma")],
        "Short_Bear_Only": test[(test[bias_col] == -1) & (test["ma_regime"] == "bear_ma")],
        "ML_Only": test[test["ml_pass"]],
        "Trend_Aligned + ML": test[
            (
                ((test[bias_col] == 1) & (test["ma_regime"] == "bull_ma"))
                | ((test[bias_col] == -1) & (test["ma_regime"] == "bear_ma"))
            )
            & test["ml_pass"]
        ],
        "Long_Bull + ML": test[
            (test[bias_col] == 1) & (test["ma_regime"] == "bull_ma") & test["ml_pass"]
        ],
    }

    combo_stats = {}
    eq_curves = {"SPY_BuyHold": spy_test_series / spy_test_series.iloc[0]}
    for name, grp in combos_def.items():
        tm = _trade_metrics(grp["dir_net_ret"].to_numpy(dtype=float))
        eq, pm = _simulate_daily_equity(grp, bias_col, horizon, spy_dates, daily_ret_mat)
        combo_stats[name] = {**tm, **pm}
        eq_curves[name] = eq

    eq_df = pd.DataFrame(eq_curves)
    return {
        "task": task_name,
        "horizon_days": horizon,
        "ml_threshold": thr,
        "matrix_test_2024_2026": matrix_test,
        "matrix_full_2016_2026": matrix_full,
        "combos_test_2024_2026": combo_stats,
    }, eq_df


def plot_summary(res_short: dict, eq_short: pd.DataFrame, res_chart: dict, eq_chart: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(17, 10.5))

    for row_i, (res, eq_df, label) in enumerate([
        (res_short, eq_short, "Short-Term 18 Patterns (5-Day Hold)"),
        (res_chart, eq_chart, "Chart 18 Patterns (20-Day Hold)"),
    ]):
        # Left: 2x3 Win Rate + Mean Return Heatmap (Test 2024-2026)
        ax_hm = axes[row_i, 0]
        regs = ["bull_ma", "neutral_ma", "bear_ma"]
        reg_labels = ["Bull MA\n(20>60>120)", "Neutral MA\n(Tangled)", "Bear MA\n(120>60>20)"]
        sides = ["Long", "Short"]

        wr_mat = np.zeros((2, 3))
        annot_mat = np.empty((2, 3), dtype=object)
        m = res["matrix_test_2024_2026"]
        for i, s in enumerate(sides):
            for j, r in enumerate(regs):
                d = m[f"{s}_x_{r}"]
                wr_mat[i, j] = d["win_rate"]
                annot_mat[i, j] = (
                    f"Win: {d['win_rate']:.1f}%\n"
                    f"Ret: {d['mean_ret_pct']:+.2f}%\n"
                    f"PF: {d['profit_factor']:.2f} | N={d['n_trades']}\n"
                    f"Sharpe: {d['sharpe']:.2f}"
                )

        sns.heatmap(
            wr_mat,
            annot=annot_mat,
            fmt="",
            cmap="RdYlGn",
            center=50.0,
            vmin=35.0,
            vmax=70.0,
            xticklabels=reg_labels,
            yticklabels=["Long Setup", "Short Setup"],
            ax=ax_hm,
            cbar=False,
            annot_kws={"size": 8.5, "fontweight": "bold"},
            linewidths=1.0,
        )
        ax_hm.set_title(f"{label} — 2x3 Setup × MA Alignment Matrix (Test 2024–2026)", fontsize=11, fontweight="bold")

        # Right: Equity Curve Comparison
        ax_eq = axes[row_i, 1]
        c = res["combos_test_2024_2026"]
        curves = [
            ("All_Raw", "#9e9e9e", "--", 1.5),
            ("Counter_Trend (L+Bear & S+Bull)", "#e53935", ":", 1.6),
            ("Trend_Aligned (L+Bull & S+Bear)", "#1e88e5", "-", 2.1),
            ("Trend_Aligned + ML", "#2e7d32", "-", 2.3),
            ("Long_Bull + ML", "#6a1b9a", "-", 2.1),
        ]
        for cname, col, ls, lw in curves:
            st = c[cname]
            ax_eq.plot(
                eq_df.index,
                eq_df[cname],
                color=col,
                ls=ls,
                lw=lw,
                label=f"{cname} (Win {st['win_rate']:.1f}%, Sharpe {st['sharpe']:.2f})",
            )
        ax_eq.plot(eq_df.index, eq_df["SPY_BuyHold"], color="#424242", ls="-.", lw=1.4, alpha=0.8, label="SPY Buy & Hold (Sharpe 1.04)")
        ax_eq.set_title(f"{label} — Out-of-Sample Equity Curves (2024–2026)", fontsize=11, fontweight="bold")
        ax_eq.set_ylabel("Growth of $1.00")
        ax_eq.grid(True, alpha=0.3)
        ax_eq.legend(loc="upper left", fontsize=8.0, frameon=True)
        ax_eq.tick_params(axis="x", rotation=20)

    plt.tight_layout()
    out = PLOTS_DIR / "ma_alignment_combos.png"
    plt.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved {out}")


def _print_table(title: str, stats_dict: dict) -> None:
    print(f"\n=== {title} ===")
    rows = []
    for k, v in stats_dict.items():
        rows.append({
            "Combo": k,
            "N": v["n_trades"],
            "Win%": v["win_rate"],
            "MeanRet%": v["mean_ret_pct"],
            "PF": v["profit_factor"],
            "AnnRet%": v.get("ann_ret_pct", "-"),
            "Sharpe": v.get("sharpe", "-"),
            "MaxDD%": v.get("max_dd_pct", "-"),
        })
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    ma_df, daily_ret_mat = build_ma_regime_table()
    short_df = pd.read_pickle(PROCESSED_DIR / "short_dataset.pkl")
    chart_df = pd.read_pickle(PROCESSED_DIR / "chart_dataset.pkl")

    spy_sub = short_df[(short_df["ticker"] == "SPY") & (short_df["split"] == "test")].sort_values("date")
    spy_test_series = pd.Series(spy_sub["Close"].to_numpy(dtype=float), index=pd.to_datetime(spy_sub["date"]))

    res_short, eq_short = evaluate_task(
        short_df, ma_df, daily_ret_mat, spy_test_series,
        "short_pattern", "short_bias", "fwd_ret_5d", SHORT_HORIZON, "short_term",
    )
    res_chart, eq_chart = evaluate_task(
        chart_df, ma_df, daily_ret_mat, spy_test_series,
        "chart_pattern", "chart_bias", "fwd_ret_20d", CHART_HORIZON, "chart_pattern",
    )

    _print_table("Short-Term 18 Patterns: 2x3 Matrix (Test 2024-2026)", res_short["matrix_test_2024_2026"])
    _print_table("Short-Term 18 Patterns: Strategy Combos (Test 2024-2026)", res_short["combos_test_2024_2026"])
    _print_table("Chart 18 Patterns: 2x3 Matrix (Test 2024-2026)", res_chart["matrix_test_2024_2026"])
    _print_table("Chart 18 Patterns: Strategy Combos (Test 2024-2026)", res_chart["combos_test_2024_2026"])

    _print_table("Short-Term 18 Patterns: 2x3 Matrix (Full 2016-2026)", res_short["matrix_full_2016_2026"])
    _print_table("Chart 18 Patterns: 2x3 Matrix (Full 2016-2026)", res_chart["matrix_full_2016_2026"])

    out_json = OUTPUTS_DIR / "ma_alignment_combos.json"
    out_json.write_text(json.dumps({"short_term": res_short, "chart_pattern": res_chart}, indent=2), encoding="utf-8")
    plot_summary(res_short, eq_short, res_chart, eq_chart)
