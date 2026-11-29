"""Single-asset SPY-only timing backtest vs SPY Buy & Hold (2024-2026 OOS & 2016-2026 Full 10Y)."""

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
    CHART_WINDOW,
    MODELS_DIR,
    OUTPUTS_DIR,
    PLOTS_DIR,
    RAW_DATA_DIR,
    SHORT_HORIZON,
    TRAIN_END,
    VAL_END,
    TRANSACTION_COST,
)
from features import add_base_features, REGIME_FEATURE_COLS
from patterns_short import detect_short_term_patterns
from patterns_chart import scan_chart_patterns_for_df
from analyze_ma_alignment_combos import _score_ml_probs
from train_return_and_backtest import _trade_metrics


def _simulate_single_asset(
    dates: pd.DatetimeIndex,
    daily_rets: np.ndarray,
    signal_pos: np.ndarray,
) -> tuple[pd.Series, dict]:
    """Exact single-asset backtest with position in {-1, 0, +1} decided at close of day t, earning day t+1."""
    pos_shifted = np.zeros_like(signal_pos, dtype=float)
    pos_shifted[1:] = signal_pos[:-1]
    turnover = np.abs(np.diff(pos_shifted, prepend=0.0))
    # Half round-trip cost per unit position change
    strat_ret = pos_shifted * daily_rets - turnover * (0.5 * TRANSACTION_COST)
    eq = pd.Series((1.0 + strat_ret).cumprod(), index=dates)

    n_days = len(strat_ret)
    ann_ret = float(eq.iloc[-1] ** (252.0 / max(n_days, 1)) - 1.0)
    vol = float(np.std(strat_ret, ddof=1) * np.sqrt(252.0)) if n_days > 1 else 0.0
    sharpe = ann_ret / vol if vol > 1e-9 else 0.0
    max_dd = float((eq / eq.cummax() - 1.0).min())
    calmar = ann_ret / abs(max_dd) if abs(max_dd) > 1e-9 else 0.0
    exposure = float(np.mean(np.abs(pos_shifted) > 0)) * 100.0
    return eq, {
        "exposure_pct": round(exposure, 1),
        "ann_ret_pct": round(ann_ret * 100.0, 2),
        "sharpe": round(sharpe, 3),
        "max_dd_pct": round(max_dd * 100.0, 2),
        "calmar": round(calmar, 3),
        "final_equity": round(float(eq.iloc[-1]), 4),
    }


def _build_hold_positions(n: int, trigger_mask: np.ndarray, direction: int, horizon: int) -> np.ndarray:
    """When trigger fires at day t, hold `direction` for `horizon` trading days (refreshes on new trigger)."""
    pos = np.zeros(n, dtype=float)
    rem = 0
    for i in range(n):
        if trigger_mask[i]:
            rem = horizon
        if rem > 0:
            pos[i] = float(direction)
            rem -= 1
    return pos


def run_spy_only() -> None:
    raw = pd.read_csv(RAW_DATA_DIR / "SPY.csv", index_col=0, parse_dates=True)
    feat_df = add_base_features(raw, spy_df=raw)
    short_df = detect_short_term_patterns(feat_df)

    # MA20/60/120 regime on SPY
    c = raw["Close"]
    ma20 = c.rolling(20, min_periods=20).mean()
    ma60 = c.rolling(60, min_periods=60).mean()
    ma120 = c.rolling(120, min_periods=120).mean()
    short_df["ma_regime"] = np.where(
        (ma20 > ma60) & (ma60 > ma120),
        "bull_ma",
        np.where((ma120 > ma60) & (ma60 > ma20), "bear_ma", "neutral_ma"),
    )

    # Full daily (stride=1) chart pattern scan on SPY
    chart_spy = scan_chart_patterns_for_df(feat_df, ticker="SPY", stride=1, min_history=200)
    chart_spy["date"] = pd.to_datetime(chart_spy["date"])
    reg_sub = feat_df[REGIME_FEATURE_COLS].copy()
    reg_sub["date"] = reg_sub.index
    chart_spy = chart_spy.merge(reg_sub, on="date", how="left")
    chart_spy = chart_spy.set_index("date")

    # Align both on valid post-warmup dates (2015-10 onwards -> 2016+)
    base = short_df.iloc[200:].copy()
    base["chart_pattern"] = chart_spy["chart_pattern"].reindex(base.index).fillna("none")
    base["chart_bias"] = chart_spy["chart_bias"].reindex(base.index).fillna(0).astype(int)

    # Score ML probabilities on SPY
    short_meta = joblib.load(MODELS_DIR / "short_term_return_meta.joblib")
    chart_meta = joblib.load(MODELS_DIR / "chart_pattern_return_meta.joblib")

    base["short_ml_prob"] = 0.0
    s_mask = (base["short_pattern"] != "none") & (base["short_bias"] != 0)
    if s_mask.any():
        base.loc[s_mask, "short_ml_prob"] = _score_ml_probs(base.loc[s_mask], short_meta, "short_pattern", "short_bias")

    base["chart_ml_prob"] = 0.0
    c_mask = (base["chart_pattern"] != "none") & (base["chart_bias"] != 0)
    if c_mask.any():
        c_rows = chart_spy.reindex(base.index[c_mask])
        base.loc[c_mask, "chart_ml_prob"] = _score_ml_probs(c_rows, chart_meta, "chart_pattern", "chart_bias")

    # Split tag
    base["split"] = "test"
    base.loc[base.index <= pd.Timestamp(VAL_END), "split"] = "val"
    base.loc[base.index <= pd.Timestamp(TRAIN_END), "split"] = "train"

    c_thr = float(chart_meta["threshold"])
    s_thr = float(short_meta["threshold"])

    all_outputs = {}
    eq_panels = {}

    for period_label, splits in [
        ("Out-of-Sample Test (2024-2026)", ["test"]),
        ("Full 10-Year History (2016-2026)", ["train", "val", "test"]),
    ]:
        sub = base[base["split"].isin(splits)].copy()
        dates = sub.index
        drets = sub["Close"].pct_change().fillna(0.0).to_numpy(dtype=float)
        n = len(sub)

        # Signal masks
        m_leg_a = (sub["chart_bias"] == 1) & (sub["ma_regime"].isin(["neutral_ma", "bear_ma"]))
        m_leg_a_ml = m_leg_a & (sub["chart_ml_prob"] >= c_thr)
        m_chart_long_any = sub["chart_bias"] == 1
        m_chart_long_any_ml = m_chart_long_any & (sub["chart_ml_prob"] >= c_thr)
        m_leg_b = (sub["short_bias"] == -1) & (sub["ma_regime"] == "bull_ma")
        m_leg_b_ml = m_leg_b & (sub["short_ml_prob"] >= s_thr)

        pos_bh = np.ones(n, dtype=float)
        pos_a = _build_hold_positions(n, m_leg_a.to_numpy(), +1, CHART_HORIZON)
        pos_a_ml = _build_hold_positions(n, m_leg_a_ml.to_numpy(), +1, CHART_HORIZON)
        pos_any = _build_hold_positions(n, m_chart_long_any.to_numpy(), +1, CHART_HORIZON)
        pos_any_ml = _build_hold_positions(n, m_chart_long_any_ml.to_numpy(), +1, CHART_HORIZON)
        pos_b = _build_hold_positions(n, m_leg_b.to_numpy(), -1, SHORT_HORIZON)

        # Hybrid: Long on Leg A, Short on Leg B (Leg A takes priority if both active)
        pos_hybrid = np.where(pos_a != 0, pos_a, pos_b)
        # Buy & Hold + Tactical Cash Avoidance (stay long SPY unless Bear Chart Pattern fires -> step to cash 10d)
        m_chart_bear = sub["chart_bias"] == -1
        pos_bear_avoid = _build_hold_positions(n, m_chart_bear.to_numpy(), 1, 10)
        pos_bh_avoid = np.where(pos_bear_avoid > 0, 0.0, 1.0)

        strategies = [
            ("SPY_Buy_And_Hold", pos_bh, None, None),
            ("SPY_LegA_ChartLong_NeutralOrBear", pos_a, m_leg_a, ("fwd_ret_20d", 1)),
            ("SPY_LegA_NeutralOrBear+ML", pos_a_ml, m_leg_a_ml, ("fwd_ret_20d", 1)),
            ("SPY_ChartLong_AnyMA", pos_any, m_chart_long_any, ("fwd_ret_20d", 1)),
            ("SPY_ChartLong_AnyMA+ML", pos_any_ml, m_chart_long_any_ml, ("fwd_ret_20d", 1)),
            ("SPY_LegB_ShortTermShort_BullMA", pos_b, m_leg_b, ("fwd_ret_5d", -1)),
            ("SPY_Hybrid_LegA_and_LegB", pos_hybrid, None, None),
            ("SPY_BH_CashOnBearChart(10d)", pos_bh_avoid, None, None),
        ]

        res_dict = {}
        eq_dict = {}
        rows = []
        for sname, pos_arr, trig_mask, ret_spec in strategies:
            eq, pm = _simulate_single_asset(dates, drets, pos_arr)
            if trig_mask is not None and ret_spec is not None:
                rcol, bdir = ret_spec
                ev = sub.loc[trig_mask, rcol].dropna().to_numpy(dtype=float) * bdir - TRANSACTION_COST
                tm = _trade_metrics(ev)
            else:
                tm = {"n_trades": 0, "win_rate": 0.0, "mean_ret_pct": 0.0, "profit_factor": 0.0}
            res_dict[sname] = {**tm, **pm}
            eq_dict[sname] = eq
            rows.append({
                "Strategy": sname,
                "Sig_N": tm["n_trades"] if trig_mask is not None else "-",
                "Win%": tm["win_rate"] if trig_mask is not None else "-",
                "Exp%": pm["exposure_pct"],
                "AnnRet%": pm["ann_ret_pct"],
                "Sharpe": pm["sharpe"],
                "MaxDD%": pm["max_dd_pct"],
                "Calmar": pm["calmar"],
                "Final$": pm["final_equity"],
            })

        print(f"\n=== SPY-Only Backtest: {period_label} ===")
        print(pd.DataFrame(rows).to_string(index=False))
        all_outputs[period_label] = res_dict
        eq_panels[period_label] = pd.DataFrame(eq_dict)

    # Plot SPY-only comparison
    fig, axes = plt.subplots(1, 2, figsize=(16.5, 5.8))
    for ax, period_label in zip(axes, ["Out-of-Sample Test (2024-2026)", "Full 10-Year History (2016-2026)"]):
        eq_df = eq_panels[period_label]
        res = all_outputs[period_label]
        specs = [
            ("SPY_Buy_And_Hold", "#212121", "--", 2.0),
            ("SPY_LegA_ChartLong_NeutralOrBear", "#2e7d32", "-", 2.2),
            ("SPY_LegA_NeutralOrBear+ML", "#00897b", "-.", 2.0),
            ("SPY_ChartLong_AnyMA", "#1e88e5", "-", 1.9),
            ("SPY_LegB_ShortTermShort_BullMA", "#e53935", ":", 1.7),
            ("SPY_Hybrid_LegA_and_LegB", "#8e24aa", "-", 1.8),
            ("SPY_BH_CashOnBearChart(10d)", "#fb8c00", "-", 1.9),
        ]
        for k, col, ls, lw in specs:
            st = res[k]
            ax.plot(
                eq_df.index,
                eq_df[k],
                color=col,
                ls=ls,
                lw=lw,
                label=f"{k} (Exp {st['exposure_pct']:.0f}%, Shp {st['sharpe']:.2f}, DD {st['max_dd_pct']:.1f}%)",
            )
        ax.set_title(f"SPY-Only Timing vs Buy & Hold — {period_label}", fontsize=11, fontweight="bold")
        ax.set_ylabel("Growth of $1.00")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper left", fontsize=7.6, frameon=True)
        ax.tick_params(axis="x", rotation=20)

    plt.tight_layout()
    out_img = PLOTS_DIR / "spy_only_backtest.png"
    plt.savefig(out_img, dpi=160, bbox_inches="tight")
    plt.close(fig)
    (OUTPUTS_DIR / "spy_only_results.json").write_text(json.dumps(all_outputs, indent=2), encoding="utf-8")
    print(f"\nSaved SPY-only plot -> {out_img}")


if __name__ == "__main__":
    run_spy_only()
