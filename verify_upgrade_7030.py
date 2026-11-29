"""Quick verification of Upgraded 70/30 Plan B+C:
DualML_ConfBoost Stock Core + Base A1 Option Satellite (with Golden/Trap filter test).
"""
from __future__ import annotations

import json
import logging
import warnings

import joblib
import numpy as np
import pandas as pd

from analyze_ma_alignment_combos import _score_ml_probs
from backtest_10slot_portfolio import build_spy_gates
from backtest_dual_track_exit import run_dual_track_portfolio
from config import CHART_PATTERNS, DATA_DIR, MODELS_DIR, OUTPUTS_DIR, RAW_DATA_DIR, SHORT_TERM_PATTERNS, VAL_END
from features import REGIME_FEATURE_COLS, add_base_features, compute_atr
from patterns_chart import scan_chart_patterns_for_df
from patterns_short import detect_short_term_patterns
from simulate_5k_account import run_5k_simulation
from validate_sp500_and_ew import _equity_stats

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

BULL_SHORT_PATS = [k for k, v in SHORT_TERM_PATTERNS.items() if v["bias"] == 1]

GOLDEN_CS_PAIRS = {
    ("cup_and_handle", "bullish_marubozu"),
    ("cup_and_handle", "hammer"),
    ("bull_flag", "bullish_marubozu"),
    ("bull_flag", "three_white_soldiers"),
    ("bull_flag", "piercing_line"),
    ("bull_flag", "hammer"),
    ("inverse_head_and_shoulders", "three_white_soldiers"),
    ("falling_wedge", "piercing_line"),
    ("falling_wedge", "bullish_engulfing"),
    ("ascending_triangle", "bullish_harami"),
}

TRAP_CS_PAIRS = {
    ("triple_bottom", "three_white_soldiers"),
    ("triple_bottom", "inverted_hammer"),
    ("rounding_bottom", "bullish_harami"),
    ("rounding_bottom", "tweezer_bottom"),
    ("cup_and_handle", "morning_star"),
}


def main() -> None:
    spy_gates = build_spy_gates()
    spy_raw = pd.read_csv(RAW_DATA_DIR / "SPY.csv", index_col=0, parse_dates=True)
    all_dates = spy_gates.index[200:]
    val_end_ts = pd.Timestamp(VAL_END)
    test_dates = all_dates[all_dates > val_end_ts]

    sp500_data = pd.read_pickle(DATA_DIR / "sp500_ohlcv_2022_2026.pkl")
    short_meta_31 = joblib.load(MODELS_DIR / "short_term_return_meta.joblib")
    chart_meta_31 = joblib.load(MODELS_DIR / "chart_pattern_return_meta.joblib")
    short_meta_500 = joblib.load(MODELS_DIR / "sp500_short_term_return_meta.joblib")
    chart_meta_500 = joblib.load(MODELS_DIR / "sp500_chart_pattern_return_meta.joblib")

    panels = {"open": {}, "high": {}, "low": {}, "close": {}, "atr": {}}
    iv_dict = {}
    c_rows, s_rows = [], []
    ticker_short_events = {}
    ticker_chart_events = {}

    logger.info("Scanning 499 S&P 500 stocks (stride=3, apples-to-apples with $5K benchmark)...")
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
        pat_cols = [f"pat_{p}" for p in BULL_SHORT_PATS]
        s_oos = s_df[s_df.index > val_end_ts].copy()
        if not s_oos.empty:
            bull_mat = s_oos[pat_cols].astype(int)
            s_oos["n_short_3d"] = (bull_mat.rolling(3, min_periods=1).max() > 0).sum(axis=1)
            s_oos["n_short_5d"] = (bull_mat.rolling(5, min_periods=1).max() > 0).sum(axis=1)
            s_oos["ma_regime"] = ma_reg.reindex(s_oos.index)
            ticker_short_events[t] = s_oos[["short_pattern", "short_bias", "n_short_3d", "n_short_5d"]]
            s_pos = s_oos[s_oos["short_bias"] == 1].copy()
            if not s_pos.empty:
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
                ticker_chart_events[t] = c_pos[["date", "chart_pattern"]].copy()

    panel_dfs = {k: pd.DataFrame(v).sort_index() for k, v in panels.items()}
    iv_panel = pd.DataFrame(iv_dict).sort_index()
    c_all = pd.concat(c_rows, ignore_index=True)
    s_all = pd.concat(s_rows, ignore_index=True)

    c_all["ml_b2"] = _score_ml_probs(c_all, chart_meta_500, "chart_pattern", "chart_bias")
    c_all["ml_a1"] = _score_ml_probs(c_all, chart_meta_31, "chart_pattern", "chart_bias")
    s_all["ml_b2"] = _score_ml_probs(s_all, short_meta_500, "short_pattern", "short_bias")
    s_all["ml_a1"] = _score_ml_probs(s_all, short_meta_31, "short_pattern", "short_bias")

    # Tag confluence
    chart_10d_cnt = {}
    for t, cdf in ticker_chart_events.items():
        if t not in ticker_short_events:
            continue
        t_idx = ticker_short_events[t].index
        pos_map = {d: i for i, d in enumerate(t_idx)}
        c_pos_list = [(pos_map[d], p) for d, p in zip(cdf["date"], cdf["chart_pattern"]) if d in pos_map]
        chart_10d_cnt[t] = {dt: len({p for ci, p in c_pos_list if 0 <= (d_i - ci) <= 9}) for d_i, dt in enumerate(t_idx)}

    c_cross5, c_mchart, c_golden, c_trap = [], [], [], []
    for row in c_all.itertuples(index=False):
        sdf = ticker_short_events.get(row.ticker)
        is_c5, is_g, is_tr = False, False, False
        if sdf is not None and row.date in sdf.index:
            is_c5 = int(sdf.loc[row.date, "n_short_5d"]) >= 1
            loc_i = sdf.index.get_loc(row.date)
            sub_b = sdf.iloc[max(0, loc_i - 4) : loc_i + 1]
            sub_b = sub_b[sub_b["short_bias"] == 1]
            if not sub_b.empty:
                sp = str(sub_b["short_pattern"].iloc[-1])
                pair = (row.chart_pattern, sp)
                if pair in GOLDEN_CS_PAIRS:
                    is_g = True
                if pair in TRAP_CS_PAIRS:
                    is_tr = True
        c_cross5.append(is_c5)
        c_mchart.append(chart_10d_cnt.get(row.ticker, {}).get(row.date, 1) >= 2)
        c_golden.append(is_g)
        c_trap.append(is_tr)

    c_all["is_cross_5d"] = c_cross5
    c_all["is_multi_chart"] = c_mchart
    c_all["is_golden"] = c_golden
    c_all["is_trap"] = c_trap
    c_all["dual_ml_agree"] = (c_all["ml_b2"] >= 0.52) & (c_all["ml_a1"] >= 0.52)
    s_all["is_multi_short_3d"] = s_all["n_short_3d"] >= 2
    s_all["dual_ml_agree"] = (s_all["ml_b2"] >= 0.52) & (s_all["ml_a1"] >= 0.52)

    def _to_maps(cp, sp):
        cm = {pd.Timestamp(dt): g.sort_values("rank_score", ascending=False)[["ticker", "chart_pattern", "ma_regime", "ml_prob", "rank_score"]].to_dict("records") for dt, g in cp.groupby("date")}
        sm = {pd.Timestamp(dt): g.sort_values("rank_score", ascending=False)[["ticker", "short_pattern", "ma_regime", "ml_prob", "rank_score"]].to_dict("records") for dt, g in sp.groupby("date")}
        return cm, sm

    # Core 1: Old B2 Base
    cp_b2 = c_all.copy()
    cp_b2["ml_prob"] = cp_b2["ml_b2"]
    cp_b2["rank_score"] = cp_b2["ml_b2"] + 0.15 * cp_b2["ma_regime"].isin(["neutral_ma", "bear_ma"]).astype(int)
    sp_b2 = s_all.copy()
    sp_b2["ml_prob"] = sp_b2["ml_b2"]
    sp_b2["rank_score"] = sp_b2["ml_b2"]
    cm_b2, sm_b2 = _to_maps(cp_b2, sp_b2)

    # Core 2: Upgraded DualML_ConfBoost Core
    cp_up = c_all.copy()
    cp_up["ml_prob"] = 0.5 * (cp_up["ml_b2"] + cp_up["ml_a1"])
    cp_up["rank_score"] = (
        cp_up["ml_prob"]
        + 0.15 * cp_up["ma_regime"].isin(["neutral_ma", "bear_ma"]).astype(int)
        + 0.10 * cp_up["is_cross_5d"].astype(float)
        + 0.06 * cp_up["is_multi_chart"].astype(float)
        + 0.08 * cp_up["dual_ml_agree"].astype(float)
    )
    sp_up = s_all.copy()
    sp_up["ml_prob"] = 0.5 * (sp_up["ml_b2"] + sp_up["ml_a1"])
    sp_up["rank_score"] = (
        sp_up["ml_prob"]
        + 0.08 * sp_up["is_multi_short_3d"].astype(float)
        + 0.08 * sp_up["dual_ml_agree"].astype(float)
    )
    cm_up, sm_up = _to_maps(cp_up, sp_up)

    # Option 1: Base A1
    cp_a1 = c_all.copy()
    cp_a1["ml_prob"] = cp_a1["ml_a1"]
    cp_a1["rank_score"] = cp_a1["ml_a1"] + 0.15 * cp_a1["ma_regime"].isin(["neutral_ma", "bear_ma"]).astype(int)
    sp_a1 = s_all.copy()
    sp_a1["ml_prob"] = sp_a1["ml_a1"]
    sp_a1["rank_score"] = sp_a1["ml_a1"]
    cm_a1, sm_a1 = _to_maps(cp_a1, sp_a1)

    # Option 2: Base A1 + Trap Filter (exclude TRAP_CS_PAIRS)
    cp_a1_notrap = cp_a1[~cp_a1["is_trap"]].copy()
    cm_a1_nt, _ = _to_maps(cp_a1_notrap, sp_a1)

    # Option 3: Base A1 + Golden Boost (+0.08) + Trap Filter
    cp_a1_gold = cp_a1[~cp_a1["is_trap"]].copy()
    cp_a1_gold["rank_score"] = cp_a1_gold["rank_score"] + 0.08 * cp_a1_gold["is_golden"].astype(float)
    cm_a1_gd, _ = _to_maps(cp_a1_gold, sp_a1)

    kw_stock = dict(close_only_sl=True, stagnation_days_chart=40, runner_r=1.5, tp_r=None, trail_atr=2.5)
    eq_core_old, _ = run_dual_track_portfolio(test_dates, panel_dfs, spy_gates, cm_b2, sm_b2, use_spy_gate=False, max_slots=5, **kw_stock)
    eq_core_up, _ = run_dual_track_portfolio(test_dates, panel_dfs, spy_gates, cm_up, sm_up, use_spy_gate=False, max_slots=5, **kw_stock)

    print("\n=== 100% STOCK CORE (5-SLOT, STRIDE=3) ===")
    for nm, eq in [("Old B2 Base Core", eq_core_old), ("Upgraded DualML+ConfBoost Core", eq_core_up)]:
        s = _equity_stats(eq)
        print(f"  {nm:32s} | Ann {s['ann_ret_pct']:+6.2f}% | Sharpe {s['sharpe']:.3f} | MaxDD {s['max_dd_pct']:6.2f}% | Calmar {s['calmar']:.3f} | End ${5000*eq.iloc[-1]:,.0f}")

    tests = [
        ("1. Old Champion (Base B2 + Base A1)", eq_core_old, cm_a1, sm_a1),
        ("2. Upgraded Core + Base A1 Opt", eq_core_up, cm_a1, sm_a1),
        ("3. Upgraded Core + A1 Opt (No Trap)", eq_core_up, cm_a1_nt, sm_a1),
        ("4. Upgraded Core + A1 Opt (Golden+NoTrap)", eq_core_up, cm_a1_gd, sm_a1),
    ]
    rows = []
    for label, eq_c, cm_o, sm_o in tests:
        _, st = run_5k_simulation(
            test_dates, panel_dfs, iv_panel, spy_gates, eq_c, cm_o, sm_o,
            option_mode="hybrid", opt_slots=2, long_delta=0.65, short_delta=0.25,
            dte_days=60, initial_capital=5_000.0, w_core=0.70, monthly_rebal=True,
        )
        rows.append({
            "Version": label,
            "OptTrd": st["opt_trades"],
            "OptWin%": st["opt_win_rate"],
            "AnnRet%": st["ann_ret_pct"],
            "Sharpe": st["sharpe"],
            "MaxDD%": st["max_dd_pct"],
            "Calmar": st["calmar"],
            "Final_USD": f"${st['final_dollars']:,.0f}",
        })

    print("\n=== $5,000 PLAN B+C SMART HYBRID UPGRADE VERIFICATION (2024-2026 OOS) ===")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
