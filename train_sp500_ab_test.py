"""A/B Test: 31-Stock-Trained ML vs Full S&P 500 (~500 Stocks) Trained ML on 2024-2026 OOS Backtest.

Strict zero-leakage protocol:
- Downloads 2015-01-01 -> 2026-11-26 daily OHLCV for all S&P 500 tickers
- Trains 500-stock LightGBM return meta-models strictly on 2015-2022 (Train) + 2023 (Val)
- Compares 31-Stock ML vs 500-Stock ML on the EXACT SAME 2024-2026 S&P 500 OOS setups (Trail2.5x_CloseSL + 40d)
"""

from __future__ import annotations

import json
import logging
import warnings
import joblib
import numpy as np
import pandas as pd
import yfinance as yf
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import (
    DATA_DIR,
    END_DATE,
    MODELS_DIR,
    OUTPUTS_DIR,
    PLOTS_DIR,
    RANDOM_STATE,
    RAW_DATA_DIR,
    START_DATE,
    TRAIN_END,
    TRANSACTION_COST,
    VAL_END,
)
from analyze_ma_alignment_combos import _score_ml_probs
from backtest_10slot_portfolio import build_spy_gates
from backtest_dual_track_exit import run_dual_track_portfolio
from features import REGIME_FEATURE_COLS, SHORT_PATTERN_FEATURE_COLS, add_base_features, compute_atr
from patterns_chart import scan_chart_patterns_for_df
from patterns_short import detect_short_term_patterns
from train_pattern_classifiers import get_chart_feature_cols
from validate_sp500_and_ew import compute_equal_weight_bh, fetch_sp500_tickers, _equity_stats

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

SP500_FULL_CACHE = DATA_DIR / "sp500_ohlcv_2015_2026.pkl"


def load_or_download_sp500_full() -> dict[str, pd.DataFrame]:
    if SP500_FULL_CACHE.exists():
        data = pd.read_pickle(SP500_FULL_CACHE)
        logger.info(f"Loaded cached 2015-2026 S&P 500 OHLCV: {len(data)} tickers")
        return data

    tickers = fetch_sp500_tickers()
    logger.info(f"Batch downloading {len(tickers)} S&P 500 tickers ({START_DATE} to {END_DATE})...")
    data: dict[str, pd.DataFrame] = {}
    chunk_size = 100
    for i in range(0, len(tickers), chunk_size):
        chunk = tickers[i : i + chunk_size]
        logger.info(f"  Chunk {i // chunk_size + 1}/{(len(tickers) - 1) // chunk_size + 1} ({len(chunk)} tickers)...")
        batch = yf.download(
            chunk,
            start=START_DATE,
            end=END_DATE,
            interval="1d",
            auto_adjust=True,
            group_by="ticker",
            progress=False,
            threads=True,
        )
        if batch is None or batch.empty:
            continue
        lvl0 = set(batch.columns.get_level_values(0)) if isinstance(batch.columns, pd.MultiIndex) else set()
        for t in chunk:
            try:
                sub = batch[t] if t in lvl0 else None
                if sub is None or sub.empty:
                    continue
                sub = sub.rename(columns={c: str(c).strip().title() for c in sub.columns})
                if not all(c in sub.columns for c in ["Open", "High", "Low", "Close"]):
                    continue
                cols = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in sub.columns]
                df = sub[cols].copy()
                df.index = pd.to_datetime(df.index).tz_localize(None)
                df = df.sort_index()
                df = df[~df.index.duplicated(keep="last")].dropna(subset=["Open", "High", "Low", "Close"])
                df = df[(df["High"] >= df["Low"]) & (df["Close"] > 0) & (df["Open"] > 0)]
                if "Volume" not in df.columns:
                    df["Volume"] = 0.0
                df["Volume"] = df["Volume"].fillna(0.0).astype(float)
                if len(df) >= 500:
                    data[t] = df
            except Exception:
                continue

    pd.to_pickle(data, SP500_FULL_CACHE)
    logger.info(f"Cached {len(data)} valid 2015-2026 S&P 500 tickers -> {SP500_FULL_CACHE}")
    return data


def extract_sp500_events(
    sp500_data: dict[str, pd.DataFrame],
    spy_raw: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, pd.DataFrame]]:
    """Extract all directional short-term & chart setups (2015-2026) and OOS market panels."""
    panels = {"open": {}, "high": {}, "low": {}, "close": {}, "atr": {}}
    short_frames = []
    chart_frames = []

    val_end_ts = pd.Timestamp(VAL_END)
    tickers = sorted(sp500_data.keys())
    logger.info(f"Scanning {len(tickers)} S&P 500 tickers across 2015-2026...")

    short_keep_cols = sorted(list(set(SHORT_PATTERN_FEATURE_COLS + REGIME_FEATURE_COLS))) + [
        "ticker", "date", "short_pattern", "short_bias", "ma_regime", "fwd_ret_5d",
    ]

    for idx_t, t in enumerate(tickers, 1):
        raw = sp500_data[t]
        panels["open"][t] = raw["Open"]
        panels["high"][t] = raw["High"]
        panels["low"][t] = raw["Low"]
        panels["close"][t] = raw["Close"]
        panels["atr"][t] = compute_atr(raw, 14)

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

        # Short-term directional setups (post-200d warmup)
        s_df = detect_short_term_patterns(feat_df).iloc[200:]
        s_dir = s_df[s_df["short_bias"] != 0].copy()
        if not s_dir.empty:
            s_dir["ma_regime"] = ma_reg.reindex(s_dir.index)
            s_dir["ticker"] = t
            s_dir["date"] = s_dir.index
            short_frames.append(s_dir[[col for col in short_keep_cols if col in s_dir.columns]].reset_index(drop=True))

        # Chart directional setups: stride=5 for 2015-2023 (dev), stride=3 for 2024-2026 (exact OOS match)
        oos_pos = np.where(feat_df.index > val_end_ts)[0]
        dev_end_pos = int(oos_pos[0]) if len(oos_pos) > 0 else len(feat_df)

        c_parts = []
        if dev_end_pos > 205:
            c_dev = scan_chart_patterns_for_df(feat_df.iloc[:dev_end_pos], ticker=t, stride=5, min_history=200)
            c_dev = c_dev[c_dev["chart_bias"] != 0]
            if not c_dev.empty:
                c_parts.append(c_dev)
        if len(oos_pos) > 0:
            min_oos = max(200, int(oos_pos[0]))
            c_oos = scan_chart_patterns_for_df(feat_df, ticker=t, stride=3, min_history=min_oos)
            c_oos = c_oos[c_oos["chart_bias"] != 0]
            if not c_oos.empty:
                c_parts.append(c_oos)

        if c_parts:
            c_sub = pd.concat(c_parts, ignore_index=True)
            c_sub["date"] = pd.to_datetime(c_sub["date"])
            reg_sub = feat_df[REGIME_FEATURE_COLS].copy()
            reg_sub["ma_regime"] = ma_reg
            reg_sub["date"] = reg_sub.index
            c_sub = c_sub.merge(reg_sub, on="date", how="left")
            chart_frames.append(c_sub)

        if idx_t % 100 == 0 or idx_t == len(tickers):
            logger.info(f"  Processed {idx_t}/{len(tickers)} tickers...")

    short_all = pd.concat(short_frames, ignore_index=True)
    chart_all = pd.concat(chart_frames, ignore_index=True)

    for df in (short_all, chart_all):
        dt = pd.to_datetime(df["date"])
        df["split"] = "test"
        df.loc[dt <= pd.Timestamp(VAL_END), "split"] = "val"
        df.loc[dt <= pd.Timestamp(TRAIN_END), "split"] = "train"

    panel_dfs = {k: pd.DataFrame(v).sort_index() for k, v in panels.items()}
    logger.info(f"Extracted S&P 500 directional setups -> Short: {len(short_all):,}, Chart: {len(chart_all):,}")
    return short_all, chart_all, panel_dfs


def train_500_meta_model(
    df: pd.DataFrame,
    pattern_col: str,
    bias_col: str,
    fwd_ret_col: str,
    base_feature_cols: list[str],
    task_name: str,
) -> tuple[dict, dict]:
    """Train 500-stock LightGBM meta-model strictly on 2015-2022 (train) + 2023 (val)."""
    sub = df[df[fwd_ret_col].notna()].reset_index(drop=True).copy()
    sub["dir_net_ret"] = sub[bias_col] * sub[fwd_ret_col] - TRANSACTION_COST
    sub["y_win"] = (sub["dir_net_ret"] > 0.0).astype(int)

    pat_dummies = pd.get_dummies(sub[pattern_col], prefix="pat", dtype=float)
    meta_feats = sorted(list(set(base_feature_cols + REGIME_FEATURE_COLS)))
    meta_feats = [c for c in meta_feats if c in sub.columns]

    X_df = pd.concat(
        [sub[meta_feats].reset_index(drop=True), sub[[bias_col]].reset_index(drop=True), pat_dummies.reset_index(drop=True)],
        axis=1,
    ).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    feat_names = list(X_df.columns)

    tr_m = sub["split"] == "train"
    va_m = sub["split"] == "val"
    te_m = sub["split"] == "test"

    X_tr, y_tr = X_df[tr_m].to_numpy(dtype=float), sub.loc[tr_m, "y_win"].to_numpy(dtype=int)
    X_va, y_va = X_df[va_m].to_numpy(dtype=float), sub.loc[va_m, "y_win"].to_numpy(dtype=int)
    X_te, y_te = X_df[te_m].to_numpy(dtype=float), sub.loc[te_m, "y_win"].to_numpy(dtype=int)

    # Slightly richer capacity since N_train is ~10x larger, still well-regularized
    model = LGBMClassifier(
        n_estimators=300,
        learning_rate=0.03,
        num_leaves=31,
        max_depth=5,
        min_child_samples=120,
        subsample=0.8,
        colsample_bytree=0.75,
        reg_alpha=2.0,
        reg_lambda=10.0,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=-1,
    )
    model.fit(X_tr, y_tr)

    va_prob = model.predict_proba(X_va)[:, 1]
    te_prob = model.predict_proba(X_te)[:, 1]
    va_auc = float(roc_auc_score(y_va, va_prob))
    te_auc = float(roc_auc_score(y_te, te_prob))

    bundle = {
        "model": model,
        "feature_cols": feat_names,
        "base_feature_cols": meta_feats,
        "bias_col": bias_col,
        "pattern_col": pattern_col,
    }
    joblib.dump(bundle, MODELS_DIR / f"sp500_{task_name}_return_meta.joblib")
    metrics = {
        "n_train": int(tr_m.sum()),
        "n_val": int(va_m.sum()),
        "n_test": int(te_m.sum()),
        "val_auc": round(va_auc, 4),
        "test_auc": round(te_auc, 4),
    }
    logger.info(f"[500-Stock {task_name}] N_train={metrics['n_train']:,} | Val AUC={va_auc:.4f} | Test AUC={te_auc:.4f}")
    return bundle, metrics


def build_ranked_maps(
    chart_test: pd.DataFrame,
    short_test: pd.DataFrame,
    chart_meta: dict,
    short_meta: dict,
) -> tuple[dict, dict, float, float]:
    c_pos = chart_test[chart_test["chart_bias"] == 1].copy()
    s_pos = short_test[short_test["short_bias"] == 1].copy()

    c_pos["ml_prob"] = _score_ml_probs(c_pos, chart_meta, "chart_pattern", "chart_bias")
    c_pos["is_rev_ma"] = c_pos["ma_regime"].isin(["neutral_ma", "bear_ma"]).astype(int)
    c_pos["rank_score"] = c_pos["ml_prob"] + 0.15 * c_pos["is_rev_ma"]

    s_pos["ml_prob"] = _score_ml_probs(s_pos, short_meta, "short_pattern", "short_bias")

    # Compute OOS AUC on all test directional setups for fair AUC comparison
    c_ev = chart_test[chart_test["fwd_ret_20d"].notna()].copy()
    c_p = _score_ml_probs(c_ev, chart_meta, "chart_pattern", "chart_bias")
    c_y = ((c_ev["chart_bias"] * c_ev["fwd_ret_20d"] - TRANSACTION_COST) > 0).astype(int).to_numpy()
    c_auc = float(roc_auc_score(c_y, c_p))

    s_ev = short_test[short_test["fwd_ret_5d"].notna()].copy()
    s_p = _score_ml_probs(s_ev, short_meta, "short_pattern", "short_bias")
    s_y = ((s_ev["short_bias"] * s_ev["fwd_ret_5d"] - TRANSACTION_COST) > 0).astype(int).to_numpy()
    s_auc = float(roc_auc_score(s_y, s_p))

    c_map = {
        pd.Timestamp(dt): grp.sort_values("rank_score", ascending=False)[
            ["ticker", "chart_pattern", "ma_regime", "ml_prob", "rank_score"]
        ].to_dict("records")
        for dt, grp in c_pos.groupby("date")
    }
    s_map = {
        pd.Timestamp(dt): grp.sort_values("ml_prob", ascending=False)[
            ["ticker", "short_pattern", "ma_regime", "ml_prob"]
        ].to_dict("records")
        for dt, grp in s_pos.groupby("date")
    }
    return c_map, s_map, round(c_auc, 4), round(s_auc, 4)


def main() -> None:
    spy_gates = build_spy_gates()
    spy_raw = pd.read_csv(RAW_DATA_DIR / "SPY.csv", index_col=0, parse_dates=True)
    all_dates = spy_gates.index[200:]
    test_dates = all_dates[all_dates > pd.Timestamp(VAL_END)]

    sp500_data = load_or_download_sp500_full()
    short_all, chart_all, panels_sp = extract_sp500_events(sp500_data, spy_raw)

    # Train 500-stock ML meta-models strictly on 2015-2023
    chart_feat_cols = get_chart_feature_cols(chart_all)
    meta500_chart, m500_c_info = train_500_meta_model(
        chart_all, "chart_pattern", "chart_bias", "fwd_ret_20d", chart_feat_cols, "chart_pattern"
    )
    meta500_short, m500_s_info = train_500_meta_model(
        short_all, "short_pattern", "short_bias", "fwd_ret_5d", SHORT_PATTERN_FEATURE_COLS, "short_term"
    )

    # Load frozen 31-stock ML meta-models
    meta31_chart = joblib.load(MODELS_DIR / "chart_pattern_return_meta.joblib")
    meta31_short = joblib.load(MODELS_DIR / "short_term_return_meta.joblib")

    chart_test = chart_all[chart_all["split"] == "test"].copy()
    short_test = short_all[short_all["split"] == "test"].copy()

    c_map_31, s_map_31, auc31_c, auc31_s = build_ranked_maps(chart_test, short_test, meta31_chart, meta31_short)
    c_map_500, s_map_500, auc500_c, auc500_s = build_ranked_maps(chart_test, short_test, meta500_chart, meta500_short)

    logger.info(f"OOS AUC Comparison on 499 S&P 500 stocks (2024-2026):")
    logger.info(f"  Chart 20d AUC -> 31-Stock ML: {auc31_c:.4f} vs 500-Stock ML: {auc500_c:.4f}")
    logger.info(f"  Short  5d AUC -> 31-Stock ML: {auc31_s:.4f} vs 500-Stock ML: {auc500_s:.4f}")

    # Benchmarks
    spy_eq = spy_gates.loc[test_dates, "spy_close"]
    spy_eq = spy_eq / spy_eq.iloc[0]
    spy_st = _equity_stats(spy_eq)
    ew500_eq, ew500_st = compute_equal_weight_bh(panels_sp["close"], test_dates)

    # Run exact A/B portfolios (Trail2.5x_CloseSL + 40d stagnation)
    kw = dict(close_only_sl=True, stagnation_days_chart=40, runner_r=1.5, tp_r=None, trail_atr=2.5)
    eq_31_g1, st_31_g1 = run_dual_track_portfolio(test_dates, panels_sp, spy_gates, c_map_31, s_map_31, use_spy_gate=True, **kw)
    eq_500_g1, st_500_g1 = run_dual_track_portfolio(test_dates, panels_sp, spy_gates, c_map_500, s_map_500, use_spy_gate=True, **kw)
    eq_31_g2, st_31_g2 = run_dual_track_portfolio(test_dates, panels_sp, spy_gates, c_map_31, s_map_31, use_spy_gate=False, **kw)
    eq_500_g2, st_500_g2 = run_dual_track_portfolio(test_dates, panels_sp, spy_gates, c_map_500, s_map_500, use_spy_gate=False, **kw)

    res_map = {
        "SPY_BuyHold": spy_st,
        "SP500_EqualWeight_BH": ew500_st,
        "A1_Grp1_SPYGate_ML31": st_31_g1,
        "B1_Grp1_SPYGate_ML500": st_500_g1,
        "A2_Grp2_NoGate_ML31": st_31_g2,
        "B2_Grp2_NoGate_ML500": st_500_g2,
    }

    rows = []
    for k, v in res_map.items():
        rows.append({
            "Strategy": k,
            "Trades": v.get("trades", "-"),
            "Win%": v.get("win_rate", "-"),
            "Real_RR": v.get("realized_rr", "-"),
            "PF": v.get("pf", "-"),
            "AnnRet%": v["ann_ret_pct"],
            "Sharpe": v["sharpe"],
            "MaxDD%": v["max_dd_pct"],
            "Calmar": v["calmar"],
            "Final$": v["final_equity"],
        })
    print("\n=== A/B TEST on Full S&P 500 (2024-2026 OOS | Trail2.5x_CloseSL 40d) ===")
    print(pd.DataFrame(rows).to_string(index=False))

    # Plot 1x2: Left = Group 1 (SPY Gate) ML31 vs ML500; Right = Group 2 (No Gate) ML31 vs ML500
    fig, axes = plt.subplots(1, 2, figsize=(17, 6.0))
    for ax, title, k_a, eq_a, k_b, eq_b in [
        (axes[0], "Group 1 (SPY Gate) — 31-Stock ML vs 500-Stock ML (S&P 500 OOS 2024–2026)",
         "A1_Grp1_SPYGate_ML31", eq_31_g1, "B1_Grp1_SPYGate_ML500", eq_500_g1),
        (axes[1], "Group 2 (No Gate) — 31-Stock ML vs 500-Stock ML (S&P 500 OOS 2024–2026)",
         "A2_Grp2_NoGate_ML31", eq_31_g2, "B2_Grp2_NoGate_ML500", eq_500_g2),
    ]:
        sta, stb = res_map[k_a], res_map[k_b]
        ax.plot(eq_a.index, eq_a, color="#1e88e5", ls="--", lw=2.1,
                label=f"31-Stock ML (Ann {sta['ann_ret_pct']:+.1f}%, Shp {sta['sharpe']:.2f}, PF {sta['pf']:.2f}, DD {sta['max_dd_pct']:.1f}%)")
        ax.plot(eq_b.index, eq_b, color="#2e7d32", ls="-", lw=2.5,
                label=f"500-Stock ML (Ann {stb['ann_ret_pct']:+.1f}%, Shp {stb['sharpe']:.2f}, PF {stb['pf']:.2f}, DD {stb['max_dd_pct']:.1f}%)")
        ax.plot(ew500_eq.index, ew500_eq, color="#fb8c00", ls=":", lw=1.8,
                label=f"S&P 500 Equal-Weight (Ann {ew500_st['ann_ret_pct']:+.1f}%, Shp {ew500_st['sharpe']:.2f})")
        ax.plot(spy_eq.index, spy_eq, color="#212121", ls="-.", lw=1.5,
                label=f"SPY Buy & Hold (Ann {spy_st['ann_ret_pct']:+.1f}%, Shp {spy_st['sharpe']:.2f})")
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_ylabel("Growth of $1.00")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper left", fontsize=8.0, frameon=True)
        ax.tick_params(axis="x", rotation=20)

    plt.tight_layout()
    out_img = PLOTS_DIR / "sp500_ab_31_vs_500.png"
    plt.savefig(out_img, dpi=160, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "n_sp500_tickers": len(sp500_data),
        "train_500_chart_info": m500_c_info,
        "train_500_short_info": m500_s_info,
        "oos_auc": {"chart_ml31": auc31_c, "chart_ml500": auc500_c, "short_ml31": auc31_s, "short_ml500": auc500_s},
        "backtest_2024_2026": res_map,
    }
    (OUTPUTS_DIR / "sp500_ab_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info(f"Saved A/B comparison plot -> {out_img}")


if __name__ == "__main__":
    main()
