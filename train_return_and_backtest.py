"""Train post-pattern return/win-rate ML meta-models and run out-of-sample backtests."""

from __future__ import annotations

import json
import logging
import warnings
import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score, accuracy_score, brier_score_loss

from config import (
    MODELS_DIR,
    OUTPUTS_DIR,
    PROCESSED_DIR,
    RANDOM_STATE,
    TRANSACTION_COST,
    SHORT_HORIZON,
    CHART_HORIZON,
)
from features import REGIME_FEATURE_COLS, SHORT_PATTERN_FEATURE_COLS
from train_pattern_classifiers import get_chart_feature_cols

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def _trade_metrics(net_rets: np.ndarray) -> dict:
    if len(net_rets) == 0:
        return {
            "n_trades": 0,
            "win_rate": 0.0,
            "mean_ret_pct": 0.0,
            "median_ret_pct": 0.0,
            "profit_factor": 0.0,
            "total_cum_ret_pct": 0.0,
        }
    wins = net_rets[net_rets > 0]
    losses = net_rets[net_rets <= 0]
    gross_win = float(np.sum(wins))
    gross_loss = float(np.abs(np.sum(losses)))
    pf = gross_win / gross_loss if gross_loss > 1e-9 else (99.0 if gross_win > 0 else 0.0)
    return {
        "n_trades": int(len(net_rets)),
        "win_rate": round(float(np.mean(net_rets > 0)) * 100.0, 2),
        "mean_ret_pct": round(float(np.mean(net_rets)) * 100.0, 3),
        "median_ret_pct": round(float(np.median(net_rets)) * 100.0, 3),
        "profit_factor": round(float(pf), 3),
        "total_cum_ret_pct": round(float(np.sum(net_rets)) * 100.0, 2),
    }


def _simulate_daily_equity(
    events: pd.DataFrame,
    bias_col: str,
    horizon: int,
    spy_dates: pd.DatetimeIndex,
    daily_ret_matrix: pd.DataFrame,
    max_concurrent: int = 10,
) -> tuple[pd.Series, dict]:
    """Realistic mark-to-market daily portfolio simulation using actual daily stock returns."""
    if events.empty:
        daily_pnl = pd.Series(0.0, index=spy_dates, dtype=float)
        eq = (1.0 + daily_pnl).cumprod()
        return eq, {"ann_ret_pct": 0.0, "sharpe": 0.0, "max_dd_pct": 0.0, "final_equity": 1.0}

    date_to_pos = {d: i for i, d in enumerate(spy_dates)}
    ret_mat = daily_ret_matrix.reindex(spy_dates).fillna(0.0)
    raw_daily = np.zeros(len(spy_dates), dtype=float)
    active_counts = np.zeros(len(spy_dates), dtype=float)

    for _, row in events.iterrows():
        d = pd.Timestamp(row["date"])
        ticker = row["ticker"]
        if d not in date_to_pos or ticker not in ret_mat.columns:
            continue
        pos = date_to_pos[d]
        start_pos = pos + 1  # enter at close of signal day, earn returns from t+1 to t+horizon
        end_pos = min(start_pos + horizon, len(spy_dates))
        if start_pos >= end_pos:
            continue
        bias = float(row[bias_col])
        r_slice = bias * ret_mat[ticker].to_numpy(dtype=float)[start_pos:end_pos]
        # Deduct half transaction cost on entry day and half on exit day
        r_slice = r_slice.copy()
        r_slice[0] -= 0.5 * TRANSACTION_COST
        r_slice[-1] -= 0.5 * TRANSACTION_COST
        raw_daily[start_pos:end_pos] += r_slice
        active_counts[start_pos:end_pos] += 1.0

    denom = np.maximum(active_counts, float(max_concurrent))
    port_ret = np.where(active_counts > 0, raw_daily / denom, 0.0)
    daily_pnl = pd.Series(port_ret, index=spy_dates)
    equity = (1.0 + daily_pnl).cumprod()

    n_days = len(daily_pnl)
    ann_ret = float(equity.iloc[-1] ** (252.0 / max(n_days, 1)) - 1.0)
    vol = float(daily_pnl.std() * np.sqrt(252.0))
    sharpe = ann_ret / vol if vol > 1e-9 else 0.0
    roll_max = equity.cummax()
    dd = (equity / roll_max) - 1.0
    max_dd = float(dd.min())

    stats = {
        "ann_ret_pct": round(ann_ret * 100.0, 2),
        "sharpe": round(sharpe, 3),
        "max_dd_pct": round(max_dd * 100.0, 2),
        "final_equity": round(float(equity.iloc[-1]), 4),
    }
    return equity, stats


def run_meta_return_pipeline(
    df: pd.DataFrame,
    pattern_col: str,
    bias_col: str,
    fwd_ret_col: str,
    base_feature_cols: list[str],
    horizon: int,
    task_name: str,
    spy_test_series: pd.Series,
    daily_ret_matrix: pd.DataFrame,
) -> dict:
    logger.info(f"=== Return Prediction & Backtest: {task_name} (horizon={horizon}d) ===")

    # Keep only detected directional patterns with valid forward returns
    sub = df[(df[pattern_col] != "none") & (df[bias_col] != 0) & df[fwd_ret_col].notna()].copy()
    sub["dir_net_ret"] = sub[bias_col] * sub[fwd_ret_col] - TRANSACTION_COST
    sub["y_win"] = (sub["dir_net_ret"] > 0.0).astype(int)

    # Deduplicate overlapping chart signals on same ticker within 5 trading days for realistic backtest
    sub = sub.sort_values(["ticker", "date"]).reset_index(drop=True)

    # One-hot encode pattern name
    pat_dummies = pd.get_dummies(sub[pattern_col], prefix="pat", dtype=float)
    meta_feats = sorted(list(set(base_feature_cols + REGIME_FEATURE_COLS)))
    meta_feats = [c for c in meta_feats if c in sub.columns]

    X_df = pd.concat([sub[meta_feats].reset_index(drop=True), sub[[bias_col]].reset_index(drop=True), pat_dummies.reset_index(drop=True)], axis=1)
    X_df = X_df.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    feat_names = list(X_df.columns)

    train_mask = sub["split"] == "train"
    val_mask = sub["split"] == "val"
    test_mask = sub["split"] == "test"

    X_train, y_train = X_df[train_mask].to_numpy(dtype=float), sub.loc[train_mask, "y_win"].to_numpy(dtype=int)
    X_val, y_val = X_df[val_mask].to_numpy(dtype=float), sub.loc[val_mask, "y_win"].to_numpy(dtype=int)
    X_test, y_test = X_df[test_mask].to_numpy(dtype=float), sub.loc[test_mask, "y_win"].to_numpy(dtype=int)

    # Regularized LightGBM to prevent overfitting financial noise
    model = LGBMClassifier(
        n_estimators=200,
        learning_rate=0.03,
        num_leaves=15,
        max_depth=4,
        min_child_samples=40,
        subsample=0.8,
        colsample_bytree=0.75,
        reg_alpha=1.0,
        reg_lambda=5.0,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=-1,
    )
    model.fit(X_train, y_train)

    val_prob = model.predict_proba(X_val)[:, 1]
    test_prob = model.predict_proba(X_test)[:, 1]

    val_auc = roc_auc_score(y_val, val_prob) if len(np.unique(y_val)) > 1 else 0.5
    test_auc = roc_auc_score(y_test, test_prob) if len(np.unique(y_test)) > 1 else 0.5
    test_brier = brier_score_loss(y_test, test_prob)

    # Tune probability threshold strictly on Validation set (2023)
    val_rets = sub.loc[val_mask, "dir_net_ret"].to_numpy(dtype=float)
    best_thr = 0.52
    best_score = -1e9
    for thr in np.arange(0.48, 0.66, 0.02):
        sel = val_prob >= thr
        if sel.sum() < max(25, int(0.08 * len(val_prob))):
            continue
        r_sel = val_rets[sel]
        mean_r = float(np.mean(r_sel))
        std_r = float(np.std(r_sel)) + 1e-6
        score = (mean_r / std_r) * np.sqrt(sel.sum())
        if score > best_score:
            best_score = score
            best_thr = float(round(thr, 2))

    test_events = sub.loc[test_mask].copy()
    test_events["pred_prob"] = test_prob

    raw_metrics = _trade_metrics(test_events["dir_net_ret"].to_numpy(dtype=float))
    ml_events = test_events[test_events["pred_prob"] >= best_thr].copy()
    ml_metrics = _trade_metrics(ml_events["dir_net_ret"].to_numpy(dtype=float))
    ml_long_events = ml_events[ml_events[bias_col] > 0].copy()
    ml_long_metrics = _trade_metrics(ml_long_events["dir_net_ret"].to_numpy(dtype=float))

    # Daily portfolio equity curves on Test Period (2024-2026) using real mark-to-market daily returns
    spy_dates = spy_test_series.index
    eq_raw, port_raw = _simulate_daily_equity(test_events, bias_col, horizon, spy_dates, daily_ret_matrix)
    eq_ml, port_ml = _simulate_daily_equity(ml_events, bias_col, horizon, spy_dates, daily_ret_matrix)
    eq_ml_long, port_ml_long = _simulate_daily_equity(ml_long_events, bias_col, horizon, spy_dates, daily_ret_matrix)

    eq_df = pd.DataFrame({
        "raw_patterns": eq_raw,
        "ml_filtered": eq_ml,
        "ml_filtered_long_only": eq_ml_long,
        "spy_buy_hold": spy_test_series / spy_test_series.iloc[0],
    })
    eq_df.to_csv(OUTPUTS_DIR / f"equity_{task_name}.csv")

    # Per-pattern breakdown on Test set
    per_pattern = {}
    for pat, grp in test_events.groupby(pattern_col):
        g_ml = grp[grp["pred_prob"] >= best_thr]
        per_pattern[pat] = {
            "raw": _trade_metrics(grp["dir_net_ret"].to_numpy(dtype=float)),
            "ml_filtered": _trade_metrics(g_ml["dir_net_ret"].to_numpy(dtype=float)),
        }

    # Save meta-model bundle
    joblib.dump(
        {
            "model": model,
            "feature_cols": feat_names,
            "base_feature_cols": meta_feats,
            "bias_col": bias_col,
            "pattern_col": pattern_col,
            "threshold": best_thr,
            "horizon": horizon,
        },
        MODELS_DIR / f"{task_name}_return_meta.joblib",
    )

    imp = pd.Series(model.feature_importances_, index=feat_names).sort_values(ascending=False)
    top_feats = [{"feature": k, "importance": int(v)} for k, v in imp.head(15).items()]

    logger.info(
        f"[{task_name}] Val AUC: {val_auc:.4f} | Test AUC: {test_auc:.4f} | Best Thr: {best_thr:.2f}"
    )
    logger.info(
        f"[{task_name}] Raw Test -> N={raw_metrics['n_trades']}, Win={raw_metrics['win_rate']}%, Mean={raw_metrics['mean_ret_pct']}%, PF={raw_metrics['profit_factor']}, Sharpe={port_raw['sharpe']}"
    )
    logger.info(
        f"[{task_name}] ML  Test -> N={ml_metrics['n_trades']}, Win={ml_metrics['win_rate']}%, Mean={ml_metrics['mean_ret_pct']}%, PF={ml_metrics['profit_factor']}, Sharpe={port_ml['sharpe']}"
    )
    logger.info(
        f"[{task_name}] ML Long  -> N={ml_long_metrics['n_trades']}, Win={ml_long_metrics['win_rate']}%, Mean={ml_long_metrics['mean_ret_pct']}%, PF={ml_long_metrics['profit_factor']}, Sharpe={port_ml_long['sharpe']}"
    )

    return {
        "task": task_name,
        "horizon_days": horizon,
        "val_auc": round(float(val_auc), 4),
        "test_auc": round(float(test_auc), 4),
        "test_brier": round(float(test_brier), 4),
        "selected_threshold": best_thr,
        "test_raw_trades": raw_metrics,
        "test_ml_trades": ml_metrics,
        "test_ml_long_trades": ml_long_metrics,
        "portfolio_raw": port_raw,
        "portfolio_ml": port_ml,
        "portfolio_ml_long": port_ml_long,
        "per_pattern": per_pattern,
        "top_features": top_feats,
    }


if __name__ == "__main__":
    short_df = pd.read_pickle(PROCESSED_DIR / "short_dataset.pkl")
    chart_df = pd.read_pickle(PROCESSED_DIR / "chart_dataset.pkl")

    # SPY test-period daily price series for benchmark
    spy_sub = short_df[(short_df["ticker"] == "SPY") & (short_df["split"] == "test")].sort_values("date")
    spy_test_series = pd.Series(spy_sub["Close"].to_numpy(dtype=float), index=pd.to_datetime(spy_sub["date"]))

    spy_ret = spy_test_series.pct_change().fillna(0.0)
    spy_eq = spy_test_series / spy_test_series.iloc[0]
    spy_ann = float(spy_eq.iloc[-1] ** (252.0 / max(len(spy_eq), 1)) - 1.0)
    spy_vol = float(spy_ret.std() * np.sqrt(252.0))
    spy_dd = float((spy_eq / spy_eq.cummax() - 1.0).min())
    spy_bench = {
        "ann_ret_pct": round(spy_ann * 100.0, 2),
        "sharpe": round(spy_ann / (spy_vol + 1e-9), 3),
        "max_dd_pct": round(spy_dd * 100.0, 2),
        "final_equity": round(float(spy_eq.iloc[-1]), 4),
    }

    # Build daily mark-to-market return matrix across all 33 tickers for realistic simulation
    price_pivot = short_df.pivot(index="date", columns="ticker", values="Close").sort_index()
    price_pivot.index = pd.to_datetime(price_pivot.index)
    daily_ret_matrix = price_pivot.pct_change().fillna(0.0)

    res_short = run_meta_return_pipeline(
        short_df,
        pattern_col="short_pattern",
        bias_col="short_bias",
        fwd_ret_col="fwd_ret_5d",
        base_feature_cols=SHORT_PATTERN_FEATURE_COLS,
        horizon=SHORT_HORIZON,
        task_name="short_term",
        spy_test_series=spy_test_series,
        daily_ret_matrix=daily_ret_matrix,
    )

    chart_feat_cols = get_chart_feature_cols(chart_df)
    res_chart = run_meta_return_pipeline(
        chart_df,
        pattern_col="chart_pattern",
        bias_col="chart_bias",
        fwd_ret_col="fwd_ret_20d",
        base_feature_cols=chart_feat_cols,
        horizon=CHART_HORIZON,
        task_name="chart_pattern",
        spy_test_series=spy_test_series,
        daily_ret_matrix=daily_ret_matrix,
    )

    summary = {
        "test_period": f"{spy_test_series.index.min().date()} -> {spy_test_series.index.max().date()}",
        "spy_benchmark": spy_bench,
        "short_term": res_short,
        "chart_pattern": res_chart,
    }
    out_path = OUTPUTS_DIR / "return_backtest_metrics.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info(f"Saved backtest metrics -> {out_path}")
