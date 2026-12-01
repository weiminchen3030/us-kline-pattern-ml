"""1-Year Multi-Regime 3-Minute Intraday ML Trainer & Strict 3-Month OOS Benchmark (47 US Leaders, 1.53M SIP Bars).

Strict chronological split across 251 trading days (2025-12 to 2026-11):
  - Train: First 65% (~163 trading days, ~8 months)
  - Val:   Next 10% (~25 trading days, ~1 month)
  - Strict OOS Test: Final 25% (~63 completely unseen trading days, 3 FULL MONTHS!)

Tests BOTH Intrabar SL and Close-Only SL (+1.5R TP vs -1.0R SL, 20-bar / 60-min horizon, EOD flat at 15:54 ET).
"""
from __future__ import annotations

import json
import logging
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

import joblib
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import CHART_PATTERNS, CHART_WINDOW, DATA_DIR, MODELS_DIR, OUTPUTS_DIR, PLOTS_DIR, SHORT_TERM_PATTERNS
from patterns_chart import extract_window_features_and_label
from patterns_short import detect_short_term_patterns
from train_intraday_3m import INTRADAY_EXTRA_COLS, INTRADAY_RT_COST, add_intraday_3m_features

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

SRC_PKL = DATA_DIR / "alpaca_3m_1year_47stocks.pkl"


def _sim_3m_tb(
    h_arr: np.ndarray, l_arr: np.ndarray, c_arr: np.ndarray, a_arr: np.ndarray,
    d_arr: np.ndarray, m_arr: np.ndarray, idx: int, direction: int,
    close_only_sl: bool = False, tp_r: float = 1.5, max_bars: int = 20,
) -> tuple[float, float, int]:
    n = len(c_arr)
    if idx >= n - 2 or m_arr[idx] >= 372:
        return np.nan, np.nan, -1
    entry = float(c_arr[idx])
    atr = float(a_arr[idx])
    if not (np.isfinite(entry) and np.isfinite(atr) and entry > 0 and atr > 0):
        return np.nan, np.nan, -1
    s0 = max(0, idx - 5)
    if direction == 1:
        sw = float(np.nanmin(l_arr[s0 : idx + 1]))
        dist = float(np.clip(entry - (sw - 0.25 * atr), 0.8 * atr, 2.5 * atr))
        sl_px, tp_px = entry - dist, entry + tp_r * dist
    else:
        sw = float(np.nanmax(h_arr[s0 : idx + 1]))
        dist = float(np.clip((sw + 0.25 * atr) - entry, 0.8 * atr, 2.5 * atr))
        sl_px, tp_px = entry + dist, entry - tp_r * dist

    eday = d_arr[idx]
    exit_px = entry
    for j in range(idx + 1, min(idx + max_bars + 1, n)):
        if d_arr[j] != eday:
            break
        h, l, c = float(h_arr[j]), float(l_arr[j]), float(c_arr[j])
        if direction == 1:
            if (c <= sl_px) if close_only_sl else (l <= sl_px):
                exit_px = c if close_only_sl else sl_px
                break
            if h >= tp_px:
                exit_px = tp_px
                break
        else:
            if (c >= sl_px) if close_only_sl else (h >= sl_px):
                exit_px = c if close_only_sl else sl_px
                break
            if l <= tp_px:
                exit_px = tp_px
                break
        exit_px = c
        if m_arr[j] >= 384:
            break

    gross_ret = direction * ((exit_px / entry) - 1.0)
    net_ret = gross_ret - INTRADAY_RT_COST
    net_r = (direction * (exit_px - entry) - entry * INTRADAY_RT_COST) / dist
    return net_ret * 100.0, net_r, (1 if net_ret > 0 else 0)


def _worker_extract_ticker(args: tuple[str, pd.DataFrame, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    t, raw, spy_3m = args
    bull_s_pats = [k for k, v in SHORT_TERM_PATTERNS.items() if v["bias"] == 1]
    bear_s_pats = [k for k, v in SHORT_TERM_PATTERNS.items() if v["bias"] == -1]

    fdf = add_intraday_3m_features(raw, spy_3m=spy_3m)
    sdf = detect_short_term_patterns(fdf)

    bp_cols = [f"pat_{p}" for p in bull_s_pats if f"pat_{p}" in sdf.columns]
    sp_cols = [f"pat_{p}" for p in bear_s_pats if f"pat_{p}" in sdf.columns]
    sdf["n_short_bull_5b"] = (sdf[bp_cols].rolling(5, min_periods=1).max() > 0).sum(axis=1)
    sdf["n_short_bear_5b"] = (sdf[sp_cols].rolling(5, min_periods=1).max() > 0).sum(axis=1)

    h_arr = sdf["High"].to_numpy(dtype=float)
    l_arr = sdf["Low"].to_numpy(dtype=float)
    c_arr = sdf["Close"].to_numpy(dtype=float)
    v_arr = sdf["Volume"].to_numpy(dtype=float)
    a_arr = sdf["atr_14"].to_numpy(dtype=float)
    d_arr = np.array([ts.date() for ts in sdf.index])
    m_arr = sdf["mins_since_open"].to_numpy(dtype=float)
    idx_ts = sdf.index

    # Pre-extract extra cols as numpy dict for fast inner loop
    ex_arrs = {col: sdf[col].to_numpy(dtype=float) for col in INTRADAY_EXTRA_COLS if col in sdf.columns}
    rsi_arr = sdf["rsi_14"].to_numpy(dtype=float) if "rsi_14" in sdf.columns else np.full(len(sdf), 50.0)
    br_arr = sdf["body_ratio"].to_numpy(dtype=float)
    ra_arr = sdf["range_atr"].to_numpy(dtype=float)

    # 1) Chart events (stride=4 = every 12 mins -> ~2,500 events/ticker across 1 year)
    c_rows = []
    for i in range(CHART_WINDOW, len(sdf) - 2, 4):
        feats, label = extract_window_features_and_label(
            h_arr[i - CHART_WINDOW + 1 : i + 1],
            l_arr[i - CHART_WINDOW + 1 : i + 1],
            c_arr[i - CHART_WINDOW + 1 : i + 1],
            v_arr[i - CHART_WINDOW + 1 : i + 1],
        )
        if label == "none":
            continue
        cb = CHART_PATTERNS.get(label, {}).get("bias", 0)
        if cb == 0:
            continue
        ret_in, r_in, w_in = _sim_3m_tb(h_arr, l_arr, c_arr, a_arr, d_arr, m_arr, i, cb, close_only_sl=False)
        if w_in < 0:
            continue
        ret_cl, r_cl, w_cl = _sim_3m_tb(h_arr, l_arr, c_arr, a_arr, d_arr, m_arr, i, cb, close_only_sl=True)
        row = {**feats, **{col: float(ex_arrs[col][i]) for col in ex_arrs}}
        row.update({
            "ticker": t, "day": d_arr[i], "chart_pattern": label, "chart_bias": cb,
            "rsi_14": float(rsi_arr[i]),
            "ret_in": ret_in, "r_in": r_in, "y_in": w_in,
            "ret_cl": ret_cl, "r_cl": r_cl, "y_cl": w_cl,
        })
        c_rows.append(row)

    # 2) Short-term events (stride=2 for speed -> ~5,000 events/ticker)
    s_rows = []
    s_biases = sdf["short_bias"].to_numpy(dtype=int)
    s_pats = sdf["short_pattern"].to_numpy()
    for i in range(60, len(sdf) - 2, 2):
        b = int(s_biases[i])
        if b == 0:
            continue
        ret_in, r_in, w_in = _sim_3m_tb(h_arr, l_arr, c_arr, a_arr, d_arr, m_arr, i, b, close_only_sl=False)
        if w_in < 0:
            continue
        ret_cl, r_cl, w_cl = _sim_3m_tb(h_arr, l_arr, c_arr, a_arr, d_arr, m_arr, i, b, close_only_sl=True)
        row = {col: float(ex_arrs[col][i]) for col in ex_arrs}
        row.update({
            "ticker": t, "day": d_arr[i], "short_pattern": str(s_pats[i]), "short_bias": b,
            "rsi_14": float(rsi_arr[i]), "body_ratio": float(br_arr[i]), "range_atr": float(ra_arr[i]),
            "ret_in": ret_in, "r_in": r_in, "y_in": w_in,
            "ret_cl": ret_cl, "r_cl": r_cl, "y_cl": w_cl,
        })
        s_rows.append(row)

    return pd.DataFrame(c_rows), pd.DataFrame(s_rows)


def _stats(sub: pd.DataFrame, name: str, r_col: str, ret_col: str) -> dict:
    if sub.empty:
        return {"Slice": name, "N": 0, "Win%": 0.0, "AvgR": 0.0, "AvgRet%": 0.0, "PF": 0.0}
    r = sub[r_col].to_numpy(dtype=float)
    gp = float(np.sum(r[r > 0]))
    gl = float(-np.sum(r[r < 0]))
    return {
        "Slice": name,
        "N": int(len(sub)),
        "Win%": round(float(np.mean(r > 0)) * 100.0, 1),
        "AvgR": round(float(np.mean(r)), 3),
        "AvgRet%": round(float(sub[ret_col].mean()), 3),
        "PF": round(gp / gl, 2) if gl > 1e-9 else 9.99,
    }


def _train_eval(df: pd.DataFrame, pat_col: str, bias_col: str, y_col: str, save_name: str) -> tuple[pd.DataFrame, dict]:
    days = sorted(df["day"].unique())
    n_days = len(days)
    tr_end = days[int(n_days * 0.65)]
    va_end = days[int(n_days * 0.75)]

    pat_dummies = pd.get_dummies(df[pat_col], prefix="pat", dtype=float)
    drop_cols = {"ticker", "day", pat_col, "ret_in", "r_in", "y_in", "ret_cl", "r_cl", "y_cl"}
    num_cols = [c for c in df.columns if c not in drop_cols]
    X_full = pd.concat([df[num_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).reset_index(drop=True), pat_dummies.reset_index(drop=True)], axis=1)
    y_full = df[y_col].to_numpy(dtype=int)

    tr_m = (df["day"] <= tr_end).to_numpy()
    va_m = ((df["day"] > tr_end) & (df["day"] <= va_end)).to_numpy()
    te_m = (df["day"] > va_end).to_numpy()

    model = lgb.LGBMClassifier(
        n_estimators=500, learning_rate=0.03, num_leaves=31, min_child_samples=120,
        subsample=0.8, colsample_bytree=0.8, reg_alpha=2.0, reg_lambda=5.0, random_state=42, verbose=-1,
    )
    model.fit(X_full[tr_m], y_full[tr_m], eval_set=[(X_full[va_m], y_full[va_m])], callbacks=[lgb.early_stopping(40, verbose=False)])
    oos = df[te_m].copy().reset_index(drop=True)
    oos["ml_prob"] = model.predict_proba(X_full[te_m])[:, 1]
    bundle = {
        "model": model, "feature_cols": list(X_full.columns), "pat_col": pat_col, "bias_col": bias_col,
        "oos_days": int(len(oos["day"].unique())), "oos_start": str(oos["day"].min()), "oos_end": str(oos["day"].max()),
    }
    joblib.dump(bundle, MODELS_DIR / save_name)
    return oos, bundle


def main() -> None:
    data_3m: dict[str, pd.DataFrame] = pd.read_pickle(SRC_PKL)
    spy_3m = data_3m["SPY"]
    tickers = sorted(data_3m.keys())
    logger.info(f"Parallel extracting 1-Year 3m patterns & labels across {len(tickers)} tickers (6 workers)...")

    c_parts, s_parts = [], []
    tasks = [(t, data_3m[t], spy_3m) for t in tickers]
    with ProcessPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(_worker_extract_ticker, item) for item in tasks]
        done = 0
        for fut in as_completed(futs):
            cf, sf = fut.result()
            if not cf.empty:
                c_parts.append(cf)
            if not sf.empty:
                s_parts.append(sf)
            done += 1
            if done % 10 == 0 or done == len(tickers):
                logger.info(f"  Extracted {done}/{len(tickers)} tickers...")

    c_df = pd.concat(c_parts, ignore_index=True)
    s_df = pd.concat(s_parts, ignore_index=True)
    logger.info(f"1-YEAR 3m Datasets: {len(c_df):,} chart events, {len(s_df):,} short-term events.")

    # Train & Evaluate on Intrabar SL AND Close-Only SL
    c_oos_in, c_b_in = _train_eval(c_df, "chart_pattern", "chart_bias", "y_in", "intraday_3m_1y_chart_intrabar.joblib")
    c_oos_cl, c_b_cl = _train_eval(c_df, "chart_pattern", "chart_bias", "y_cl", "intraday_3m_1y_chart_closesl.joblib")
    s_oos_cl, s_b_cl = _train_eval(s_df, "short_pattern", "short_bias", "y_cl", "intraday_3m_1y_short_closesl.joblib")

    print(f"\n=== 1-YEAR ALPACA 3m ML — STRICT 3-MONTH OOS ({c_b_cl['oos_start']} -> {c_b_cl['oos_end']}, {c_b_cl['oos_days']} unseen days) ===")

    print("\n--- [A] 3m CHART PATTERNS: INTRABAR SL vs CLOSE-ONLY SL (ML FILTERING EDGE) ---")
    rows_a = [
        _stats(c_oos_in, "[Intrabar SL] ALL 3m Chart", "r_in", "ret_in"),
        _stats(c_oos_in[c_oos_in["ml_prob"] >= 0.45], "[Intrabar SL] ML >= 45%", "r_in", "ret_in"),
        _stats(c_oos_in[c_oos_in["ml_prob"] >= 0.50], "[Intrabar SL] ML >= 50%", "r_in", "ret_in"),
        _stats(c_oos_in[c_oos_in["ml_prob"] >= 0.55], "[Intrabar SL] ML >= 55%", "r_in", "ret_in"),
        _stats(c_oos_cl, "[Close-Only SL] ALL 3m Chart", "r_cl", "ret_cl"),
        _stats(c_oos_cl[c_oos_cl["chart_bias"] == 1], "[Close-Only SL]   Long Only", "r_cl", "ret_cl"),
        _stats(c_oos_cl[c_oos_cl["chart_bias"] == -1], "[Close-Only SL]   Short Only", "r_cl", "ret_cl"),
        _stats(c_oos_cl[c_oos_cl["ml_prob"] >= 0.50], "[Close-Only SL] ML >= 50%", "r_cl", "ret_cl"),
        _stats(c_oos_cl[c_oos_cl["ml_prob"] >= 0.55], "[Close-Only SL] ML >= 55%", "r_cl", "ret_cl"),
        _stats(c_oos_cl[c_oos_cl["ml_prob"] >= 0.60], "[Close-Only SL] ML >= 60%", "r_cl", "ret_cl"),
        _stats(c_oos_cl[c_oos_cl["is_open_drive"] == 1], "[Close-Only SL] Time: Open 09:30-10:30", "r_cl", "ret_cl"),
        _stats(c_oos_cl[c_oos_cl["is_midday_chop"] == 1], "[Close-Only SL] Time: Midday 11:30-14:00", "r_cl", "ret_cl"),
        _stats(c_oos_cl[c_oos_cl["mins_since_open"] >= 270], "[Close-Only SL] Time: Power 14:00-16:00", "r_cl", "ret_cl"),
        _stats(c_oos_cl[((c_oos_cl["chart_bias"] == 1) & (c_oos_cl["above_vwap"] == 1)) | ((c_oos_cl["chart_bias"] == -1) & (c_oos_cl["above_vwap"] == 0))], "[Close-Only SL] VWAP Aligned", "r_cl", "ret_cl"),
        _stats(c_oos_cl[((c_oos_cl["chart_bias"] == 1) & (c_oos_cl["n_short_bull_5b"] >= 1)) | ((c_oos_cl["chart_bias"] == -1) & (c_oos_cl["n_short_bear_5b"] >= 1))], "[Close-Only SL] Cross-TF Resonance", "r_cl", "ret_cl"),
    ]
    print(pd.DataFrame(rows_a).to_string(index=False))

    print("\n--- [B] 3m SHORT-TERM CANDLESTICKS (CLOSE-ONLY SL, 3-MONTH STRICT OOS) ---")
    rows_b = [
        _stats(s_oos_cl, "ALL 3m Short Candlesticks", "r_cl", "ret_cl"),
        _stats(s_oos_cl[s_oos_cl["short_bias"] == 1], "  Long Only", "r_cl", "ret_cl"),
        _stats(s_oos_cl[s_oos_cl["short_bias"] == -1], "  Short Only", "r_cl", "ret_cl"),
        _stats(s_oos_cl[s_oos_cl["ml_prob"] >= 0.50], "  ML >= 50%", "r_cl", "ret_cl"),
        _stats(s_oos_cl[s_oos_cl["ml_prob"] >= 0.55], "  ML >= 55%", "r_cl", "ret_cl"),
        _stats(s_oos_cl[s_oos_cl["ml_prob"] >= 0.60], "  ML >= 60%", "r_cl", "ret_cl"),
    ]
    print(pd.DataFrame(rows_b).to_string(index=False))

    p_rows = [_stats(g, f"{pat} ({'L' if g['chart_bias'].iloc[0]==1 else 'S'})", "r_cl", "ret_cl") for pat, g in c_oos_cl.groupby("chart_pattern") if len(g) >= 100]
    p_tbl = pd.DataFrame(p_rows).sort_values("AvgR", ascending=False)
    print("\n--- [C] 3m CHART PATTERN LEADERBOARD (3-MONTH STRICT OOS, CLOSE-ONLY SL, N>=100) ---")
    print(p_tbl.to_string(index=False))

    (OUTPUTS_DIR / "intraday_3m_1year_oos.json").write_text(
        json.dumps({"chart_oos": rows_a, "short_oos": rows_b, "patterns": p_rows}, indent=2), encoding="utf-8"
    )

    # Save crisp 2-panel OOS chart
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.4))
    sub_ml = pd.DataFrame([rows_a[4], rows_a[7], rows_a[8], rows_a[9]])
    ax1.bar(np.arange(len(sub_ml)), sub_ml["AvgR"], color=["#757575", "#1e88e5", "#2e7d32", "#00695c"])
    ax1.axhline(0, color="#212121", lw=0.8)
    ax1.set_xticks(np.arange(len(sub_ml)))
    ax1.set_xticklabels([f"{r['Slice'].replace('[Close-Only SL] ','')}\n(n={r['N']}, PF={r['PF']})" for _, r in sub_ml.iterrows()], fontsize=8.2)
    ax1.set_ylabel("Average Net R per Trade (+1.5R / -1.0R)")
    ax1.set_title("1-Year 3m Chart ML Filtering (3-Month Strict OOS, Close-SL)", fontsize=10.2, fontweight="bold")
    ax1.grid(True, axis="y", alpha=0.3)

    top_p = p_tbl.head(8)
    ax2.barh(np.arange(len(top_p)), top_p["AvgR"], color="#1e88e5")
    ax2.axvline(0, color="#212121", lw=0.8)
    ax2.set_yticks(np.arange(len(top_p)))
    ax2.set_yticklabels([f"{r['Slice']} (n={r['N']}, PF={r['PF']})" for _, r in top_p.iterrows()], fontsize=8.2)
    ax2.invert_yaxis()
    ax2.set_xlabel("Average Net R per Trade")
    ax2.set_title("Top 3m Chart Patterns (3-Month Strict OOS)", fontsize=10.2, fontweight="bold")
    ax2.grid(True, axis="x", alpha=0.3)

    plt.tight_layout()
    out_img = PLOTS_DIR / "intraday_3m_1year_oos.png"
    plt.savefig(out_img, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved 1-year 3m OOS plot -> {out_img}")


if __name__ == "__main__":
    main()
