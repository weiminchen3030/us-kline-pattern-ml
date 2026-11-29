"""Two rigorous anti-bias validations for Trail2.5x_CloseSL + 40-day stagnation exit:
1) 31-Stock Pool Strategy vs 31-Stock Equal-Weight Buy & Hold (2024-2026 & 2016-2026)
2) Full S&P 500 (~500 stocks) Out-of-Sample Strategy vs SPY & S&P 500 Equal-Weight Buy & Hold (2024-2026)
"""

from __future__ import annotations

import json
import logging
import urllib.request
import warnings
import joblib
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import (
    DATA_DIR,
    END_DATE,
    MODELS_DIR,
    OUTPUTS_DIR,
    PLOTS_DIR,
    RAW_DATA_DIR,
    VAL_END,
)
from analyze_ma_alignment_combos import _score_ml_probs
from backtest_10slot_portfolio import build_spy_gates, load_market_panels
from backtest_rr_exits import prepare_long_maps
from backtest_dual_track_exit import run_dual_track_portfolio
from features import add_base_features, compute_atr, REGIME_FEATURE_COLS
from patterns_chart import scan_chart_patterns_for_df
from patterns_short import detect_short_term_patterns

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

SP500_CACHE = DATA_DIR / "sp500_ohlcv_2022_2026.pkl"


def _equity_stats(eq: pd.Series) -> dict:
    r = eq.pct_change().fillna(0.0).to_numpy(dtype=float)
    n_days = len(eq)
    ann_ret = float(eq.iloc[-1] ** (252.0 / max(n_days, 1)) - 1.0)
    vol = float(np.std(r, ddof=1) * np.sqrt(252.0)) if n_days > 1 else 0.0
    sharpe = ann_ret / vol if vol > 1e-9 else 0.0
    max_dd = float((eq / eq.cummax() - 1.0).min())
    calmar = ann_ret / abs(max_dd) if abs(max_dd) > 1e-9 else 0.0
    return {
        "ann_ret_pct": round(ann_ret * 100.0, 2),
        "sharpe": round(sharpe, 3),
        "max_dd_pct": round(max_dd * 100.0, 2),
        "calmar": round(calmar, 3),
        "final_equity": round(float(eq.iloc[-1]), 4),
    }


def compute_equal_weight_bh(close_panel: pd.DataFrame, dates: pd.DatetimeIndex, exclude: set[str] | None = None) -> tuple[pd.Series, dict]:
    """Compute exact equal-weight buy-and-hold benchmark across all valid stocks in close_panel."""
    cols = [c for c in close_panel.columns if (exclude is None or c not in exclude)]
    sub = close_panel.reindex(dates)[cols].ffill()
    # Daily equal-weight average return across available stocks (standard daily-rebalanced EW index like RSP)
    daily_r = sub.pct_change().mean(axis=1, skipna=True).fillna(0.0)
    eq = (1.0 + daily_r).cumprod()
    return eq, _equity_stats(eq)


def fetch_sp500_tickers() -> list[str]:
    """Fetch current S&P 500 tickers from Wikipedia (with User-Agent header)."""
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        html = resp.read().decode("utf-8")
    tables = pd.read_html(html)
    df = tables[0]
    tickers = [str(s).strip().replace(".", "-") for s in df["Symbol"].tolist()]
    logger.info(f"Fetched {len(tickers)} S&P 500 tickers from Wikipedia.")
    return sorted(list(set(tickers)))


def load_or_download_sp500() -> dict[str, pd.DataFrame]:
    """Download and cache 2022-06-01 -> END_DATE daily OHLCV for all S&P 500 tickers."""
    if SP500_CACHE.exists():
        data = pd.read_pickle(SP500_CACHE)
        logger.info(f"Loaded cached S&P 500 OHLCV: {len(data)} tickers from {SP500_CACHE}")
        return data

    tickers = fetch_sp500_tickers()
    logger.info(f"Batch downloading {len(tickers)} S&P 500 tickers (2022-06-01 to {END_DATE})...")
    data: dict[str, pd.DataFrame] = {}
    chunk_size = 100
    for i in range(0, len(tickers), chunk_size):
        chunk = tickers[i : i + chunk_size]
        logger.info(f"  Downloading chunk {i // chunk_size + 1}/{(len(tickers) - 1) // chunk_size + 1} ({len(chunk)} tickers)...")
        batch = yf.download(
            chunk,
            start="2022-06-01",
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
                needed = ["Open", "High", "Low", "Close", "Volume"]
                if not all(c in sub.columns for c in ["Open", "High", "Low", "Close"]):
                    continue
                df = sub[[c for c in needed if c in sub.columns]].copy()
                df.index = pd.to_datetime(df.index).tz_localize(None)
                df = df.sort_index()
                df = df[~df.index.duplicated(keep="last")].dropna(subset=["Open", "High", "Low", "Close"])
                df = df[(df["High"] >= df["Low"]) & (df["Close"] > 0) & (df["Open"] > 0)]
                if "Volume" not in df.columns:
                    df["Volume"] = 0.0
                df["Volume"] = df["Volume"].fillna(0.0).astype(float)
                if len(df) >= 400:
                    data[t] = df
            except Exception:
                continue

    pd.to_pickle(data, SP500_CACHE)
    logger.info(f"Cached {len(data)} valid S&P 500 tickers -> {SP500_CACHE}")
    return data


def build_sp500_signals_and_panels(
    sp500_data: dict[str, pd.DataFrame],
    spy_raw: pd.DataFrame,
    test_start: pd.Timestamp,
) -> tuple[dict[str, pd.DataFrame], dict, dict]:
    """Scan all ~500 S&P 500 stocks for 2024-2026 OOS long setups using frozen 2015-2022 ML models."""
    short_meta = joblib.load(MODELS_DIR / "short_term_return_meta.joblib")
    chart_meta = joblib.load(MODELS_DIR / "chart_pattern_return_meta.joblib")

    panels = {"open": {}, "high": {}, "low": {}, "close": {}, "atr": {}}
    c_rows_all = []
    s_rows_all = []

    tickers = sorted(sp500_data.keys())
    logger.info(f"Scanning {len(tickers)} S&P 500 stocks for 2024-2026 chart & short-term setups...")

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

        # Short-term patterns (only keep OOS bullish setups)
        s_df = detect_short_term_patterns(feat_df)
        s_df["ma_regime"] = ma_reg
        s_df["ticker"] = t
        s_df["date"] = s_df.index
        s_pos = s_df[(s_df.index > test_start) & (s_df["short_bias"] == 1)]
        if not s_pos.empty:
            s_rows_all.append(s_pos.reset_index(drop=True))

        # Chart patterns (stride=3 strictly over OOS window to keep scan fast across 500 stocks)
        # Find index position where date > test_start
        oos_positions = np.where(feat_df.index > test_start)[0]
        if len(oos_positions) > 0:
            min_hist = max(200, int(oos_positions[0]))
            c_df = scan_chart_patterns_for_df(feat_df, ticker=t, stride=3, min_history=min_hist)
            c_pos = c_df[c_df["chart_bias"] == 1].copy()
            if not c_pos.empty:
                c_pos["date"] = pd.to_datetime(c_pos["date"])
                reg_sub = feat_df[REGIME_FEATURE_COLS].copy()
                reg_sub["ma_regime"] = ma_reg
                reg_sub["date"] = reg_sub.index
                c_pos = c_pos.merge(reg_sub, on="date", how="left")
                c_rows_all.append(c_pos)

        if idx_t % 100 == 0 or idx_t == len(tickers):
            logger.info(f"  Scanned {idx_t}/{len(tickers)} S&P 500 stocks...")

    panel_dfs = {k: pd.DataFrame(v).sort_index() for k, v in panels.items()}

    c_all = pd.concat(c_rows_all, ignore_index=True)
    s_all = pd.concat(s_rows_all, ignore_index=True)

    c_all["ml_prob"] = _score_ml_probs(c_all, chart_meta, "chart_pattern", "chart_bias")
    c_all["is_rev_ma"] = c_all["ma_regime"].isin(["neutral_ma", "bear_ma"]).astype(int)
    c_all["rank_score"] = c_all["ml_prob"] + 0.15 * c_all["is_rev_ma"]

    s_all["ml_prob"] = _score_ml_probs(s_all, short_meta, "short_pattern", "short_bias")

    c_map = {
        pd.Timestamp(dt): grp.sort_values("rank_score", ascending=False)[
            ["ticker", "chart_pattern", "ma_regime", "ml_prob", "rank_score"]
        ].to_dict("records")
        for dt, grp in c_all.groupby("date")
    }
    s_map = {
        pd.Timestamp(dt): grp.sort_values("ml_prob", ascending=False)[
            ["ticker", "short_pattern", "ma_regime", "ml_prob"]
        ].to_dict("records")
        for dt, grp in s_all.groupby("date")
    }
    logger.info(f"S&P 500 OOS bullish setups found -> Chart: {len(c_all):,}, Short-Term: {len(s_all):,}")
    return panel_dfs, c_map, s_map


def main() -> None:
    spy_gates = build_spy_gates()
    spy_raw = pd.read_csv(RAW_DATA_DIR / "SPY.csv", index_col=0, parse_dates=True)
    all_dates = spy_gates.index[200:]
    test_dates = all_dates[all_dates > pd.Timestamp(VAL_END)]

    # ==========================================================
    # VALIDATION 1: 31-Stock Pool vs 31-Stock Equal-Weight B&H
    # ==========================================================
    panels_31 = load_market_panels()
    c_map_31, s_map_31 = prepare_long_maps()

    val1_out = {}
    eq_v1_test = {}
    for pname, d_idx in [("Test_2024_2026", test_dates), ("Full_2016_2026", all_dates)]:
        spy_eq = spy_gates.loc[d_idx, "spy_close"]
        spy_eq = spy_eq / spy_eq.iloc[0]
        spy_st = _equity_stats(spy_eq)

        ew31_eq, ew31_st = compute_equal_weight_bh(panels_31["close"], d_idx, exclude={"SPY", "QQQ"})
        g2_eq, g2_st = run_dual_track_portfolio(
            d_idx, panels_31, spy_gates, c_map_31, s_map_31,
            use_spy_gate=False, close_only_sl=True, stagnation_days_chart=40, runner_r=1.5, tp_r=None, trail_atr=2.5,
        )
        g1_eq, g1_st = run_dual_track_portfolio(
            d_idx, panels_31, spy_gates, c_map_31, s_map_31,
            use_spy_gate=True, close_only_sl=True, stagnation_days_chart=40, runner_r=1.5, tp_r=None, trail_atr=2.5,
        )

        val1_out[pname] = {
            "SPY_BuyHold": spy_st,
            "Pool31_EqualWeight_BH": ew31_st,
            "Pool31_Grp2_Trail40d": g2_st,
            "Pool31_Grp1_SPYGate_Trail40d": g1_st,
        }
        if pname == "Test_2024_2026":
            eq_v1_test = {
                "SPY_BuyHold": spy_eq,
                "Pool31_EqualWeight_BH": ew31_eq,
                "Pool31_Grp2_Trail40d": g2_eq,
                "Pool31_Grp1_SPYGate_Trail40d": g1_eq,
            }

        print(f"\n=== VALIDATION 1 (31-Stock Pool vs 31-Stock Equal-Weight): {pname} ===")
        rows = []
        for k, v in val1_out[pname].items():
            rows.append({
                "Strategy": k,
                "Trades": v.get("trades", "-"),
                "Win%": v.get("win_rate", "-"),
                "PF": v.get("pf", "-"),
                "AnnRet%": v["ann_ret_pct"],
                "Sharpe": v["sharpe"],
                "MaxDD%": v["max_dd_pct"],
                "Calmar": v["calmar"],
                "Final$": v["final_equity"],
            })
        print(pd.DataFrame(rows).to_string(index=False))

    # ==========================================================
    # VALIDATION 2: Full S&P 500 (~500 Stocks) Out-of-Sample 2024-2026
    # ==========================================================
    sp500_data = load_or_download_sp500()
    panels_sp, c_map_sp, s_map_sp = build_sp500_signals_and_panels(sp500_data, spy_raw, pd.Timestamp(VAL_END))

    ew500_eq, ew500_st = compute_equal_weight_bh(panels_sp["close"], test_dates)
    sp_g2_eq, sp_g2_st = run_dual_track_portfolio(
        test_dates, panels_sp, spy_gates, c_map_sp, s_map_sp,
        use_spy_gate=False, close_only_sl=True, stagnation_days_chart=40, runner_r=1.5, tp_r=None, trail_atr=2.5,
    )
    sp_g1_eq, sp_g1_st = run_dual_track_portfolio(
        test_dates, panels_sp, spy_gates, c_map_sp, s_map_sp,
        use_spy_gate=True, close_only_sl=True, stagnation_days_chart=40, runner_r=1.5, tp_r=None, trail_atr=2.5,
    )

    val2_out = {
        "n_sp500_tickers": len(sp500_data),
        "SPY_BuyHold": val1_out["Test_2024_2026"]["SPY_BuyHold"],
        "SP500_EqualWeight_BH": ew500_st,
        "SP500_Grp2_Trail40d": sp_g2_st,
        "SP500_Grp1_SPYGate_Trail40d": sp_g1_st,
    }

    print(f"\n=== VALIDATION 2 (Full S&P 500 Universe, N={len(sp500_data)} stocks): Test 2024-2026 ===")
    rows2 = []
    for k in ["SPY_BuyHold", "SP500_EqualWeight_BH", "SP500_Grp2_Trail40d", "SP500_Grp1_SPYGate_Trail40d"]:
        v = val2_out[k]
        rows2.append({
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
    print(pd.DataFrame(rows2).to_string(index=False))

    # Plot 1x2 validation chart (2024-2026 Out-of-Sample)
    fig, axes = plt.subplots(1, 2, figsize=(17, 6.0))

    # Left: Validation 1 (31-stock pool)
    ax0 = axes[0]
    for k, col, ls, lw in [
        ("Pool31_Grp2_Trail40d", "#2e7d32", "-", 2.4),
        ("Pool31_Grp1_SPYGate_Trail40d", "#1e88e5", "-", 2.1),
        ("Pool31_EqualWeight_BH", "#fb8c00", "--", 2.0),
        ("SPY_BuyHold", "#212121", ":", 1.8),
    ]:
        st = val1_out["Test_2024_2026"][k]
        ax0.plot(eq_v1_test[k].index, eq_v1_test[k], color=col, ls=ls, lw=lw,
                 label=f"{k} (Ann {st['ann_ret_pct']:+.1f}%, Shp {st['sharpe']:.2f}, DD {st['max_dd_pct']:.1f}%)")
    ax0.set_title("Validation 1: 31-Stock Pool vs 31-Stock Equal-Weight B&H (2024–2026)", fontsize=10.5, fontweight="bold")
    ax0.set_ylabel("Growth of $1.00")
    ax0.grid(True, alpha=0.3)
    ax0.legend(loc="upper left", fontsize=8.0, frameon=True)
    ax0.tick_params(axis="x", rotation=20)

    # Right: Validation 2 (Full S&P 500)
    ax1 = axes[1]
    eq_v2_map = {
        "SP500_Grp2_Trail40d": sp_g2_eq,
        "SP500_Grp1_SPYGate_Trail40d": sp_g1_eq,
        "SP500_EqualWeight_BH": ew500_eq,
        "SPY_BuyHold": eq_v1_test["SPY_BuyHold"],
    }
    for k, col, ls, lw in [
        ("SP500_Grp2_Trail40d", "#2e7d32", "-", 2.4),
        ("SP500_Grp1_SPYGate_Trail40d", "#1e88e5", "-", 2.1),
        ("SP500_EqualWeight_BH", "#fb8c00", "--", 2.0),
        ("SPY_BuyHold", "#212121", ":", 1.8),
    ]:
        st = val2_out[k]
        ax1.plot(eq_v2_map[k].index, eq_v2_map[k], color=col, ls=ls, lw=lw,
                 label=f"{k} (Ann {st['ann_ret_pct']:+.1f}%, Shp {st['sharpe']:.2f}, DD {st['max_dd_pct']:.1f}%)")
    ax1.set_title(f"Validation 2: Full S&P 500 ({len(sp500_data)} Stocks) Trail40d vs Benchmarks (2024–2026)", fontsize=10.5, fontweight="bold")
    ax1.set_ylabel("Growth of $1.00")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper left", fontsize=8.0, frameon=True)
    ax1.tick_params(axis="x", rotation=20)

    plt.tight_layout()
    out_img = PLOTS_DIR / "sp500_validation.png"
    plt.savefig(out_img, dpi=160, bbox_inches="tight")
    plt.close(fig)
    (OUTPUTS_DIR / "sp500_validation_results.json").write_text(
        json.dumps({"validation_1_pool31": val1_out, "validation_2_sp500": val2_out}, indent=2),
        encoding="utf-8",
    )
    logger.info(f"Saved validation plot -> {out_img}")


if __name__ == "__main__":
    main()
