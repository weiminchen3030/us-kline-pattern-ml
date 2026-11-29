"""One-click Daily S&P 500 Scanner (A1 Strategy: SPY Gate + 31-Stock ML + Trail2.5x_CloseSL 40d + 0.70Δ Call Plan).

Usage:
    python daily_sp500_scanner.py              # Use cached S&P 500 OHLCV (fast ~15s)
    python daily_sp500_scanner.py --refresh    # Refresh latest daily bars from Yahoo Finance first
"""

from __future__ import annotations

import logging
import sys
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import (
    CHART_WINDOW,
    DATA_DIR,
    MODELS_DIR,
    OUTPUTS_DIR,
    PLOTS_DIR,
    RAW_DATA_DIR,
)
from analyze_ma_alignment_combos import _score_ml_probs
from backtest_10slot_portfolio import build_spy_gates
from backtest_rr_exits import compute_structural_sl
from data_loader import fetch_ticker
from features import REGIME_FEATURE_COLS, add_base_features, compute_atr
from patterns_chart import extract_window_features_and_label
from patterns_short import detect_short_term_patterns
from simulate_call_options import RISK_FREE_RATE, bs_call_price, strike_for_target_delta
from validate_sp500_and_ew import SP500_CACHE, load_or_download_sp500
from visualize_all_patterns import (
    _draw_chart_overlay,
    _set_date_xticks,
    add_ma_columns,
    add_ma_figure_legend,
    draw_candlesticks,
)

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def run_daily_scan(refresh: bool = False, top_n_chart: int = 10, top_n_short: int = 5, target_delta: float = 0.70, target_dte: int = 75) -> None:
    if refresh:
        logger.info("Refreshing SPY and S&P 500 latest daily data from Yahoo Finance...")
        fetch_ticker("SPY", force=True)
        if SP500_CACHE.exists():
            SP500_CACHE.unlink()

    spy_raw = pd.read_csv(RAW_DATA_DIR / "SPY.csv", index_col=0, parse_dates=True)
    spy_gates = build_spy_gates()
    latest_spy_dt = spy_gates.index[-1]
    spy_s_bear = bool(spy_gates.iloc[-1]["spy_short_bear"])
    spy_c_bear = bool(spy_gates.iloc[-1]["spy_chart_bear"])
    spy_close = float(spy_gates.iloc[-1]["spy_close"])

    if spy_c_bear:
        gate_banner = "RED (RISK-OFF) — SPY Chart Bear Gate ACTIVE -> Pause ALL new Long entries!"
    elif spy_s_bear:
        gate_banner = "YELLOW (CAUTION) — SPY Short-Term Bear Gate ACTIVE -> Chart Longs OK, Pause Short-Term Longs"
    else:
        gate_banner = "GREEN (RISK-ON) — Clear to open Chart Longs & Idle Short-Term Longs"

    print("\n" + "=" * 95)
    print(f" DAILY S&P 500 SCANNER (Model A1: SPY Gate + 31-Stock ML) | As of {latest_spy_dt.strftime('%Y-%m-%d')}")
    print(f" SPY Close: ${spy_close:.2f} | Gate Status: {gate_banner}")
    print("=" * 95)

    sp500_data = load_or_download_sp500()
    chart_meta = joblib.load(MODELS_DIR / "chart_pattern_return_meta.joblib")
    short_meta = joblib.load(MODELS_DIR / "short_term_return_meta.joblib")

    chart_cands = []
    short_cands = []
    raw_store = {}

    for t, raw in sorted(sp500_data.items()):
        if len(raw) < 210:
            continue
        # Liquidity filter for clean option spreads: 20d avg volume >= 1M shares & dollar vol >= $50M
        avg_vol20 = float(raw["Volume"].iloc[-20:].mean())
        last_close = float(raw["Close"].iloc[-1])
        if avg_vol20 < 1_000_000 or (avg_vol20 * last_close) < 50_000_000:
            continue

        feat_df = add_base_features(raw, spy_df=spy_raw)
        c = raw["Close"]
        ma20 = float(c.rolling(20).mean().iloc[-1])
        ma60 = float(c.rolling(60).mean().iloc[-1])
        ma120 = float(c.rolling(120).mean().iloc[-1])
        ma_reg = "bull_ma" if (ma20 > ma60 > ma120) else ("bear_ma" if (ma120 > ma60 > ma20) else "neutral_ma")

        atr14 = float(compute_atr(raw, 14).iloc[-1])
        rv20 = float(c.pct_change().rolling(20).std().iloc[-1] * np.sqrt(252.0))
        est_iv = float(np.clip(rv20 * 1.15, 0.15, 1.00)) if np.isfinite(rv20) else 0.30
        low_arr = raw["Low"].to_numpy(dtype=float)
        last_idx = len(raw) - 1

        # 1. Check latest 60-day Chart Pattern (Bullish)
        win = raw.iloc[-CHART_WINDOW:]
        c_feats, c_label = extract_window_features_and_label(
            win["High"].to_numpy(dtype=float),
            win["Low"].to_numpy(dtype=float),
            win["Close"].to_numpy(dtype=float),
            win["Volume"].to_numpy(dtype=float),
        )
        if c_label != "none":
            from config import CHART_PATTERNS
            if CHART_PATTERNS.get(c_label, {}).get("bias", 0) == 1:
                row_dict = {**c_feats, **{k: float(feat_df[k].iloc[-1]) for k in REGIME_FEATURE_COLS if k in feat_df.columns}}
                row_dict["ticker"] = t
                row_dict["date"] = raw.index[-1]
                row_dict["chart_pattern"] = c_label
                row_dict["chart_bias"] = 1
                row_dict["ma_regime"] = ma_reg
                row_dict["close"] = last_close
                row_dict["atr14"] = atr14
                row_dict["est_iv"] = est_iv
                sl_px = compute_structural_sl(c_label, "chart_long", last_close, atr14, low_arr, last_idx)
                row_dict["sl_px"] = sl_px
                row_dict["risk_pct"] = (last_close - sl_px) / last_close * 100.0
                row_dict["runner_1_5r"] = last_close + 1.5 * (last_close - sl_px)
                chart_cands.append(row_dict)
                raw_store[t] = raw

        # 2. Check latest Short-Term Candlestick Pattern (Bullish)
        s_df = detect_short_term_patterns(feat_df)
        if int(s_df["short_bias"].iloc[-1]) == 1:
            s_row = s_df.iloc[-1].to_dict()
            s_row["ticker"] = t
            s_row["date"] = raw.index[-1]
            s_row["ma_regime"] = ma_reg
            s_row["close"] = last_close
            s_row["atr14"] = atr14
            s_row["est_iv"] = est_iv
            sl_px = compute_structural_sl(str(s_row["short_pattern"]), "short_long", last_close, atr14, low_arr, last_idx)
            s_row["sl_px"] = sl_px
            s_row["risk_pct"] = (last_close - sl_px) / last_close * 100.0
            s_row["runner_1_5r"] = last_close + 1.0 * (last_close - sl_px)
            short_cands.append(s_row)
            if t not in raw_store:
                raw_store[t] = raw

    def _add_call_plan(df_in: pd.DataFrame) -> pd.DataFrame:
        T0 = target_dte / 365.0
        strikes, opt_pxs = [], []
        for _, r in df_in.iterrows():
            K = strike_for_target_delta(float(r["close"]), T0, RISK_FREE_RATE, float(r["est_iv"]), target_delta)
            # Round strike to nearest $1 (or $5 for >$200 stocks) for realistic option chain readability
            step = 5.0 if r["close"] >= 200 else 1.0
            K_round = round(K / step) * step
            px_opt = bs_call_price(float(r["close"]), K_round, T0, RISK_FREE_RATE, float(r["est_iv"]))
            strikes.append(K_round)
            opt_pxs.append(round(px_opt, 2))
        df_in["Call_Strike"] = strikes
        df_in["Est_Call$"] = opt_pxs
        return df_in

    # Score & rank Chart Longs
    top_chart_df = pd.DataFrame()
    if chart_cands:
        cdf = pd.DataFrame(chart_cands)
        cdf["ml_prob"] = _score_ml_probs(cdf, chart_meta, "chart_pattern", "chart_bias")
        cdf["rank_score"] = cdf["ml_prob"] + 0.15 * cdf["ma_regime"].isin(["neutral_ma", "bear_ma"]).astype(int)
        cdf = cdf.sort_values("rank_score", ascending=False).head(top_n_chart).reset_index(drop=True)
        cdf = _add_call_plan(cdf)
        top_chart_df = cdf

        disp = pd.DataFrame({
            "Rank": np.arange(1, len(cdf) + 1),
            "Ticker": cdf["ticker"],
            "Pattern": cdf["chart_pattern"],
            "MA_Regime": cdf["ma_regime"],
            "ML_WinP": (cdf["ml_prob"] * 100).round(1).astype(str) + "%",
            "Close": cdf["close"].round(2),
            "Close_SL": cdf["sl_px"].round(2),
            "Risk%": (-cdf["risk_pct"]).round(1).astype(str) + "%",
            "Runner(+1.5R)": cdf["runner_1_5r"].round(2),
            f"Call({int(target_delta*100)}Δ,{target_dte}d)": "$" + cdf["Call_Strike"].round(0).astype(int).astype(str) + "C",
            "Est_Call$": cdf["Est_Call$"],
            "Est_IV%": (cdf["est_iv"] * 100).round(0).astype(int).astype(str) + "%",
        })
        print(f"\n=== TOP {len(disp)} MEDIUM/LONG-TERM CHART LONG CANDIDATES (Priority 1 | Trail2.5x_CloseSL 40d) ===")
        print(disp.to_string(index=False))
        csv_out = OUTPUTS_DIR / f"daily_watchlist_{latest_spy_dt.strftime('%Y-%m-%d')}.csv"
        disp.to_csv(csv_out, index=False)
        print(f"Saved watchlist CSV -> {csv_out}")
    else:
        print("\n[INFO] No liquid bullish chart patterns detected today.")

    # Score & rank Short-Term Longs (idle slot fillers)
    if short_cands:
        sdf = pd.DataFrame(short_cands)
        sdf["ml_prob"] = _score_ml_probs(sdf, short_meta, "short_pattern", "short_bias")
        sdf = sdf[sdf["ml_prob"] >= 0.48].sort_values("ml_prob", ascending=False).head(top_n_short).reset_index(drop=True)
        if not sdf.empty:
            sdf = _add_call_plan(sdf)
            s_disp = pd.DataFrame({
                "Rank": np.arange(1, len(sdf) + 1),
                "Ticker": sdf["ticker"],
                "Pattern": sdf["short_pattern"],
                "MA_Regime": sdf["ma_regime"],
                "ML_WinP": (sdf["ml_prob"] * 100).round(1).astype(str) + "%",
                "Close": sdf["close"].round(2),
                "Close_SL": sdf["sl_px"].round(2),
                "Risk%": (-sdf["risk_pct"]).round(1).astype(str) + "%",
                "Runner(+1.0R)": sdf["runner_1_5r"].round(2),
                f"Call({int(target_delta*100)}Δ,{target_dte}d)": "$" + sdf["Call_Strike"].round(0).astype(int).astype(str) + "C",
                "Est_Call$": sdf["Est_Call$"],
            })
            print(f"\n=== TOP {len(s_disp)} SHORT-TERM LONG FILLER CANDIDATES (Priority 2 | Only if Slots Idle) ===")
            print(s_disp.to_string(index=False))

    # Plot Top 6 Chart Long Candidates with MA5/20/60/120 + Ribbons + Outer-Edge Overlays + SL / +1.5R Lines
    if not top_chart_df.empty:
        plot_df = top_chart_df.head(6)
        n = len(plot_df)
        ncols = min(3, n)
        nrows = int(np.ceil(n / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(6.8 * ncols, 4.5 * nrows))
        axes = np.array(axes).reshape(-1)

        for ax, (_, r) in zip(axes, plot_df.iterrows()):
            tk = r["ticker"]
            raw = add_ma_columns(raw_store[tk])
            ext_df = raw.iloc[-(CHART_WINDOW + 40):]
            win_df = raw.iloc[-CHART_WINDOW:]
            x_off = len(ext_df) - len(win_df)

            draw_candlesticks(ax, ext_df)
            if x_off > 0:
                ax.axvline(x_off, color="#9e9e9e", ls=":", lw=1.0, alpha=0.8, zorder=4)
            _draw_chart_overlay(ax, r["chart_pattern"], win_df, x_offset=x_off)

            # Plot structural SL (red dashed) & +1.5R runner trigger (green dashed)
            ax.axhline(float(r["sl_px"]), xmin=0.55, xmax=0.98, color="#d32f2f", ls="--", lw=1.5, zorder=6)
            ax.axhline(float(r["runner_1_5r"]), xmin=0.55, xmax=0.98, color="#2e7d32", ls="--", lw=1.5, zorder=6)
            ax.text(len(ext_df) - 1, float(r["sl_px"]), f" SL ${r['sl_px']:.1f}", color="#d32f2f", fontsize=7.5, fontweight="bold", va="top", ha="right")
            ax.text(len(ext_df) - 1, float(r["runner_1_5r"]), f" +1.5R ${r['runner_1_5r']:.1f}", color="#2e7d32", fontsize=7.5, fontweight="bold", va="bottom", ha="right")

            ax.set_title(
                f"#{int(r.name)+1} {tk} (${r['close']:.1f}) | {r['chart_pattern'].replace('_', ' ').title()} [{r['ma_regime']}]\n"
                f"ML WinP: {r['ml_prob']*100:.1f}% | Rec: ${int(round(r['Call_Strike']))}C ({target_dte}d ~${r['Est_Call$']:.1f})",
                fontsize=9.0,
                fontweight="bold",
            )
            _set_date_xticks(ax, ext_df.index, n_ticks=5, fmt="%y-%m")

        for ax in axes[n:]:
            ax.axis("off")

        fig.suptitle(
            f"Daily S&P 500 Top Candidates ({latest_spy_dt.strftime('%Y-%m-%d')}) | Gate: {gate_banner.split('—')[0].strip()}",
            fontsize=12.5,
            fontweight="bold",
            y=1.03,
        )
        add_ma_figure_legend(fig)
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        out_img = PLOTS_DIR / "daily_top_candidates.png"
        plt.savefig(out_img, dpi=160, bbox_inches="tight")
        plt.close(fig)
        print(f"\nSaved visual chart of Top {n} candidates -> {out_img}")


if __name__ == "__main__":
    refresh_flag = "--refresh" in sys.argv
    run_daily_scan(refresh=refresh_flag)
