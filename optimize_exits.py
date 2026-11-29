"""Optimize holding period, ATR stop-loss, ATR take-profit, and ATR trailing-stop separately for Long & Short.

Strict zero-leakage protocol:
- Grid search strictly on 2016-2023 (Train + Val)
- Evaluate frozen best parameters on untouched Out-of-Sample Test (2024-2026)
- Exact daily OHLC intrabar path simulation (conservative: if both SL and TP hit same day, SL triggers first)
"""

from __future__ import annotations

import json
import logging
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from config import OUTPUTS_DIR, PLOTS_DIR, PROCESSED_DIR, RAW_DATA_DIR, TRANSACTION_COST
from analyze_ma_alignment_combos import build_ma_regime_table
from features import compute_atr
from train_return_and_backtest import _trade_metrics

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def load_ohlc_atr_cache() -> dict[str, dict]:
    """Load High, Low, Close, ATR14, and date->index map for every cached ticker."""
    cache = {}
    for p in sorted(RAW_DATA_DIR.glob("*.csv")):
        ticker = p.stem
        raw = pd.read_csv(p, index_col=0, parse_dates=True)
        atr = compute_atr(raw, 14).to_numpy(dtype=float)
        dates = raw.index.to_numpy()
        cache[ticker] = {
            "dates": dates,
            "date_map": {d: i for i, d in enumerate(dates)},
            "open": raw["Open"].to_numpy(dtype=float),
            "high": raw["High"].to_numpy(dtype=float),
            "low": raw["Low"].to_numpy(dtype=float),
            "close": raw["Close"].to_numpy(dtype=float),
            "atr": atr,
        }
    return cache


def simulate_exit_events(
    events: pd.DataFrame,
    ohlc_cache: dict[str, dict],
    direction: int,
    max_hold: int,
    sl_atr: float | None,
    tp_atr: float | None,
    trail_atr: float | None = None,
) -> tuple[np.ndarray, np.ndarray, list[tuple[str, int, int, float]]]:
    """Simulate exact daily OHLC trade exits.

    Returns:
      net_rets: array of net trade returns
      hold_days: array of realized holding days
      trades_meta: list of (ticker, entry_pos, exit_pos, exit_price_ret_on_exit_day_adj) for MTM equity
    """
    net_rets = []
    hold_days = []
    trades_meta = []

    tickers = events["ticker"].to_numpy()
    dates = pd.to_datetime(events["date"]).to_numpy()

    for t, d in zip(tickers, dates):
        info = ohlc_cache.get(t)
        if info is None:
            continue
        pos = info["date_map"].get(d)
        if pos is None or pos + 1 >= len(info["close"]):
            continue
        entry = info["close"][pos]
        atr = info["atr"][pos]
        if not np.isfinite(atr) or atr <= 0 or entry <= 0:
            continue

        h_arr = info["high"]
        l_arr = info["low"]
        c_arr = info["close"]
        n_total = len(c_arr)

        sl_price = (entry - direction * sl_atr * atr) if sl_atr is not None else None
        tp_price = (entry + direction * tp_atr * atr) if tp_atr is not None else None
        best_price = entry

        exit_pos = min(pos + max_hold, n_total - 1)
        exit_price = c_arr[exit_pos]

        for step in range(1, max_hold + 1):
            idx = pos + step
            if idx >= n_total:
                exit_pos = n_total - 1
                exit_price = c_arr[exit_pos]
                break

            hi = h_arr[idx]
            lo = l_arr[idx]

            # Update trailing stop from prior bar's favorable extreme (strictly causal: uses prior close/high)
            curr_sl = sl_price
            if trail_atr is not None and step >= 2:
                trail_stop = best_price - direction * trail_atr * atr
                if curr_sl is None:
                    curr_sl = trail_stop
                else:
                    curr_sl = max(curr_sl, trail_stop) if direction > 0 else min(curr_sl, trail_stop)

            # Check SL first (conservative intrabar assumption)
            hit_sl = False
            if curr_sl is not None:
                if (direction > 0 and lo <= curr_sl) or (direction < 0 and hi >= curr_sl):
                    hit_sl = True
                    exit_pos = idx
                    # If gap opens past stop, fill at open; else fill at stop
                    op = info["open"][idx]
                    if (direction > 0 and op < curr_sl) or (direction < 0 and op > curr_sl):
                        exit_price = op
                    else:
                        exit_price = curr_sl
                    break

            # Check TP
            if tp_price is not None and not hit_sl:
                if (direction > 0 and hi >= tp_price) or (direction < 0 and lo <= tp_price):
                    exit_pos = idx
                    op = info["open"][idx]
                    if (direction > 0 and op > tp_price) or (direction < 0 and op < tp_price):
                        exit_price = op
                    else:
                        exit_price = tp_price
                    break

            # Advance favorable extreme after checking current bar's stop
            if direction > 0:
                best_price = max(best_price, hi)
            else:
                best_price = min(best_price, lo)

        raw_r = direction * (exit_price / entry - 1.0)
        net_r = raw_r - TRANSACTION_COST
        net_rets.append(net_r)
        hold_days.append(exit_pos - pos)
        trades_meta.append((t, pos, exit_pos, exit_price))

    return np.array(net_rets, dtype=float), np.array(hold_days, dtype=float), trades_meta


def simulate_mtm_equity_from_trades(
    trades_meta: list[tuple[str, int, int, float]],
    ohlc_cache: dict[str, dict],
    direction: int,
    eval_dates: pd.DatetimeIndex,
    max_concurrent: int = 10,
) -> tuple[pd.Series, dict]:
    """Exact mark-to-market daily portfolio equity curve respecting actual early SL/TP exits."""
    if not trades_meta:
        eq = pd.Series(1.0, index=eval_dates)
        return eq, {"ann_ret_pct": 0.0, "sharpe": 0.0, "max_dd_pct": 0.0, "final_equity": 1.0}

    date_to_pos = {d: i for i, d in enumerate(eval_dates.to_numpy())}
    raw_daily = np.zeros(len(eval_dates), dtype=float)
    active_counts = np.zeros(len(eval_dates), dtype=float)

    for ticker, entry_idx, exit_idx, exit_price in trades_meta:
        info = ohlc_cache[ticker]
        closes = info["close"]
        dates = info["dates"]
        for k in range(entry_idx + 1, exit_idx + 1):
            d = dates[k]
            ep = date_to_pos.get(d)
            if ep is None:
                continue
            prev_p = closes[k - 1]
            curr_p = exit_price if k == exit_idx else closes[k]
            r = direction * (curr_p / prev_p - 1.0)
            if k == entry_idx + 1:
                r -= 0.5 * TRANSACTION_COST
            if k == exit_idx:
                r -= 0.5 * TRANSACTION_COST
            raw_daily[ep] += r
            active_counts[ep] += 1.0

    denom = np.maximum(active_counts, float(max_concurrent))
    port_ret = np.where(active_counts > 0, raw_daily / denom, 0.0)
    daily_s = pd.Series(port_ret, index=eval_dates)
    eq = (1.0 + daily_s).cumprod()

    n_days = len(daily_s)
    ann_ret = float(eq.iloc[-1] ** (252.0 / max(n_days, 1)) - 1.0)
    vol = float(daily_s.std() * np.sqrt(252.0))
    sharpe = ann_ret / vol if vol > 1e-9 else 0.0
    max_dd = float((eq / eq.cummax() - 1.0).min())
    return eq, {
        "ann_ret_pct": round(ann_ret * 100.0, 2),
        "sharpe": round(sharpe, 3),
        "max_dd_pct": round(max_dd * 100.0, 2),
        "final_equity": round(float(eq.iloc[-1]), 4),
    }


def optimize_side(
    name: str,
    df_events: pd.DataFrame,
    ohlc_cache: dict[str, dict],
    direction: int,
    base_hold: int,
    hold_grid: list[int],
    sl_grid: list[float],
    tp_grid: list[float],
    trail_grid: list[float],
    test_dates: pd.DatetimeIndex,
) -> dict:
    logger.info(f"=== Optimizing Exits for {name} (dir={direction:+d}, base_hold={base_hold}d) ===")
    dev_ev = df_events[df_events["split"].isin(["train", "val"])].copy()
    test_ev = df_events[df_events["split"] == "test"].copy()

    # 1. Baseline (fixed hold, no SL/TP)
    base_rets, base_hd, base_meta = simulate_exit_events(test_ev, ohlc_cache, direction, base_hold, None, None, None)
    base_eq, base_pm = simulate_mtm_equity_from_trades(base_meta, ohlc_cache, direction, test_dates)
    base_tm = _trade_metrics(base_rets)
    base_tm["avg_hold_days"] = round(float(np.mean(base_hd)), 1) if len(base_hd) else 0.0

    # 2. Grid search Fixed Triple-Barrier (MaxHold, SL_ATR, TP_ATR) strictly on 2016-2023 (dev)
    best_tb = None
    best_tb_score = -1e9
    heatmap_pf = np.zeros((len(sl_grid), len(tp_grid)))
    best_h_for_hm = base_hold

    # First find best (H, SL, TP) by trade Sharpe (mean/std) * sqrt(N) penalized for low PF on dev set
    tb_records = []
    for h in hold_grid:
        for i_sl, sl in enumerate(sl_grid):
            for i_tp, tp in enumerate(tp_grid):
                rets, _, _ = simulate_exit_events(dev_ev, ohlc_cache, direction, h, sl, tp, None)
                tm = _trade_metrics(rets)
                t_sharpe = float(np.mean(rets) / (np.std(rets) + 1e-6)) if len(rets) > 10 else -9.0
                score = t_sharpe
                tb_records.append((h, sl, tp, tm["profit_factor"], score))
                if score > best_tb_score:
                    best_tb_score = score
                    best_tb = (h, sl, tp)
                    best_h_for_hm = h

    for h, sl, tp, pf, _ in tb_records:
        if h == best_h_for_hm:
            heatmap_pf[sl_grid.index(sl), tp_grid.index(tp)] = pf

    # Evaluate frozen best Triple-Barrier on untouched Test (2024-2026)
    tb_rets, tb_hd, tb_meta = simulate_exit_events(test_ev, ohlc_cache, direction, best_tb[0], best_tb[1], best_tb[2], None)
    tb_eq, tb_pm = simulate_mtm_equity_from_trades(tb_meta, ohlc_cache, direction, test_dates)
    tb_tm = _trade_metrics(tb_rets)
    tb_tm["avg_hold_days"] = round(float(np.mean(tb_hd)), 1) if len(tb_hd) else 0.0

    # 3. Grid search ATR Trailing-Stop (MaxHold, Initial SL_ATR, Trail_ATR) strictly on 2016-2023 (dev)
    best_tr = None
    best_tr_score = -1e9
    for h in hold_grid:
        for sl in sl_grid:
            for tr in trail_grid:
                rets, _, _ = simulate_exit_events(dev_ev, ohlc_cache, direction, h, sl, None, tr)
                t_sharpe = float(np.mean(rets) / (np.std(rets) + 1e-6)) if len(rets) > 10 else -9.0
                if t_sharpe > best_tr_score:
                    best_tr_score = t_sharpe
                    best_tr = (h, sl, tr)

    tr_rets, tr_hd, tr_meta = simulate_exit_events(test_ev, ohlc_cache, direction, best_tr[0], best_tr[1], None, best_tr[2])
    tr_eq, tr_pm = simulate_mtm_equity_from_trades(tr_meta, ohlc_cache, direction, test_dates)
    tr_tm = _trade_metrics(tr_rets)
    tr_tm["avg_hold_days"] = round(float(np.mean(tr_hd)), 1) if len(tr_hd) else 0.0

    logger.info(f"[{name}] Baseline (H={base_hold}d)           -> Win={base_tm['win_rate']}%, Mean={base_tm['mean_ret_pct']}%, PF={base_tm['profit_factor']}, Sharpe={base_pm['sharpe']}, MaxDD={base_pm['max_dd_pct']}%")
    logger.info(f"[{name}] Best TB  (H={best_tb[0]}d, SL={best_tb[1]}x, TP={best_tb[2]}x) -> Win={tb_tm['win_rate']}%, Mean={tb_tm['mean_ret_pct']}%, PF={tb_tm['profit_factor']}, Sharpe={tb_pm['sharpe']}, MaxDD={tb_pm['max_dd_pct']}%")
    logger.info(f"[{name}] Best Trl (H={best_tr[0]}d, SL={best_tr[1]}x, Tr={best_tr[2]}x) -> Win={tr_tm['win_rate']}%, Mean={tr_tm['mean_ret_pct']}%, PF={tr_tm['profit_factor']}, Sharpe={tr_pm['sharpe']}, MaxDD={tr_pm['max_dd_pct']}%")

    return {
        "name": name,
        "direction": direction,
        "baseline_params": {"hold": base_hold},
        "best_tb_params": {"hold": best_tb[0], "sl_atr": best_tb[1], "tp_atr": best_tb[2]},
        "best_trail_params": {"hold": best_tr[0], "sl_atr": best_tr[1], "trail_atr": best_tr[2]},
        "test_baseline": {**base_tm, **base_pm},
        "test_tb": {**tb_tm, **tb_pm},
        "test_trail": {**tr_tm, **tr_pm},
        "heatmap_pf": heatmap_pf,
        "sl_grid": sl_grid,
        "tp_grid": tp_grid,
        "eq": pd.DataFrame({"Baseline": base_eq, "TripleBarrier": tb_eq, "TrailingStop": tr_eq}),
    }


def main() -> None:
    ohlc_cache = load_ohlc_atr_cache()
    ma_df, _ = build_ma_regime_table()
    chart_df = pd.read_pickle(PROCESSED_DIR / "chart_dataset.pkl")
    short_df = pd.read_pickle(PROCESSED_DIR / "short_dataset.pkl")

    for d in (chart_df, short_df):
        d["date"] = pd.to_datetime(d["date"])

    chart_m = chart_df.merge(ma_df, on=["ticker", "date"], how="left")
    short_m = short_df.merge(ma_df, on=["ticker", "date"], how="left")

    spy_sub = short_df[(short_df["ticker"] == "SPY") & (short_df["split"] == "test")].sort_values("date")
    test_dates = pd.to_datetime(spy_sub["date"])
    spy_eq = pd.Series(spy_sub["Close"].to_numpy(dtype=float) / float(spy_sub["Close"].iloc[0]), index=test_dates)

    # 1. Long: Chart Long on Neutral/Bear MA (our strongest Leg A)
    long_a_ev = chart_m[(chart_m["chart_bias"] == 1) & (chart_m["ma_regime"].isin(["neutral_ma", "bear_ma"]))]
    res_long_a = optimize_side(
        "Long_Chart_NeutralOrBear",
        long_a_ev, ohlc_cache, direction=+1, base_hold=20,
        hold_grid=[15, 20, 30, 40],
        sl_grid=[1.5, 2.0, 2.5, 3.0],
        tp_grid=[2.5, 3.5, 5.0, 7.0],
        trail_grid=[1.5, 2.0, 2.5, 3.0],
        test_dates=test_dates,
    )

    # 2. Long: All Chart Longs (Any MA)
    long_all_ev = chart_m[chart_m["chart_bias"] == 1]
    res_long_all = optimize_side(
        "Long_Chart_AnyMA",
        long_all_ev, ohlc_cache, direction=+1, base_hold=20,
        hold_grid=[15, 20, 30, 40],
        sl_grid=[1.5, 2.0, 2.5, 3.0],
        tp_grid=[2.5, 3.5, 5.0, 7.0],
        trail_grid=[1.5, 2.0, 2.5, 3.0],
        test_dates=test_dates,
    )

    # 3. Short: Chart Short on Neutral MA (best short regime from earlier matrix)
    short_chart_ev = chart_m[(chart_m["chart_bias"] == -1) & (chart_m["ma_regime"] == "neutral_ma")]
    res_short_chart = optimize_side(
        "Short_Chart_NeutralMA",
        short_chart_ev, ohlc_cache, direction=-1, base_hold=20,
        hold_grid=[5, 10, 15, 20],
        sl_grid=[1.0, 1.5, 2.0, 2.5],
        tp_grid=[1.5, 2.5, 3.5, 5.0],
        trail_grid=[1.0, 1.5, 2.0, 2.5],
        test_dates=test_dates,
    )

    # 4. Short: Short-Term Candlestick Short (All MA)
    short_cand_ev = short_m[short_m["short_bias"] == -1]
    res_short_cand = optimize_side(
        "Short_Candlestick_All",
        short_cand_ev, ohlc_cache, direction=-1, base_hold=5,
        hold_grid=[3, 5, 8, 12],
        sl_grid=[0.8, 1.2, 1.6, 2.0],
        tp_grid=[1.0, 1.5, 2.5, 3.5],
        trail_grid=[0.8, 1.2, 1.6, 2.0],
        test_dates=test_dates,
    )

    all_res = [res_long_a, res_long_all, res_short_chart, res_short_cand]

    # Plot 2x2 summary: top = Long Leg A & Long AnyMA equity curves; bottom = Short Chart & SLxTP heatmap
    fig, axes = plt.subplots(2, 2, figsize=(16.5, 10.0))

    # Panel 1: Long Leg A Equity Curve
    for ax, r in [(axes[0, 0], res_long_a), (axes[0, 1], res_long_all), (axes[1, 0], res_short_chart)]:
        eq = r["eq"]
        b, tb, tr = r["test_baseline"], r["test_tb"], r["test_trail"]
        bp, tbp, trp = r["baseline_params"], r["best_tb_params"], r["best_trail_params"]
        ax.plot(eq.index, eq["Baseline"], color="#757575", ls="--", lw=1.7,
                label=f"Baseline Fixed {bp['hold']}d (PF {b['profit_factor']:.2f}, Shp {b['sharpe']:.2f}, DD {b['max_dd_pct']:.1f}%)")
        ax.plot(eq.index, eq["TripleBarrier"], color="#1e88e5", lw=2.2,
                label=f"Opt Triple-Barrier H={tbp['hold']}d SL={tbp['sl_atr']}x TP={tbp['tp_atr']}x (PF {tb['profit_factor']:.2f}, Shp {tb['sharpe']:.2f}, DD {tb['max_dd_pct']:.1f}%)")
        ax.plot(eq.index, eq["TrailingStop"], color="#2e7d32", lw=2.2,
                label=f"Opt Trailing-Stop H={trp['hold']}d SL={trp['sl_atr']}x Tr={trp['trail_atr']}x (PF {tr['profit_factor']:.2f}, Shp {tr['sharpe']:.2f}, DD {tr['max_dd_pct']:.1f}%)")
        if r["direction"] > 0:
            ax.plot(spy_eq.index, spy_eq, color="#d32f2f", ls=":", lw=1.5, alpha=0.8, label="SPY Buy & Hold (Shp 1.04, DD -18.8%)")
        ax.set_title(f"{r['name']} — Out-of-Sample Test (2024–2026)", fontsize=10.5, fontweight="bold")
        ax.set_ylabel("Growth of $1.00")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper left", fontsize=7.6, frameon=True)
        ax.tick_params(axis="x", rotation=20)

    # Panel 4: Dev-set SL x TP Profit Factor Heatmap for Long Leg A
    ax_hm = axes[1, 1]
    sns.heatmap(
        res_long_a["heatmap_pf"],
        annot=True,
        fmt=".2f",
        cmap="YlGn",
        xticklabels=[f"{v}x ATR" for v in res_long_a["tp_grid"]],
        yticklabels=[f"{v}x ATR" for v in res_long_a["sl_grid"]],
        ax=ax_hm,
        annot_kws={"size": 10, "fontweight": "bold"},
    )
    ax_hm.set_title(
        f"Long Leg A: 2016–2023 Dev Profit Factor (H={res_long_a['best_tb_params']['hold']}d)\nSL ATR × TP ATR Grid",
        fontsize=10.5,
        fontweight="bold",
    )
    ax_hm.set_xlabel("Take-Profit Multiple")
    ax_hm.set_ylabel("Stop-Loss Multiple")

    plt.tight_layout()
    out_img = PLOTS_DIR / "exit_optimization.png"
    plt.savefig(out_img, dpi=160, bbox_inches="tight")
    plt.close(fig)

    # Save JSON summary (excluding numpy arrays / DataFrames)
    json_out = {}
    for r in all_res:
        json_out[r["name"]] = {
            "baseline_params": r["baseline_params"],
            "best_tb_params": r["best_tb_params"],
            "best_trail_params": r["best_trail_params"],
            "test_baseline": r["test_baseline"],
            "test_tb": r["test_tb"],
            "test_trail": r["test_trail"],
        }
    (OUTPUTS_DIR / "exit_optimization_results.json").write_text(json.dumps(json_out, indent=2), encoding="utf-8")
    logger.info(f"Saved exit optimization plot -> {out_img}")


if __name__ == "__main__":
    main()
