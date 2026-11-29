"""Exact 10-slot equal-weight portfolio simulator with SPY Market-Regime Gating & Conditional Shorting.

Implements:
- 10 equal capital slots (max 10 concurrent positions, no duplicate tickers)
- Priority 1: Medium/Long-Term Bullish Chart Setups (20d hold; Neutral/Bear MA prioritized + ML score ranked)
- Priority 2: Idle slots filled by Short-Term Bullish Candlestick Setups (5d hold; ML score ranked)
- SPY Short-Term Bear Gate (5d): pauses new Short-Term Longs when SPY fires a bearish candlestick pattern
- SPY Chart Bear Gate (10d): pauses new Medium/Long-Term Longs when SPY fires a bearish chart pattern
- Compares:
  1) 10-Slot Long-Only + SPY Gate (No Shorting)
  2) 10-Slot Long-Only (No SPY Gate — ablation)
  3) 10-Slot Long + Conditional Short ONLY when SPY Bear Gate is active (with optimized ATR SL/TP)
  4) 10-Slot Core Neutral/Bear-MA Long + Idle Short-Term Long + SPY Gate (focused Leg A version)
  5) SPY Buy & Hold Benchmark
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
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
    RAW_DATA_DIR,
    SHORT_HORIZON,
    TRAIN_END,
    VAL_END,
    TRANSACTION_COST,
)
from analyze_ma_alignment_combos import build_ma_regime_table, _score_ml_probs
from features import add_base_features, compute_atr
from patterns_chart import scan_chart_patterns_for_df
from patterns_short import detect_short_term_patterns

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


@dataclass
class Position:
    ticker: str
    direction: int          # +1 long, -1 short
    leg: str                # "chart_long", "short_long", "chart_short", "short_short"
    shares_weight: float    # fraction of equity allocated at entry (1/10)
    entry_price: float
    entry_atr: float
    days_left: int
    sl_price: float | None = None
    tp_price: float | None = None
    cum_ret: float = 0.0


def build_spy_gates() -> pd.DataFrame:
    """Compute daily (stride=1) SPY Short-Term Bear Gate (5d) and Chart Bear Gate (10d)."""
    raw = pd.read_csv(RAW_DATA_DIR / "SPY.csv", index_col=0, parse_dates=True)
    feat = add_base_features(raw, spy_df=raw)
    s_df = detect_short_term_patterns(feat)
    c_df = scan_chart_patterns_for_df(feat, ticker="SPY", stride=1, min_history=200)
    c_df["date"] = pd.to_datetime(c_df["date"])
    c_df = c_df.set_index("date")

    idx = raw.index
    short_bear_trig = (s_df["short_bias"].reindex(idx).fillna(0) == -1).to_numpy()
    chart_bear_trig = (c_df["chart_bias"].reindex(idx).fillna(0) == -1).to_numpy()

    short_gate = np.zeros(len(idx), dtype=bool)
    chart_gate = np.zeros(len(idx), dtype=bool)
    rem_s, rem_c = 0, 0
    for i in range(len(idx)):
        if short_bear_trig[i]:
            rem_s = 5
        if chart_bear_trig[i]:
            rem_c = 10
        if rem_s > 0:
            short_gate[i] = True
            rem_s -= 1
        if rem_c > 0:
            chart_gate[i] = True
            rem_c -= 1

    return pd.DataFrame(
        {"spy_short_bear": short_gate, "spy_chart_bear": chart_gate, "spy_close": raw["Close"].to_numpy(dtype=float)},
        index=idx,
    )


def load_market_panels() -> dict[str, pd.DataFrame]:
    """Load Open, High, Low, Close, ATR14 aligned across all 33 tickers."""
    panels = {"open": {}, "high": {}, "low": {}, "close": {}, "atr": {}}
    for p in sorted(RAW_DATA_DIR.glob("*.csv")):
        t = p.stem
        raw = pd.read_csv(p, index_col=0, parse_dates=True)
        panels["open"][t] = raw["Open"]
        panels["high"][t] = raw["High"]
        panels["low"][t] = raw["Low"]
        panels["close"][t] = raw["Close"]
        panels["atr"][t] = compute_atr(raw, 14)
    return {k: pd.DataFrame(v).sort_index() for k, v in panels.items()}


def prepare_daily_signals() -> tuple[dict, dict, dict, dict]:
    """Pre-group daily ranked candidate lists for chart_long, short_long, chart_short, short_short."""
    ma_df, _ = build_ma_regime_table()
    short_df = pd.read_pickle(PROCESSED_DIR / "short_dataset.pkl")
    chart_df = pd.read_pickle(PROCESSED_DIR / "chart_dataset.pkl")
    short_meta = joblib.load(MODELS_DIR / "short_term_return_meta.joblib")
    chart_meta = joblib.load(MODELS_DIR / "chart_pattern_return_meta.joblib")

    for d in (short_df, chart_df):
        d["date"] = pd.to_datetime(d["date"])

    short_m = short_df.merge(ma_df, on=["ticker", "date"], how="left")
    chart_m = chart_df.merge(ma_df, on=["ticker", "date"], how="left")

    # Exclude SPY/QQQ from individual stock trading pool? Keep all 31 individual stocks (exclude SPY/QQQ ETFs for clean stock picking)
    stock_filter_c = ~chart_m["ticker"].isin(["SPY", "QQQ"])
    stock_filter_s = ~short_m["ticker"].isin(["SPY", "QQQ"])

    c_dir = chart_m[stock_filter_c & (chart_m["chart_bias"] != 0)].copy()
    c_dir["ml_prob"] = _score_ml_probs(c_dir, chart_meta, "chart_pattern", "chart_bias")
    # Priority score: Neutral/Bear MA gets +0.15 bonus for longs based on our earlier finding
    c_dir["is_rev_ma"] = c_dir["ma_regime"].isin(["neutral_ma", "bear_ma"]).astype(int)
    c_dir["rank_score"] = c_dir["ml_prob"] + 0.15 * c_dir["is_rev_ma"]

    s_dir = short_m[stock_filter_s & (short_m["short_bias"] != 0)].copy()
    s_dir["ml_prob"] = _score_ml_probs(s_dir, short_meta, "short_pattern", "short_bias")

    def _to_daily_map(sub: pd.DataFrame, score_col: str) -> dict[pd.Timestamp, list[dict]]:
        sub = sub.sort_values(["date", score_col], ascending=[True, False])
        out: dict[pd.Timestamp, list[dict]] = {}
        for dt, grp in sub.groupby("date"):
            out[pd.Timestamp(dt)] = grp[["ticker", "ma_regime", "ml_prob", score_col]].to_dict("records")
        return out

    chart_long_map = _to_daily_map(c_dir[c_dir["chart_bias"] == 1], "rank_score")
    chart_short_map = _to_daily_map(c_dir[c_dir["chart_bias"] == -1], "ml_prob")
    short_long_map = _to_daily_map(s_dir[s_dir["short_bias"] == 1], "ml_prob")
    short_short_map = _to_daily_map(s_dir[s_dir["short_bias"] == -1], "ml_prob")

    return chart_long_map, short_long_map, chart_short_map, short_short_map


def run_10slot_simulation(
    dates: pd.DatetimeIndex,
    panels: dict[str, pd.DataFrame],
    spy_gates: pd.DataFrame,
    chart_long_map: dict,
    short_long_map: dict,
    chart_short_map: dict,
    short_short_map: dict,
    use_spy_gate: bool = True,
    allow_cond_short: bool = False,
    rev_ma_only_chart_long: bool = False,
    max_slots: int = 10,
    max_short_slots: int = 4,
    ml_floor_short_long: float = 0.48,
) -> tuple[pd.Series, dict]:
    """Exact day-by-day 10-slot portfolio simulation."""
    O = panels["open"].reindex(dates)
    H = panels["high"].reindex(dates)
    L = panels["low"].reindex(dates)
    C = panels["close"].reindex(dates)
    A = panels["atr"].reindex(dates)
    gates = spy_gates.reindex(dates).fillna(False)

    positions: dict[str, Position] = {}
    equity = 1.0
    eq_hist = np.ones(len(dates), dtype=float)
    daily_rets = np.zeros(len(dates), dtype=float)
    slot_counts = np.zeros(len(dates), dtype=float)
    long_counts = np.zeros(len(dates), dtype=float)
    short_counts = np.zeros(len(dates), dtype=float)

    closed_trades: list[dict] = []
    half_cost = 0.5 * TRANSACTION_COST

    for i, dt in enumerate(dates):
        # 1. Mark-to-market existing positions over day i and check SL/TP/Time exits
        day_pnl = 0.0
        to_close = []
        if i > 0:
            prev_dt = dates[i - 1]
            for tk, pos in positions.items():
                prev_c = C.at[prev_dt, tk]
                curr_o = O.at[dt, tk]
                curr_h = H.at[dt, tk]
                curr_l = L.at[dt, tk]
                curr_c = C.at[dt, tk]
                if not (np.isfinite(prev_c) and np.isfinite(curr_c) and prev_c > 0):
                    continue

                exit_price = None
                # Check SL first (conservative)
                if pos.sl_price is not None:
                    if (pos.direction > 0 and curr_l <= pos.sl_price) or (pos.direction < 0 and curr_h >= pos.sl_price):
                        exit_price = curr_o if ((pos.direction > 0 and curr_o < pos.sl_price) or (pos.direction < 0 and curr_o > pos.sl_price)) else pos.sl_price
                # Check TP
                if exit_price is None and pos.tp_price is not None:
                    if (pos.direction > 0 and curr_h >= pos.tp_price) or (pos.direction < 0 and curr_l <= pos.tp_price):
                        exit_price = curr_o if ((pos.direction > 0 and curr_o > pos.tp_price) or (pos.direction < 0 and curr_o < pos.tp_price)) else pos.tp_price

                pos.days_left -= 1
                if exit_price is None and pos.days_left <= 0:
                    exit_price = curr_c

                if exit_price is not None:
                    r_day = pos.direction * (exit_price / prev_c - 1.0) - half_cost
                    day_pnl += pos.shares_weight * r_day
                    total_trade_ret = pos.direction * (exit_price / pos.entry_price - 1.0) - TRANSACTION_COST
                    closed_trades.append({"leg": pos.leg, "dir": pos.direction, "net_ret": total_trade_ret})
                    to_close.append(tk)
                else:
                    r_day = pos.direction * (curr_c / prev_c - 1.0)
                    day_pnl += pos.shares_weight * r_day

            for tk in to_close:
                del positions[tk]

        # 2. Record daily equity before end-of-day new entries
        daily_rets[i] = day_pnl
        equity *= (1.0 + day_pnl)
        eq_hist[i] = equity

        # 3. End-of-day new entries into open slots (cost deducted on entry day)
        spy_s_bear = bool(gates.at[dt, "spy_short_bear"]) if use_spy_gate else False
        spy_c_bear = bool(gates.at[dt, "spy_chart_bear"]) if use_spy_gate else False

        entry_cost = 0.0
        slot_w = 1.0 / float(max_slots)

        def _try_open(cand_list: list[dict], direction: int, leg: str, hold_d: int, sl_mult: float | None, tp_mult: float | None, max_add: int) -> None:
            nonlocal entry_cost
            added = 0
            for c_row in cand_list:
                if len(positions) >= max_slots or added >= max_add:
                    break
                tk = c_row["ticker"]
                if tk in positions:
                    continue
                if leg == "chart_long" and rev_ma_only_chart_long and c_row["ma_regime"] == "bull_ma":
                    continue
                if leg == "short_long" and c_row["ml_prob"] < ml_floor_short_long:
                    continue
                px = C.at[dt, tk]
                atr = A.at[dt, tk]
                if not (np.isfinite(px) and np.isfinite(atr) and px > 0 and atr > 0):
                    continue
                sl_p = (px - direction * sl_mult * atr) if sl_mult is not None else None
                tp_p = (px + direction * tp_mult * atr) if tp_mult is not None else None
                positions[tk] = Position(
                    ticker=tk,
                    direction=direction,
                    leg=leg,
                    shares_weight=slot_w,
                    entry_price=float(px),
                    entry_atr=float(atr),
                    days_left=hold_d,
                    sl_price=sl_p,
                    tp_price=tp_p,
                )
                entry_cost += slot_w * half_cost
                added += 1

        # Priority 1: Medium/Long-Term Longs (blocked if SPY Chart Bear Gate is active)
        if not spy_c_bear and dt in chart_long_map:
            _try_open(chart_long_map[dt], +1, "chart_long", CHART_HORIZON, None, None, max_slots)

        # Priority 2: Idle slots -> Short-Term Longs (blocked if SPY Short Bear OR Chart Bear Gate is active)
        if (not spy_s_bear) and (not spy_c_bear) and len(positions) < max_slots and dt in short_long_map:
            _try_open(short_long_map[dt], +1, "short_long", SHORT_HORIZON, None, None, max_slots - len(positions))

        # Optional Conditional Shorting: ONLY when SPY Bear Gates fire (using optimized SL/TP from earlier study)
        if allow_cond_short:
            curr_shorts = sum(1 for p in positions.values() if p.direction < 0)
            rem_short_cap = max(0, max_short_slots - curr_shorts)
            if spy_c_bear and rem_short_cap > 0 and dt in chart_short_map:
                _try_open(chart_short_map[dt], -1, "chart_short", 15, 2.0, 1.5, rem_short_cap)
                curr_shorts = sum(1 for p in positions.values() if p.direction < 0)
                rem_short_cap = max(0, max_short_slots - curr_shorts)
            if spy_s_bear and rem_short_cap > 0 and dt in short_short_map:
                _try_open(short_short_map[dt], -1, "short_short", 5, 1.0, 1.5, rem_short_cap)

        if entry_cost > 0:
            daily_rets[i] -= entry_cost
            equity *= (1.0 - entry_cost)
            eq_hist[i] = equity

        slot_counts[i] = len(positions)
        long_counts[i] = sum(1 for p in positions.values() if p.direction > 0)
        short_counts[i] = sum(1 for p in positions.values() if p.direction < 0)

    eq_s = pd.Series(eq_hist, index=dates)
    n_days = len(dates)
    ann_ret = float(eq_s.iloc[-1] ** (252.0 / max(n_days, 1)) - 1.0)
    vol = float(np.std(daily_rets, ddof=1) * np.sqrt(252.0))
    sharpe = ann_ret / vol if vol > 1e-9 else 0.0
    max_dd = float((eq_s / eq_s.cummax() - 1.0).min())
    calmar = ann_ret / abs(max_dd) if abs(max_dd) > 1e-9 else 0.0

    t_df = pd.DataFrame(closed_trades)
    if not t_df.empty:
        rets = t_df["net_ret"].to_numpy(dtype=float)
        wins = rets[rets > 0]
        losses = rets[rets <= 0]
        pf = float(np.sum(wins) / (abs(np.sum(losses)) + 1e-9))
        win_rate = float(np.mean(rets > 0)) * 100.0
        leg_counts = t_df["leg"].value_counts().to_dict()
        short_wr = float(np.mean(t_df.loc[t_df["dir"] < 0, "net_ret"] > 0) * 100.0) if (t_df["dir"] < 0).any() else 0.0
    else:
        pf, win_rate, leg_counts, short_wr = 0.0, 0.0, {}, 0.0

    stats = {
        "n_trades": int(len(t_df)),
        "win_rate": round(win_rate, 2),
        "short_win_rate": round(short_wr, 2),
        "profit_factor": round(pf, 3),
        "avg_slots": round(float(np.mean(slot_counts)), 2),
        "avg_long_slots": round(float(np.mean(long_counts)), 2),
        "avg_short_slots": round(float(np.mean(short_counts)), 2),
        "ann_ret_pct": round(ann_ret * 100.0, 2),
        "sharpe": round(sharpe, 3),
        "max_dd_pct": round(max_dd * 100.0, 2),
        "calmar": round(calmar, 3),
        "final_equity": round(float(eq_s.iloc[-1]), 4),
        "leg_counts": leg_counts,
    }
    return eq_s, stats


def main() -> None:
    logger.info("Building SPY daily risk-off gates and loading 33-stock panels...")
    spy_gates = build_spy_gates()
    panels = load_market_panels()
    c_long, s_long, c_short, s_short = prepare_daily_signals()

    all_dates = spy_gates.index[200:]  # post-200d warmup (~2015-10 -> 2026-11)
    test_dates = all_dates[all_dates > pd.Timestamp(VAL_END)]

    out_json = {}
    eq_panels = {}

    for label, d_idx in [
        ("Out-of-Sample Test (2024-2026)", test_dates),
        ("Full 10-Year History (2016-2026)", all_dates),
    ]:
        # SPY Buy & Hold
        spy_c = spy_gates.loc[d_idx, "spy_close"]
        spy_eq = spy_c / spy_c.iloc[0]
        spy_r = spy_eq.pct_change().fillna(0.0)
        spy_ann = float(spy_eq.iloc[-1] ** (252.0 / len(d_idx)) - 1.0)
        spy_dd = float((spy_eq / spy_eq.cummax() - 1.0).min())
        spy_stats = {
            "n_trades": 0, "win_rate": 0.0, "profit_factor": 0.0, "avg_slots": 10.0,
            "ann_ret_pct": round(spy_ann * 100.0, 2),
            "sharpe": round(spy_ann / (float(spy_r.std() * np.sqrt(252.0)) + 1e-9), 3),
            "max_dd_pct": round(spy_dd * 100.0, 2),
            "calmar": round(spy_ann / abs(spy_dd), 3),
            "final_equity": round(float(spy_eq.iloc[-1]), 4),
        }

        configs = [
            ("1_LongOnly_10Slot_SPYGate", dict(use_spy_gate=True, allow_cond_short=False, rev_ma_only_chart_long=False)),
            ("2_LongOnly_10Slot_NoGate", dict(use_spy_gate=False, allow_cond_short=False, rev_ma_only_chart_long=False)),
            ("3_LongOnly_RevMA_Core_SPYGate", dict(use_spy_gate=True, allow_cond_short=False, rev_ma_only_chart_long=True)),
            ("4_Long_Plus_CondShort_SPYGate", dict(use_spy_gate=True, allow_cond_short=True, rev_ma_only_chart_long=False)),
            ("5_RevMA_Core_Plus_CondShort", dict(use_spy_gate=True, allow_cond_short=True, rev_ma_only_chart_long=True)),
        ]

        res_map = {"SPY_Buy_And_Hold": spy_stats}
        eq_map = {"SPY_Buy_And_Hold": spy_eq}
        rows = [{
            "Strategy": "SPY_Buy_And_Hold", "Trades": "-", "Win%": "-", "PF": "-",
            "AvgSlots": 10.0, "AnnRet%": spy_stats["ann_ret_pct"],
            "Sharpe": spy_stats["sharpe"], "MaxDD%": spy_stats["max_dd_pct"],
            "Calmar": spy_stats["calmar"], "Final$": spy_stats["final_equity"],
        }]

        for name, kw in configs:
            eq, st = run_10slot_simulation(d_idx, panels, spy_gates, c_long, s_long, c_short, s_short, **kw)
            res_map[name] = st
            eq_map[name] = eq
            rows.append({
                "Strategy": name,
                "Trades": st["n_trades"],
                "Win%": st["win_rate"],
                "PF": st["profit_factor"],
                "AvgSlots": st["avg_slots"],
                "AnnRet%": st["ann_ret_pct"],
                "Sharpe": st["sharpe"],
                "MaxDD%": st["max_dd_pct"],
                "Calmar": st["calmar"],
                "Final$": st["final_equity"],
            })

        print(f"\n=== 10-Slot Portfolio Backtest: {label} ===")
        print(pd.DataFrame(rows).to_string(index=False))
        for name, _ in configs:
            st = res_map[name]
            print(f"  [{name}] legs={st['leg_counts']} | avg_long={st['avg_long_slots']}, avg_short={st['avg_short_slots']}, short_win={st['short_win_rate']}%")

        out_json[label] = res_map
        eq_panels[label] = pd.DataFrame(eq_map)

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(17, 6.0))
    for ax, label in zip(axes, ["Out-of-Sample Test (2024-2026)", "Full 10-Year History (2016-2026)"]):
        eq_df = eq_panels[label]
        res = out_json[label]
        specs = [
            ("SPY_Buy_And_Hold", "#212121", "--", 1.8),
            ("1_LongOnly_10Slot_SPYGate", "#1e88e5", "-", 2.3),
            ("2_LongOnly_10Slot_NoGate", "#90a4ae", ":", 1.8),
            ("3_LongOnly_RevMA_Core_SPYGate", "#2e7d32", "-", 2.4),
            ("4_Long_Plus_CondShort_SPYGate", "#e53935", "-.", 1.9),
            ("5_RevMA_Core_Plus_CondShort", "#8e24aa", "-", 2.0),
        ]
        for k, col, ls, lw in specs:
            st = res[k]
            ax.plot(
                eq_df.index,
                eq_df[k],
                color=col,
                ls=ls,
                lw=lw,
                label=f"{k} (Ann {st['ann_ret_pct']:+.1f}%, Shp {st['sharpe']:.2f}, DD {st['max_dd_pct']:.1f}%)",
            )
        ax.set_title(f"10-Slot Multi-Horizon Portfolio + SPY Gate — {label}", fontsize=11, fontweight="bold")
        ax.set_ylabel("Growth of $1.00")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper left", fontsize=7.6, frameon=True)
        ax.tick_params(axis="x", rotation=20)

    plt.tight_layout()
    out_img = PLOTS_DIR / "portfolio_10slot_backtest.png"
    plt.savefig(out_img, dpi=160, bbox_inches="tight")
    plt.close(fig)
    (OUTPUTS_DIR / "portfolio_10slot_results.json").write_text(json.dumps(out_json, indent=2), encoding="utf-8")
    logger.info(f"Saved 10-slot portfolio plot -> {out_img}")


if __name__ == "__main__":
    main()
