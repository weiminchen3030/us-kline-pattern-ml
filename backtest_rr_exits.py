"""Structural Pattern Stop-Loss + Risk-Reward (R:R) Take-Profit Backtest for Group 1 & Group 2.

Replaces fixed 20d/5d time exits with pure price-based structural SL & R:R TP:
- Structural SL: pattern-specific support low minus 0.3*ATR (clamped to realistic risk band)
- TP = Entry + RR * (Entry - SL)
- Optional Breakeven stop (move SL to Entry once +1.5R reached) & Close-Only SL (anti-wick-hunt)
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
    SHORT_HORIZON,
    TRANSACTION_COST,
    VAL_END,
)
from analyze_ma_alignment_combos import build_ma_regime_table, _score_ml_probs
from backtest_10slot_portfolio import build_spy_gates, load_market_panels

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


@dataclass
class RRPosition:
    ticker: str
    leg: str
    pattern: str
    shares_weight: float
    entry_price: float
    risk_r: float
    sl_price: float
    tp_price: float
    be_trigger_price: float | None
    be_moved: bool = False
    days_held: int = 0
    max_safety_days: int = 180


def compute_structural_sl(
    pattern: str,
    leg: str,
    entry_px: float,
    atr: float,
    low_series: np.ndarray,
    idx: int,
) -> float:
    """Compute strictly causal pattern-specific structural stop-loss price."""
    if leg == "short_long":
        lookback = 3
        min_r_pct, max_r_pct = 0.025, 0.08
    else:
        if pattern == "cup_and_handle":
            lookback = 12  # handle low
        elif pattern == "bull_flag":
            lookback = 18  # flag channel low
        elif pattern in ("ascending_triangle", "falling_wedge", "ascending_channel"):
            lookback = 15  # recent higher low / support
        else:
            # double_bottom, triple_bottom, inverse_head_and_shoulders, rounding_bottom
            lookback = 25  # rightmost trough / recent base low
        min_r_pct, max_r_pct = 0.04, 0.15

    start = max(0, idx - lookback + 1)
    swing_low = float(np.nanmin(low_series[start : idx + 1]))
    raw_sl = swing_low - 0.3 * atr
    raw_risk_pct = (entry_px - raw_sl) / entry_px
    clamped_risk_pct = float(np.clip(raw_risk_pct, min_r_pct, max_r_pct))
    return entry_px * (1.0 - clamped_risk_pct)


def prepare_long_maps() -> tuple[dict, dict]:
    ma_df, _ = build_ma_regime_table()
    short_df = pd.read_pickle(PROCESSED_DIR / "short_dataset.pkl")
    chart_df = pd.read_pickle(PROCESSED_DIR / "chart_dataset.pkl")
    short_meta = joblib.load(MODELS_DIR / "short_term_return_meta.joblib")
    chart_meta = joblib.load(MODELS_DIR / "chart_pattern_return_meta.joblib")

    for d in (short_df, chart_df):
        d["date"] = pd.to_datetime(d["date"])

    short_m = short_df.merge(ma_df, on=["ticker", "date"], how="left")
    chart_m = chart_df.merge(ma_df, on=["ticker", "date"], how="left")

    c_dir = chart_m[(~chart_m["ticker"].isin(["SPY", "QQQ"])) & (chart_m["chart_bias"] == 1)].copy()
    c_dir["ml_prob"] = _score_ml_probs(c_dir, chart_meta, "chart_pattern", "chart_bias")
    c_dir["is_rev_ma"] = c_dir["ma_regime"].isin(["neutral_ma", "bear_ma"]).astype(int)
    c_dir["rank_score"] = c_dir["ml_prob"] + 0.15 * c_dir["is_rev_ma"]

    s_dir = short_m[(~short_m["ticker"].isin(["SPY", "QQQ"])) & (short_m["short_bias"] == 1)].copy()
    s_dir["ml_prob"] = _score_ml_probs(s_dir, short_meta, "short_pattern", "short_bias")

    c_map = {
        pd.Timestamp(dt): grp.sort_values("rank_score", ascending=False)[
            ["ticker", "chart_pattern", "ma_regime", "ml_prob", "rank_score"]
        ].to_dict("records")
        for dt, grp in c_dir.groupby("date")
    }
    s_map = {
        pd.Timestamp(dt): grp.sort_values("ml_prob", ascending=False)[
            ["ticker", "short_pattern", "ma_regime", "ml_prob"]
        ].to_dict("records")
        for dt, grp in s_dir.groupby("date")
    }
    return c_map, s_map


def run_rr_portfolio(
    dates: pd.DatetimeIndex,
    panels: dict[str, pd.DataFrame],
    spy_gates: pd.DataFrame,
    c_map: dict,
    s_map: dict,
    use_spy_gate: bool,
    mode: str,
    rr_ratio: float = 2.0,
    use_breakeven: bool = False,
    close_only_sl: bool = False,
    max_slots: int = 10,
    ml_floor_short: float = 0.48,
) -> tuple[pd.Series, dict]:
    """Run 10-slot Long-Only portfolio with either 'time' baseline or 'rr' structural SL/TP exits."""
    # Align full panel for lookback indexing
    full_dates = panels["close"].index
    full_date_to_idx = {d: i for i, d in enumerate(full_dates)}
    low_arrays = {t: panels["low"][t].to_numpy(dtype=float) for t in panels["low"].columns}

    O = panels["open"].reindex(dates)
    H = panels["high"].reindex(dates)
    L = panels["low"].reindex(dates)
    C = panels["close"].reindex(dates)
    A = panels["atr"].reindex(dates)
    gates = spy_gates.reindex(dates).fillna(False)

    positions: dict[str, RRPosition] = {}
    equity = 1.0
    eq_hist = np.ones(len(dates), dtype=float)
    daily_rets = np.zeros(len(dates), dtype=float)
    slot_counts = np.zeros(len(dates), dtype=float)
    closed_trades: list[dict] = []
    half_cost = 0.5 * TRANSACTION_COST
    slot_w = 1.0 / float(max_slots)

    for i, dt in enumerate(dates):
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

                pos.days_held += 1
                exit_price = None
                exit_reason = None

                if mode == "time":
                    limit = CHART_HORIZON if pos.leg == "chart_long" else SHORT_HORIZON
                    if pos.days_held >= limit:
                        exit_price = curr_c
                        exit_reason = "time"
                else:
                    # Pure Structural SL + R:R TP (no short fixed time limit!)
                    # 1. Check SL
                    if close_only_sl:
                        if curr_c <= pos.sl_price:
                            exit_price = curr_c
                            exit_reason = "sl_close"
                    else:
                        if curr_l <= pos.sl_price:
                            exit_price = curr_o if curr_o < pos.sl_price else pos.sl_price
                            exit_reason = "sl"

                    # 2. Check TP
                    if exit_price is None and curr_h >= pos.tp_price:
                        exit_price = curr_o if curr_o > pos.tp_price else pos.tp_price
                        exit_reason = "tp"

                    # 3. Optional Breakeven move (strictly causal: effective starting NEXT bar)
                    if exit_price is None and use_breakeven and (not pos.be_moved) and pos.be_trigger_price is not None:
                        if curr_h >= pos.be_trigger_price:
                            pos.sl_price = max(pos.sl_price, pos.entry_price)
                            pos.be_moved = True

                    # 4. Safety cap (180d) so dead flat stocks don't freeze a slot forever
                    if exit_price is None and pos.days_held >= pos.max_safety_days:
                        exit_price = curr_c
                        exit_reason = "max_cap"

                if exit_price is not None:
                    r_day = (exit_price / prev_c - 1.0) - half_cost
                    day_pnl += pos.shares_weight * r_day
                    net_r = (exit_price / pos.entry_price - 1.0) - TRANSACTION_COST
                    closed_trades.append({
                        "ticker": tk,
                        "leg": pos.leg,
                        "net_ret": net_r,
                        "days_held": pos.days_held,
                        "reason": exit_reason,
                    })
                    to_close.append(tk)
                else:
                    r_day = curr_c / prev_c - 1.0
                    day_pnl += pos.shares_weight * r_day

            for tk in to_close:
                del positions[tk]

        daily_rets[i] = day_pnl
        equity *= (1.0 + day_pnl)
        eq_hist[i] = equity

        # Open new positions
        spy_s_bear = bool(gates.at[dt, "spy_short_bear"]) if use_spy_gate else False
        spy_c_bear = bool(gates.at[dt, "spy_chart_bear"]) if use_spy_gate else False
        entry_cost = 0.0
        full_i = full_date_to_idx[dt]

        def _try_open(cand_list: list[dict], leg: str, pat_key: str) -> None:
            nonlocal entry_cost
            for row in cand_list:
                if len(positions) >= max_slots:
                    break
                tk = row["ticker"]
                if tk in positions:
                    continue
                if leg == "short_long" and float(row["ml_prob"]) < ml_floor_short:
                    continue
                px = float(C.at[dt, tk])
                atr = float(A.at[dt, tk])
                if not (np.isfinite(px) and np.isfinite(atr) and px > 0 and atr > 0):
                    continue
                pat = row[pat_key]
                sl_p = compute_structural_sl(pat, leg, px, atr, low_arrays[tk], full_i)
                risk_r = max(px - sl_p, px * 0.02)
                tp_p = px + rr_ratio * risk_r
                be_p = (px + 1.5 * risk_r) if use_breakeven else None
                positions[tk] = RRPosition(
                    ticker=tk,
                    leg=leg,
                    pattern=pat,
                    shares_weight=slot_w,
                    entry_price=px,
                    risk_r=risk_r,
                    sl_price=sl_p,
                    tp_price=tp_p,
                    be_trigger_price=be_p,
                )
                entry_cost += slot_w * half_cost

        if not spy_c_bear and dt in c_map:
            _try_open(c_map[dt], "chart_long", "chart_pattern")
        if (not spy_s_bear) and (not spy_c_bear) and len(positions) < max_slots and dt in s_map:
            _try_open(s_map[dt], "short_long", "short_pattern")

        if entry_cost > 0:
            daily_rets[i] -= entry_cost
            equity *= (1.0 - entry_cost)
            eq_hist[i] = equity

        slot_counts[i] = len(positions)

    eq_s = pd.Series(eq_hist, index=dates)
    ann_ret = float(eq_s.iloc[-1] ** (252.0 / len(dates)) - 1.0)
    vol = float(np.std(daily_rets, ddof=1) * np.sqrt(252.0))
    sharpe = ann_ret / vol if vol > 1e-9 else 0.0
    max_dd = float((eq_s / eq_s.cummax() - 1.0).min())
    calmar = ann_ret / abs(max_dd) if abs(max_dd) > 1e-9 else 0.0

    tdf = pd.DataFrame(closed_trades)
    if not tdf.empty:
        rets = tdf["net_ret"].to_numpy(dtype=float)
        wins = rets[rets > 0]
        losses = rets[rets <= 0]
        avg_win = float(np.mean(wins)) * 100.0 if len(wins) else 0.0
        avg_loss = float(abs(np.mean(losses))) * 100.0 if len(losses) else 0.0
        realized_rr = avg_win / avg_loss if avg_loss > 1e-9 else 0.0
        pf = float(np.sum(wins) / (abs(np.sum(losses)) + 1e-9))
        wr = float(np.mean(rets > 0)) * 100.0
        avg_days = float(tdf["days_held"].mean())
    else:
        avg_win = avg_loss = realized_rr = pf = wr = avg_days = 0.0

    return eq_s, {
        "trades": int(len(tdf)),
        "win_rate": round(wr, 2),
        "realized_rr": round(realized_rr, 2),
        "avg_win_pct": round(avg_win, 2),
        "avg_loss_pct": round(-avg_loss, 2),
        "avg_hold_days": round(avg_days, 1),
        "pf": round(pf, 3),
        "avg_slots": round(float(np.mean(slot_counts)), 2),
        "ann_ret_pct": round(ann_ret * 100.0, 2),
        "sharpe": round(sharpe, 3),
        "max_dd_pct": round(max_dd * 100.0, 2),
        "calmar": round(calmar, 3),
        "final_equity": round(float(eq_s.iloc[-1]), 4),
    }


def main() -> None:
    spy_gates = build_spy_gates()
    panels = load_market_panels()
    c_map, s_map = prepare_long_maps()

    all_dates = spy_gates.index[200:]
    test_dates = all_dates[all_dates > pd.Timestamp(VAL_END)]

    variants = [
        ("Time_Base (20d/5d)", dict(mode="time", rr_ratio=2.0)),
        ("RR_1:1.5 (Intrabar)", dict(mode="rr", rr_ratio=1.5)),
        ("RR_1:2.0 (Intrabar)", dict(mode="rr", rr_ratio=2.0)),
        ("RR_1:2.5 (Intrabar)", dict(mode="rr", rr_ratio=2.5)),
        ("RR_1:3.0 (Intrabar)", dict(mode="rr", rr_ratio=3.0)),
        ("RR_1:3.0 + BE@1.5R", dict(mode="rr", rr_ratio=3.0, use_breakeven=True)),
        ("RR_1:2.5 (Close_SL)", dict(mode="rr", rr_ratio=2.5, close_only_sl=True)),
        ("RR_1:3.0 (Close_SL)", dict(mode="rr", rr_ratio=3.0, close_only_sl=True)),
    ]

    all_results = {}
    plot_eqs = {}

    for grp_name, use_gate in [("Group1_SPYGate", True), ("Group2_NoGate", False)]:
        all_results[grp_name] = {}
        for period_name, d_idx in [("Test_2024_2026", test_dates), ("Full_2016_2026", all_dates)]:
            rows = []
            eq_dict = {}
            res_dict = {}
            for vname, kw in variants:
                eq, st = run_rr_portfolio(d_idx, panels, spy_gates, c_map, s_map, use_spy_gate=use_gate, **kw)
                res_dict[vname] = st
                eq_dict[vname] = eq
                rows.append({
                    "Variant": vname,
                    "Trades": st["trades"],
                    "Win%": st["win_rate"],
                    "Real_RR": st["realized_rr"],
                    "AvgHold": st["avg_hold_days"],
                    "PF": st["pf"],
                    "AnnRet%": st["ann_ret_pct"],
                    "Sharpe": st["sharpe"],
                    "MaxDD%": st["max_dd_pct"],
                    "Calmar": st["calmar"],
                })
            print(f"\n=== {grp_name} | {period_name} ===")
            print(pd.DataFrame(rows).to_string(index=False))
            all_results[grp_name][period_name] = res_dict
            if period_name == "Test_2024_2026":
                plot_eqs[grp_name] = pd.DataFrame(eq_dict)

    # Plot 1x2 comparison for Group 1 & Group 2 on Out-of-Sample Test (2024-2026)
    spy_c = spy_gates.loc[test_dates, "spy_close"]
    spy_eq = spy_c / spy_c.iloc[0]

    fig, axes = plt.subplots(1, 2, figsize=(17, 6.0))
    for ax, grp_name, title in [
        (axes[0], "Group1_SPYGate", "Group 1 (10-Slot + SPY Gate) — Structural R:R Exits (Test 2024–2026)"),
        (axes[1], "Group2_NoGate", "Group 2 (10-Slot No Gate) — Structural R:R Exits (Test 2024–2026)"),
    ]:
        eq_df = plot_eqs[grp_name]
        res = all_results[grp_name]["Test_2024_2026"]
        specs = [
            ("Time_Base (20d/5d)", "#757575", "--", 1.8),
            ("RR_1:2.0 (Intrabar)", "#1e88e5", "-", 1.9),
            ("RR_1:3.0 (Intrabar)", "#2e7d32", "-", 2.1),
            ("RR_1:3.0 + BE@1.5R", "#fb8c00", "-.", 1.9),
            ("RR_1:2.5 (Close_SL)", "#8e24aa", "-", 2.1),
            ("RR_1:3.0 (Close_SL)", "#00897b", "-", 2.3),
        ]
        for k, col, ls, lw in specs:
            st = res[k]
            ax.plot(eq_df.index, eq_df[k], color=col, ls=ls, lw=lw,
                    label=f"{k} (Ann {st['ann_ret_pct']:+.1f}%, Shp {st['sharpe']:.2f}, DD {st['max_dd_pct']:.1f}%)")
        ax.plot(spy_eq.index, spy_eq, color="#212121", ls=":", lw=1.5, label="SPY Buy & Hold (Ann +16.8%, Shp 1.04)")
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_ylabel("Growth of $1.00")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper left", fontsize=7.8, frameon=True)
        ax.tick_params(axis="x", rotation=20)

    plt.tight_layout()
    out_img = PLOTS_DIR / "rr_exit_comparison.png"
    plt.savefig(out_img, dpi=160, bbox_inches="tight")
    plt.close(fig)
    (OUTPUTS_DIR / "rr_exit_results.json").write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    logger.info(f"Saved R:R exit comparison plot -> {out_img}")


if __name__ == "__main__":
    main()
