"""Dual-Track Hybrid Exit Backtest for Group 1 (SPY Gate) & Group 2 (No Gate).

Combines:
- Track 1: Pattern structural stop-loss (Close-only or Intrabar)
- Track 2: 25-day stagnation rotation (exit if < +1.5R by day 25; if >= +1.5R, move SL to BE and run to 3.0R or 2.5x ATR trail)
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import OUTPUTS_DIR, PLOTS_DIR, TRANSACTION_COST, VAL_END
from backtest_10slot_portfolio import build_spy_gates, load_market_panels
from backtest_rr_exits import compute_structural_sl, prepare_long_maps, run_rr_portfolio

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


@dataclass
class DualPosition:
    ticker: str
    leg: str
    pattern: str
    shares_weight: float
    entry_price: float
    entry_atr: float
    risk_r: float
    sl_price: float
    tp_price: float | None
    stagnation_days: int
    runner_threshold_r: float
    max_runner_days: int
    trail_atr: float | None
    best_price: float
    is_runner: bool = False
    days_held: int = 0


def run_dual_track_portfolio(
    dates: pd.DatetimeIndex,
    panels: dict[str, pd.DataFrame],
    spy_gates: pd.DataFrame,
    c_map: dict,
    s_map: dict,
    use_spy_gate: bool,
    close_only_sl: bool = True,
    stagnation_days_chart: int = 25,
    runner_r: float = 1.5,
    tp_r: float | None = 3.0,
    trail_atr: float | None = None,
    max_slots: int = 10,
    ml_floor_short: float = 0.48,
) -> tuple[pd.Series, dict]:
    full_dates = panels["close"].index
    full_date_to_idx = {d: i for i, d in enumerate(full_dates)}
    low_arrays = {t: panels["low"][t].to_numpy(dtype=float) for t in panels["low"].columns}

    O = panels["open"].reindex(dates)
    H = panels["high"].reindex(dates)
    L = panels["low"].reindex(dates)
    C = panels["close"].reindex(dates)
    A = panels["atr"].reindex(dates)
    gates = spy_gates.reindex(dates).fillna(False)

    positions: dict[str, DualPosition] = {}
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

                # Effective stop-loss (if runner + trail_atr active, trail from prior bar's best_price)
                eff_sl = pos.sl_price
                if pos.is_runner and pos.trail_atr is not None:
                    eff_sl = max(eff_sl, pos.best_price - pos.trail_atr * pos.entry_atr)

                # 1. Check SL
                if close_only_sl:
                    if curr_c <= eff_sl:
                        exit_price = curr_c
                        exit_reason = "sl_trail" if pos.is_runner else "sl_close"
                else:
                    if curr_l <= eff_sl:
                        exit_price = curr_o if curr_o < eff_sl else eff_sl
                        exit_reason = "sl_trail" if pos.is_runner else "sl"

                # 2. Check TP (if fixed R:R cap is set)
                if exit_price is None and pos.tp_price is not None and curr_h >= pos.tp_price:
                    exit_price = curr_o if curr_o > pos.tp_price else pos.tp_price
                    exit_reason = "tp"

                # 3. Check Runner promotion (strictly causal: effective next bar)
                if exit_price is None and (not pos.is_runner):
                    if curr_c >= pos.entry_price + pos.runner_threshold_r * pos.risk_r:
                        pos.is_runner = True
                        pos.sl_price = max(pos.sl_price, pos.entry_price)  # lock breakeven

                # 4. Stagnation Rotation Exit: if held >= stagnation_days and NOT yet a runner -> rotate slot!
                if exit_price is None and pos.days_held >= pos.stagnation_days and (not pos.is_runner):
                    exit_price = curr_c
                    exit_reason = "stagnation"

                # 5. Max runner safety cap
                if exit_price is None and pos.days_held >= pos.max_runner_days:
                    exit_price = curr_c
                    exit_reason = "max_runner"

                # Update best_price after today's checks (for tomorrow's trailing stop)
                pos.best_price = max(pos.best_price, curr_h)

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
                tp_p = (px + tp_r * risk_r) if tp_r is not None else None
                stag_d = stagnation_days_chart if leg == "chart_long" else 7
                run_r = runner_r if leg == "chart_long" else 1.0
                max_d = 60 if leg == "chart_long" else 20
                positions[tk] = DualPosition(
                    ticker=tk,
                    leg=leg,
                    pattern=pat,
                    shares_weight=slot_w,
                    entry_price=px,
                    entry_atr=atr,
                    risk_r=risk_r,
                    sl_price=sl_p,
                    tp_price=tp_p,
                    stagnation_days=stag_d,
                    runner_threshold_r=run_r,
                    max_runner_days=max_d,
                    trail_atr=trail_atr,
                    best_price=px,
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
        reasons = tdf["reason"].value_counts().to_dict()
    else:
        avg_win = avg_loss = realized_rr = pf = wr = avg_days = 0.0
        reasons = {}

    return eq_s, {
        "trades": int(len(tdf)),
        "win_rate": round(wr, 2),
        "realized_rr": round(realized_rr, 2),
        "avg_hold_days": round(avg_days, 1),
        "pf": round(pf, 3),
        "ann_ret_pct": round(ann_ret * 100.0, 2),
        "sharpe": round(sharpe, 3),
        "max_dd_pct": round(max_dd * 100.0, 2),
        "calmar": round(calmar, 3),
        "final_equity": round(float(eq_s.iloc[-1]), 4),
        "reasons": reasons,
    }


def main() -> None:
    spy_gates = build_spy_gates()
    panels = load_market_panels()
    c_map, s_map = prepare_long_maps()

    all_dates = spy_gates.index[200:]
    test_dates = all_dates[all_dates > pd.Timestamp(VAL_END)]

    all_results = {}
    plot_eqs = {"Test_2024_2026": {}, "Full_2016_2026": {}}

    for grp_name, use_gate in [("Group1_SPYGate", True), ("Group2_NoGate", False)]:
        all_results[grp_name] = {}
        for period_name, d_idx in [("Test_2024_2026", test_dates), ("Full_2016_2026", all_dates)]:
            rows = []
            eq_dict = {}
            res_dict = {}

            # 1. Baseline Time Exit
            eq_t, st_t = run_rr_portfolio(d_idx, panels, spy_gates, c_map, s_map, use_spy_gate=use_gate, mode="time")
            # 2. Pure R:R 1:3.0 (Close SL)
            eq_r, st_r = run_rr_portfolio(d_idx, panels, spy_gates, c_map, s_map, use_spy_gate=use_gate, mode="rr", rr_ratio=3.0, close_only_sl=True)
            # 3. Dual-Track A1: 25d Stagnation + 3.0R TP (Close SL)
            eq_d1, st_d1 = run_dual_track_portfolio(d_idx, panels, spy_gates, c_map, s_map, use_spy_gate=use_gate, close_only_sl=True, stagnation_days_chart=25, runner_r=1.5, tp_r=3.0, trail_atr=None)
            # 4. Dual-Track A2: 25d Stagnation + 3.0R TP (Intrabar SL)
            eq_d2, st_d2 = run_dual_track_portfolio(d_idx, panels, spy_gates, c_map, s_map, use_spy_gate=use_gate, close_only_sl=False, stagnation_days_chart=25, runner_r=1.5, tp_r=3.0, trail_atr=None)
            # 5. Dual-Track B1: 25d Stagnation + Uncapped 2.5x ATR Trail (Close SL)
            eq_d3, st_d3 = run_dual_track_portfolio(d_idx, panels, spy_gates, c_map, s_map, use_spy_gate=use_gate, close_only_sl=True, stagnation_days_chart=25, runner_r=1.5, tp_r=None, trail_atr=2.5)
            # 6. Dual-Track B2: 20d Stagnation + Uncapped 2.5x ATR Trail (Close SL)
            eq_d4, st_d4 = run_dual_track_portfolio(d_idx, panels, spy_gates, c_map, s_map, use_spy_gate=use_gate, close_only_sl=True, stagnation_days_chart=20, runner_r=1.0, tp_r=None, trail_atr=2.5)

            pack = [
                ("Time_Base (20d/5d)", eq_t, st_t),
                ("Pure_RR_1:3 (Close_SL)", eq_r, st_r),
                ("Dual_25d_3R (Close_SL)", eq_d1, st_d1),
                ("Dual_25d_3R (Intrabar)", eq_d2, st_d2),
                ("Dual_25d_Trail (Close_SL)", eq_d3, st_d3),
                ("Dual_20d_Trail (Close_SL)", eq_d4, st_d4),
            ]
            for name, eq, st in pack:
                eq_dict[name] = eq
                res_dict[name] = st
                rows.append({
                    "Variant": name,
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
            plot_eqs[period_name][grp_name] = pd.DataFrame(eq_dict)

    # Plot 2x2: Top row Test 2024-2026 (Grp1, Grp2); Bottom row Full 2016-2026 (Grp1, Grp2)
    fig, axes = plt.subplots(2, 2, figsize=(17, 10.5))
    for r_i, (period_name, d_idx) in enumerate([("Test_2024_2026", test_dates), ("Full_2016_2026", all_dates)]):
        spy_c = spy_gates.loc[d_idx, "spy_close"]
        spy_eq = spy_c / spy_c.iloc[0]
        for c_i, grp_name in enumerate(["Group1_SPYGate", "Group2_NoGate"]):
            ax = axes[r_i, c_i]
            eq_df = plot_eqs[period_name][grp_name]
            res = all_results[grp_name][period_name]
            specs = [
                ("Time_Base (20d/5d)", "#757575", "--", 1.8),
                ("Pure_RR_1:3 (Close_SL)", "#b0bec5", ":", 1.7),
                ("Dual_25d_3R (Close_SL)", "#1e88e5", "-", 2.1),
                ("Dual_25d_Trail (Close_SL)", "#2e7d32", "-", 2.3),
                ("Dual_20d_Trail (Close_SL)", "#8e24aa", "-", 2.1),
            ]
            for k, col, ls, lw in specs:
                st = res[k]
                ax.plot(eq_df.index, eq_df[k], color=col, ls=ls, lw=lw,
                        label=f"{k} (Ann {st['ann_ret_pct']:+.1f}%, Shp {st['sharpe']:.2f}, DD {st['max_dd_pct']:.1f}%)")
            ax.plot(spy_eq.index, spy_eq, color="#212121", ls="-.", lw=1.4, label="SPY Buy & Hold")
            ax.set_title(f"{grp_name} — {period_name}", fontsize=10.5, fontweight="bold")
            ax.set_ylabel("Growth of $1.00")
            ax.grid(True, alpha=0.3)
            ax.legend(loc="upper left", fontsize=7.5, frameon=True)
            ax.tick_params(axis="x", rotation=20)

    plt.tight_layout()
    out_img = PLOTS_DIR / "dual_track_exit_comparison.png"
    plt.savefig(out_img, dpi=160, bbox_inches="tight")
    plt.close(fig)
    (OUTPUTS_DIR / "dual_track_exit_results.json").write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    logger.info(f"Saved dual-track plot -> {out_img}")


if __name__ == "__main__":
    main()
