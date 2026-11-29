"""Sensitivity sweep of stagnation holding days [10, 15, 20, 25, 30, 40] for Group 2 (3R vs Trail)."""

from __future__ import annotations

import json
import logging
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import OUTPUTS_DIR, PLOTS_DIR, VAL_END
from backtest_10slot_portfolio import build_spy_gates, load_market_panels
from backtest_rr_exits import prepare_long_maps
from backtest_dual_track_exit import run_dual_track_portfolio

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    spy_gates = build_spy_gates()
    panels = load_market_panels()
    c_map, s_map = prepare_long_maps()

    all_dates = spy_gates.index[200:]
    test_dates = all_dates[all_dates > pd.Timestamp(VAL_END)]

    horizons = [10, 15, 20, 25, 30, 40]
    modes = [
        ("3R_CloseSL", dict(close_only_sl=True, tp_r=3.0, trail_atr=None)),
        ("3R_IntrabarSL", dict(close_only_sl=False, tp_r=3.0, trail_atr=None)),
        ("Trail2.5x_CloseSL", dict(close_only_sl=True, tp_r=None, trail_atr=2.5)),
    ]

    results = {"Test_2024_2026": {}, "Full_2016_2026": {}}

    for period_name, d_idx in [("Test_2024_2026", test_dates), ("Full_2016_2026", all_dates)]:
        rows = []
        for mname, mkw in modes:
            results[period_name][mname] = {}
            for h in horizons:
                _, st = run_dual_track_portfolio(
                    d_idx, panels, spy_gates, c_map, s_map,
                    use_spy_gate=False,
                    stagnation_days_chart=h,
                    runner_r=1.5,
                    **mkw,
                )
                results[period_name][mname][str(h)] = st
                rows.append({
                    "Mode": mname,
                    "Stag_Days": h,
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
        print(f"\n=== Group 2 Horizon Sweep: {period_name} ===")
        print(pd.DataFrame(rows).to_string(index=False))

    # Plot 2x3 sensitivity grid: Top = Test 2024-2026, Bottom = Full 2016-2026
    # Columns: AnnRet%, Sharpe, Calmar (or MaxDD%)
    fig, axes = plt.subplots(2, 3, figsize=(17.5, 9.2))
    mode_styles = [
        ("3R_CloseSL", "#1e88e5", "o", "-"),
        ("3R_IntrabarSL", "#e53935", "s", "--"),
        ("Trail2.5x_CloseSL", "#2e7d32", "^", "-"),
    ]

    for r_i, period_name in enumerate(["Test_2024_2026", "Full_2016_2026"]):
        for c_i, (metric_key, ylabel, title_suffix) in enumerate([
            ("ann_ret_pct", "Annualized Return (%)", "Annualized Return"),
            ("sharpe", "Sharpe Ratio", "Sharpe Ratio"),
            ("max_dd_pct", "Max Drawdown (%)", "Max Drawdown (Higher = Less DD)"),
        ]):
            ax = axes[r_i, c_i]
            for mname, col, mk, ls in mode_styles:
                ys = [results[period_name][mname][str(h)][metric_key] for h in horizons]
                ax.plot(horizons, ys, color=col, marker=mk, ls=ls, lw=2.1, markersize=6.5, label=mname)
            ax.set_xticks(horizons)
            ax.set_xlabel("Stagnation Exit Days (Chart Long)")
            ax.set_ylabel(ylabel)
            ax.set_title(f"{period_name} — {title_suffix}", fontsize=10.5, fontweight="bold")
            ax.grid(True, alpha=0.3)
            if c_i == 0:
                ax.legend(loc="best", fontsize=8.5, frameon=True)

    fig.suptitle("Group 2 (10-Slot No Gate): Holding-Period Sensitivity Sweep (10–40 Days | 3R vs Trail)", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    out_img = PLOTS_DIR / "group2_horizon_sweep.png"
    plt.savefig(out_img, dpi=160, bbox_inches="tight")
    plt.close(fig)
    (OUTPUTS_DIR / "group2_horizon_sweep.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    logger.info(f"Saved sweep chart -> {out_img}")


if __name__ == "__main__":
    main()
