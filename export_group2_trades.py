"""Export full trade-by-trade audit log and breakdown for Group 2 (2_LongOnly_10Slot_NoGate, 2024-2026)."""

from __future__ import annotations

import pandas as pd
import numpy as np

from config import CHART_HORIZON, OUTPUTS_DIR, PROCESSED_DIR, SHORT_HORIZON, TRANSACTION_COST, VAL_END
from analyze_ma_alignment_combos import build_ma_regime_table, _score_ml_probs
from backtest_10slot_portfolio import build_spy_gates, load_market_panels
import joblib
from config import MODELS_DIR


def export_group2_log() -> None:
    spy_gates = build_spy_gates()
    panels = load_market_panels()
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

    all_dates = spy_gates.index[200:]
    dates = all_dates[all_dates > pd.Timestamp(VAL_END)]
    C = panels["close"].reindex(dates)

    positions: dict[str, dict] = {}
    closed = []
    max_slots = 10
    ml_floor_short = 0.48

    for i, dt in enumerate(dates):
        # Update holding days & close expired positions at day i close
        to_close = []
        if i > 0:
            for tk, p in positions.items():
                p["days_left"] -= 1
                if p["days_left"] <= 0:
                    exit_px = float(C.at[dt, tk])
                    net_ret = (exit_px / p["entry_price"] - 1.0) - TRANSACTION_COST
                    closed.append({
                        "Ticker": tk,
                        "Leg": p["leg"],
                        "Pattern": p["pattern"],
                        "MA_Regime": p["ma_regime"],
                        "ML_Prob": round(p["ml_prob"], 3),
                        "Entry_Date": p["entry_date"].strftime("%Y-%m-%d"),
                        "Exit_Date": dt.strftime("%Y-%m-%d"),
                        "Hold_Days": p["hold_days"],
                        "Entry_Px": round(p["entry_price"], 2),
                        "Exit_Px": round(exit_px, 2),
                        "Net_Ret%": round(net_ret * 100.0, 2),
                    })
                    to_close.append(tk)
            for tk in to_close:
                del positions[tk]

        # Open new positions (Priority 1: chart_long, Priority 2: short_long)
        if dt in c_map:
            for row in c_map[dt]:
                if len(positions) >= max_slots:
                    break
                tk = row["ticker"]
                if tk in positions:
                    continue
                px = float(C.at[dt, tk])
                if not np.isfinite(px) or px <= 0:
                    continue
                positions[tk] = {
                    "leg": "chart_long",
                    "pattern": row["chart_pattern"],
                    "ma_regime": row["ma_regime"],
                    "ml_prob": float(row["ml_prob"]),
                    "entry_date": dt,
                    "entry_price": px,
                    "hold_days": CHART_HORIZON,
                    "days_left": CHART_HORIZON,
                }

        if len(positions) < max_slots and dt in s_map:
            for row in s_map[dt]:
                if len(positions) >= max_slots:
                    break
                tk = row["ticker"]
                if tk in positions or float(row["ml_prob"]) < ml_floor_short:
                    continue
                px = float(C.at[dt, tk])
                if not np.isfinite(px) or px <= 0:
                    continue
                positions[tk] = {
                    "leg": "short_long",
                    "pattern": row["short_pattern"],
                    "ma_regime": row["ma_regime"],
                    "ml_prob": float(row["ml_prob"]),
                    "entry_date": dt,
                    "entry_price": px,
                    "hold_days": SHORT_HORIZON,
                    "days_left": SHORT_HORIZON,
                }

    df_closed = pd.DataFrame(closed)
    csv_path = OUTPUTS_DIR / "group2_trades_2024_2026.csv"
    df_closed.to_csv(csv_path, index=False)

    print(f"Exported {len(df_closed)} closed trades -> {csv_path}\n")

    print("=== 1. Top 15 Most Traded Stocks in Group 2 (2024-2026) ===")
    by_stock = (
        df_closed.groupby("Ticker")
        .agg(
            Trades=("Net_Ret%", "count"),
            Win_Rate=("Net_Ret%", lambda s: round(float(np.mean(s > 0)) * 100, 1)),
            Mean_Ret=("Net_Ret%", lambda s: round(float(np.mean(s)), 2)),
            Sum_Ret=("Net_Ret%", lambda s: round(float(np.sum(s)), 1)),
        )
        .sort_values("Sum_Ret", ascending=False)
    )
    print(by_stock.head(15).to_string())

    print("\n=== 2. Breakdown by Pattern (Top 12) ===")
    by_pat = (
        df_closed.groupby(["Leg", "Pattern"])
        .agg(
            Trades=("Net_Ret%", "count"),
            Win_Rate=("Net_Ret%", lambda s: round(float(np.mean(s > 0)) * 100, 1)),
            Mean_Ret=("Net_Ret%", lambda s: round(float(np.mean(s)), 2)),
            Sum_Ret=("Net_Ret%", lambda s: round(float(np.sum(s)), 1)),
        )
        .sort_values("Trades", ascending=False)
    )
    print(by_pat.head(12).to_string())

    print("\n=== 3. Top 5 Best & Top 5 Worst Closed Trades ===")
    print("Best 5:")
    print(df_closed.sort_values("Net_Ret%", ascending=False).head(5).to_string(index=False))
    print("\nWorst 5:")
    print(df_closed.sort_values("Net_Ret%", ascending=True).head(5).to_string(index=False))

    print("\n=== 4. Currently Held 10 Slots on Final Date (2026-11-25) ===")
    last_dt = dates[-1]
    open_rows = []
    for tk, p in positions.items():
        curr_px = float(C.at[last_dt, tk])
        unrl = (curr_px / p["entry_price"] - 1.0) * 100.0
        open_rows.append({
            "Ticker": tk,
            "Leg": p["leg"],
            "Pattern": p["pattern"],
            "MA_Regime": p["ma_regime"],
            "Entry_Date": p["entry_date"].strftime("%Y-%m-%d"),
            "Days_Left": p["days_left"],
            "Entry_Px": round(p["entry_price"], 2),
            "Curr_Px": round(curr_px, 2),
            "Unrealized%": round(unrl, 2),
        })
    print(pd.DataFrame(open_rows).to_string(index=False))


if __name__ == "__main__":
    export_group2_log()
