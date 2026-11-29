"""Build processed short-term (10 patterns) and chart (10 patterns) ML datasets."""

from __future__ import annotations

import logging
import pandas as pd

from config import PROCESSED_DIR, TRAIN_END, VAL_END
from data_loader import fetch_all_tickers
from features import add_base_features, REGIME_FEATURE_COLS
from patterns_short import detect_short_term_patterns
from patterns_chart import scan_chart_patterns_for_df

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def build_all_datasets(chart_stride: int = 3) -> tuple[pd.DataFrame, pd.DataFrame]:
    data = fetch_all_tickers()
    spy_df = data.get("SPY")

    short_frames = []
    chart_frames = []

    for ticker, raw_df in data.items():
        feat_df = add_base_features(raw_df, spy_df=spy_df)
        short_df = detect_short_term_patterns(feat_df)
        short_df["ticker"] = ticker
        short_df["date"] = short_df.index

        # Drop warm-up period (first 200 trading days for SMA200)
        valid_short = short_df.iloc[200:].reset_index(drop=True)
        short_frames.append(valid_short)

        # Chart patterns on 60-day rolling windows
        c_df = scan_chart_patterns_for_df(feat_df, ticker=ticker, stride=chart_stride, min_history=200)
        if not c_df.empty:
            regime_sub = feat_df[REGIME_FEATURE_COLS].copy()
            regime_sub["date"] = regime_sub.index
            c_df = c_df.merge(regime_sub, on="date", how="left")
            chart_frames.append(c_df)

    short_all = pd.concat(short_frames, ignore_index=True)
    chart_all = pd.concat(chart_frames, ignore_index=True)

    # Chronological split tag
    for df in (short_all, chart_all):
        dt = pd.to_datetime(df["date"])
        df["split"] = "test"
        df.loc[dt <= pd.Timestamp(VAL_END), "split"] = "val"
        df.loc[dt <= pd.Timestamp(TRAIN_END), "split"] = "train"

    short_path = PROCESSED_DIR / "short_dataset.pkl"
    chart_path = PROCESSED_DIR / "chart_dataset.pkl"
    short_all.to_pickle(short_path)
    chart_all.to_pickle(chart_path)

    logger.info(f"Saved short-term dataset: {len(short_all):,} rows -> {short_path}")
    logger.info(f"Saved chart dataset:      {len(chart_all):,} rows -> {chart_path}")
    return short_all, chart_all


if __name__ == "__main__":
    short_df, chart_df = build_all_datasets(chart_stride=2)
    print("\n=== Short-Term 18 Patterns Distribution ===")
    print(pd.crosstab(short_df["short_pattern"], short_df["split"], margins=True))
    print("\n=== Medium/Long-Term 18 Chart Patterns Distribution ===")
    print(pd.crosstab(chart_df["chart_pattern"], chart_df["split"], margins=True))
