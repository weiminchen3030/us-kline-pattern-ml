"""Download and cache US stock daily OHLCV data via yfinance."""

from __future__ import annotations

import logging
from pathlib import Path
import pandas as pd
import numpy as np
import yfinance as yf

from config import US_TICKERS, START_DATE, END_DATE, RAW_DATA_DIR

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def _normalize_df(df: pd.DataFrame) -> pd.DataFrame:
    """Flatten MultiIndex columns if present and standardize OHLCV columns."""
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.rename(columns={c: str(c).strip().title() for c in df.columns})
    needed = ["Open", "High", "Low", "Close", "Volume"]
    df = df[[c for c in needed if c in df.columns]].copy()
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="last")]
    df = df.dropna(subset=["Open", "High", "Low", "Close"])
    df = df[(df["High"] >= df["Low"]) & (df["Close"] > 0) & (df["Open"] > 0)]
    if "Volume" not in df.columns:
        df["Volume"] = 0.0
    df["Volume"] = df["Volume"].fillna(0.0).astype(float)
    return df


def fetch_ticker(ticker: str, start: str = START_DATE, end: str = END_DATE, force: bool = False) -> pd.DataFrame:
    """Fetch a single US ticker and cache as CSV."""
    cache_path = RAW_DATA_DIR / f"{ticker}.csv"
    if cache_path.exists() and not force:
        df = pd.read_csv(cache_path, index_col=0, parse_dates=True)
        if len(df) > 250:
            return df

    logger.info(f"Downloading {ticker} ({start} to {end})...")
    raw = yf.download(
        ticker,
        start=start,
        end=end,
        interval="1d",
        auto_adjust=True,
        progress=False,
        threads=False,
    )
    if raw is None or raw.empty:
        raise ValueError(f"No data returned for {ticker}")
    df = _normalize_df(raw)
    df.to_csv(cache_path)
    return df


def fetch_all_tickers(tickers: list[str] = US_TICKERS, force: bool = False) -> dict[str, pd.DataFrame]:
    """Batch download all configured US tickers with local CSV caching."""
    missing = [t for t in tickers if force or not (RAW_DATA_DIR / f"{t}.csv").exists()]
    if missing:
        logger.info(f"Batch downloading {len(missing)} tickers via yfinance...")
        batch = yf.download(
            missing,
            start=START_DATE,
            end=END_DATE,
            interval="1d",
            auto_adjust=True,
            group_by="ticker",
            progress=False,
            threads=True,
        )
        for t in missing:
            try:
                if len(missing) == 1:
                    sub = batch
                else:
                    if t not in batch.columns.get_level_values(0):
                        continue
                    sub = batch[t]
                df = _normalize_df(sub)
                if len(df) >= 250:
                    df.to_csv(RAW_DATA_DIR / f"{t}.csv")
            except Exception as exc:
                logger.warning(f"Failed saving {t}: {exc}")

    data: dict[str, pd.DataFrame] = {}
    for t in tickers:
        path = RAW_DATA_DIR / f"{t}.csv"
        if path.exists():
            df = pd.read_csv(path, index_col=0, parse_dates=True)
            if len(df) >= 250:
                data[t] = df
    logger.info(f"Loaded {len(data)}/{len(tickers)} tickers successfully.")
    return data


if __name__ == "__main__":
    all_data = fetch_all_tickers()
    total_rows = sum(len(df) for df in all_data.values())
    sample = next(iter(all_data.values()))
    print(f"Tickers loaded: {len(all_data)}, total daily bars: {total_rows:,}")
    print(f"Date range (sample): {sample.index.min().date()} -> {sample.index.max().date()}")
