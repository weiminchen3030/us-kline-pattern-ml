"""Download 1 FULL YEAR of exact consolidated SIP 3-Minute RTH bars from Alpaca (47 US leaders)
and immediately rebuild the cross-regime `deploy_bot/models/analog_3m_db.npz` database.

Reads API credentials strictly from git-ignored `.env` (never hardcodes keys).
"""
from __future__ import annotations

import json
import logging
import time
import urllib.parse
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from config import DATA_DIR
from train_intraday_3m import INTRADAY_TICKERS

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parent
OUT_PKL = DATA_DIR / "alpaca_3m_1year_47stocks.pkl"
OUT_NPZ = ROOT_DIR / "deploy_bot" / "models" / "analog_3m_db.npz"


def load_alpaca_headers() -> dict[str, str]:
    env_path = ROOT_DIR / ".env"
    if not env_path.exists():
        raise FileNotFoundError(f"Missing local {env_path} with ALPACA_API_KEY and ALPACA_API_SECRET.")
    env = dict(line.strip().split("=", 1) for line in env_path.read_text(encoding="utf-8-sig").splitlines() if "=" in line and not line.strip().startswith("#"))
    return {
        "APCA-API-KEY-ID": env["ALPACA_API_KEY"].strip(),
        "APCA-API-SECRET-KEY": env["ALPACA_API_SECRET"].strip(),
    }


def fetch_batch_3m(symbols: list[str], start_iso: str, end_iso: str, headers: dict[str, str]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {s: [] for s in symbols}
    page_token: str | None = None
    base_url = "https://data.alpaca.markets/v2/stocks/bars"
    sym_str = ",".join(symbols)

    while True:
        params = {
            "symbols": sym_str,
            "timeframe": "3Min",
            "start": start_iso,
            "end": end_iso,
            "limit": "10000",
            "adjustment": "split",
            "feed": "sip",
        }
        if page_token:
            params["page_token"] = page_token
        url = f"{base_url}?{urllib.parse.urlencode(params)}"
        req = urllib.request.Request(url, headers=headers)
        for attempt in range(4):
            try:
                with urllib.request.urlopen(req, timeout=30) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                break
            except Exception as exc:
                if attempt == 3:
                    raise
                logger.warning(f"Retry {attempt+1} for {sym_str}: {exc}")
                time.sleep(1.5 * (attempt + 1))

        bars_map = payload.get("bars") or {}
        for s, blist in bars_map.items():
            if s in out and blist:
                out[s].extend(blist)

        page_token = payload.get("next_page_token")
        if not page_token:
            break
    return out


def rebuild_analog_db_1year(data_3m: dict[str, pd.DataFrame], lookback: int = 30, horizon: int = 20, stride: int = 5) -> None:
    """Build 1-year cross-regime analog database (~180k-220k trajectories, compact ~15-18 MB)."""
    x_list, f_list = [], []
    for tk, df in sorted(data_3m.items()):
        for _, g in df.groupby(df.index.date):
            if len(g) < lookback + horizon + 2:
                continue
            c = g["Close"].to_numpy(dtype=np.float64)
            h = g["High"].to_numpy(dtype=np.float64)
            l = g["Low"].to_numpy(dtype=np.float64)
            n = len(c)
            for i in range(lookback, n - horizon, stride):
                w_c = c[i - lookback : i]
                span = float(np.max(h[i - lookback : i]) - np.min(l[i - lookback : i]))
                if span < 1e-6 or (span / c[i - 1]) < 0.0015:
                    continue
                sd = float(np.std(w_c))
                if sd < 1e-7:
                    continue
                zn = (w_c - float(np.mean(w_c))) / sd
                nm = float(np.linalg.norm(zn))
                if nm < 1e-7:
                    continue
                fut_rel = np.clip((c[i : i + horizon] - c[i - 1]) / span, -3.5, 3.5)
                x_list.append((zn / nm).astype(np.float16))
                f_list.append(fut_rel.astype(np.float16))

    X_mat = np.vstack(x_list)
    F_mat = np.vstack(f_list)
    OUT_NPZ.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT_NPZ, X=X_mat, F=F_mat, lookback=np.int32(lookback), horizon=np.int32(horizon))
    size_mb = OUT_NPZ.stat().st_size / (1024 * 1024)
    logger.info(f"Rebuilt 1-YEAR Analog DB: {X_mat.shape[0]:,} patterns -> {OUT_NPZ} ({size_mb:.2f} MB)")


def main() -> None:
    headers = load_alpaca_headers()
    # End at 1 day ago so SIP historical feed is 100% free & complete (no 15m delay restriction)
    end_dt = datetime.utcnow() - timedelta(days=1)
    start_dt = end_dt - timedelta(days=365)
    start_iso = start_dt.strftime("%Y-%m-%dT00:00:00Z")
    end_iso = end_dt.strftime("%Y-%m-%dT23:59:59Z")

    logger.info(f"Downloading 1-YEAR exact SIP 3Min bars ({start_iso[:10]} -> {end_iso[:10]}) for {len(INTRADAY_TICKERS)} tickers...")
    data_3m: dict[str, pd.DataFrame] = {}

    batch_size = 5
    for i in range(0, len(INTRADAY_TICKERS), batch_size):
        chunk = INTRADAY_TICKERS[i : i + batch_size]
        raw_map = fetch_batch_3m(chunk, start_iso, end_iso, headers)
        for s, blist in raw_map.items():
            if not blist:
                continue
            df = pd.DataFrame(blist)
            df["ts"] = pd.to_datetime(df["t"], utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None)
            df = df.rename(columns={"o": "Open", "h": "High", "l": "Low", "c": "Close", "v": "Volume", "vw": "VWAP"})
            df = df.set_index("ts")[["Open", "High", "Low", "Close", "Volume", "VWAP"]].sort_index()
            df = df[~df.index.duplicated(keep="last")]
            # Keep Regular Trading Hours (09:30 to 15:59 ET)
            hhmm = df.index.hour * 60 + df.index.minute
            df = df[(hhmm >= 9 * 60 + 30) & (hhmm < 16 * 60)]
            df = df[(df["High"] >= df["Low"]) & (df["Close"] > 0) & (df["Open"] > 0)]
            if len(df) >= 2000:
                data_3m[s] = df
        logger.info(f"  Completed {min(i + batch_size, len(INTRADAY_TICKERS))}/{len(INTRADAY_TICKERS)} tickers (cached so far: {len(data_3m)})...")

    pd.to_pickle(data_3m, OUT_PKL)
    tot_bars = sum(len(v) for v in data_3m.values())
    n_days = len(set(data_3m["SPY"].index.date)) if "SPY" in data_3m else 0
    logger.info(f"Saved 1-YEAR Alpaca SIP 3Min cache: {len(data_3m)} tickers, {tot_bars:,} bars (~{n_days} trading days) -> {OUT_PKL}")

    rebuild_analog_db_1year(data_3m, lookback=30, horizon=20, stride=5)


if __name__ == "__main__":
    main()
