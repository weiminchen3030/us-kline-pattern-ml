"""Build a compact, ultra-fast NumPy 3-minute Historical Analog Database (`deploy_bot/models/analog_3m_db.npz`).

Extracts all same-day (30-bar lookback -> 20-bar future) trajectories from our 47-stock,
113,198-bar exact 3-minute dataset and saves unit-normalized vectors in float16 (~3 MB)
so real-time Top-K similarity matching runs in < 10 milliseconds with pure NumPy.
"""
from __future__ import annotations

import logging
from pathlib import Path
import numpy as np
import pandas as pd

from config import DATA_DIR

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

LOOKBACK = 30   # 30 bars x 3m = 90 minutes of recent shape
HORIZON = 20    # 20 bars x 3m = 60 minutes of future trajectory
STRIDE = 2      # every 6 minutes (plenty of diversity, keeps DB ~3 MB)

SRC_PKL = DATA_DIR / "intraday_3m_47stocks.pkl"
OUT_NPZ = Path(__file__).resolve().parent / "deploy_bot" / "models" / "analog_3m_db.npz"


def main() -> None:
    data_3m: dict[str, pd.DataFrame] = pd.read_pickle(SRC_PKL)
    x_list, f_list = [], []

    for tk, df in sorted(data_3m.items()):
        for _, g in df.groupby(df.index.date):
            if len(g) < LOOKBACK + HORIZON + 2:
                continue
            c = g["Close"].to_numpy(dtype=np.float64)
            h = g["High"].to_numpy(dtype=np.float64)
            l = g["Low"].to_numpy(dtype=np.float64)
            n = len(c)
            for i in range(LOOKBACK, n - HORIZON, STRIDE):
                w_c = c[i - LOOKBACK : i]
                span = float(np.max(h[i - LOOKBACK : i]) - np.min(l[i - LOOKBACK : i]))
                if span < 1e-6 or (span / c[i - 1]) < 0.0015:
                    continue
                # Z-score + L2-unit normalize the 30-bar close shape for fast cosine similarity
                mu = float(np.mean(w_c))
                sd = float(np.std(w_c))
                if sd < 1e-7:
                    continue
                zn = (w_c - mu) / sd
                norm = float(np.linalg.norm(zn))
                if norm < 1e-7:
                    continue
                x_unit = zn / norm

                # Future 20-bar relative move scaled by the 30-bar range `span`
                c_now = c[i - 1]
                fut_rel = (c[i : i + HORIZON] - c_now) / span
                # Clip extreme outliers (e.g., sudden halt/news spike > 4x 90m range)
                fut_rel = np.clip(fut_rel, -3.5, 3.5)

                x_list.append(x_unit.astype(np.float16))
                f_list.append(fut_rel.astype(np.float16))

    X_mat = np.vstack(x_list)
    F_mat = np.vstack(f_list)
    OUT_NPZ.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT_NPZ, X=X_mat, F=F_mat, lookback=np.int32(LOOKBACK), horizon=np.int32(HORIZON))
    size_mb = OUT_NPZ.stat().st_size / (1024 * 1024)
    logger.info(f"Built 3m Analog DB: {X_mat.shape[0]:,} patterns ({LOOKBACK}b -> {HORIZON}b) -> {OUT_NPZ} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
