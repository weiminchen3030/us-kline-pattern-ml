"""Automated ~122-Stock 3-Minute Intraday Scanner (Full QQQ Nasdaq-100 + US Leaders).

Uses our 1-Year 188,154-pattern Analog DB (`models/analog_3m_db.npz`, pure NumPy, ~0.8s scan!)
across ALL Nasdaq-100 (QQQ) constituents plus key non-QQQ US option leaders in scheduled daily modes:

  1. `--mode preopen`   (Schedule after close, e.g. 16:15 ET / 05:15 Taipei):
     Pre-screens tomorrow morning's `09:30-10:00 ET` Golden Window for BOTH
     ULTRA LONG Short Calls (09:45-10:00 peak: 68.2% Win, PF 2.21) &
     ULTRA SHORT Short Puts (09:45-10:00: 55.6% Win, PF 1.30).

  2. `--mode powerhour` (Schedule at 14:55 ET / 03:55 Taipei):
     Screens live intraday 3m bars right before the `15:00-15:45 ET` Power Hour
     ULTRA SHORT Put breakdown window (64.3% Win, +2.18% 3DTE, PF 1.82; 0DTE +8.72%).

  3. `--mode open_live` (Optional: run live at 09:45 ET):
     Live scan during the exact `09:45-10:00 ET` peak window.

Usage:
    python scan_3m_windows.py --mode preopen
    python scan_3m_windows.py --mode powerhour
    python scan_3m_windows.py --mode open_live
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import logging
import os
import time
import urllib.parse
import urllib.request
import warnings
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

from predict_3m_paths import DB_PATH, OUTPUTS_DIR, detect_leg1_and_measured_move, predict_3m_scenarios

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Full Nasdaq-100 (QQQ) constituents + SPY/IWM + key non-QQQ US option leaders (~122 tickers)
SCAN_TICKERS = list(dict.fromkeys([
    # Core Index ETFs
    "SPY", "QQQ", "IWM",
    # Full Nasdaq-100 (QQQ)
    "AAPL", "MSFT", "NVDA", "AMZN", "META", "AVGO", "GOOGL", "GOOG", "TSLA", "COST",
    "NFLX", "TMUS", "AMD", "LIN", "PEP", "CSCO", "ADBE", "QCOM", "TXN", "ISRG",
    "AMGN", "INTU", "BKNG", "CMCSA", "HON", "AMAT", "VRTX", "PANW", "ADP", "MU",
    "SBUX", "GILD", "ADI", "MELI", "LRCX", "KLAC", "SNPS", "CDNS", "CRWD", "MAR",
    "PYPL", "MDLZ", "REGN", "CTAS", "CSX", "ORLY", "ASML", "NXPI", "MNST", "PCAR",
    "CHTR", "ROP", "FTNT", "PAYX", "FANG", "AEP", "ROST", "FAST", "ODFL", "KDP",
    "EXC", "BKR", "EA", "VRSK", "XEL", "DDOG", "IDXX", "GEHC", "CTSH", "CCEP",
    "TEAM", "KHC", "DXCM", "ZS", "TTWO", "CSGP", "ON", "BIIB", "CDW", "GFS",
    "MCHP", "MRVL", "MDB", "WBD", "ARM", "PLTR", "APP", "MSTR", "AXON", "DASH",
    "ABNB", "PDD", "CEG", "TTD", "LULU", "WDAY", "AZN", "INTC", "SHOP", "SMCI",
    "ADSK", "TRI", "ALNY", "INSM",
    # High-volume non-QQQ US option leaders
    "COIN", "HOOD", "SOFI", "MARA", "RIOT", "BABA", "NIO", "UBER", "TSM",
    "JPM", "BAC", "GS", "XOM", "CVX", "LLY", "UNH", "BA", "CAT", "DIS",
    "WMT", "ORCL", "CRM", "SNOW",
]))


def _load_alpaca_creds() -> tuple[str, str] | None:
    """Read Alpaca API key/secret from env vars or local .env (deploy_bot/.env or repo root .env)."""
    k, s = os.environ.get("ALPACA_API_KEY"), os.environ.get("ALPACA_API_SECRET")
    if k and s:
        return k.strip(), s.strip()
    bot_dir = Path(__file__).resolve().parent
    for cand in (bot_dir / ".env", bot_dir.parent / ".env"):
        if cand.exists():
            env = dict(
                line.strip().split("=", 1)
                for line in cand.read_text(encoding="utf-8-sig").splitlines()
                if "=" in line and not line.strip().startswith("#")
            )
            if env.get("ALPACA_API_KEY") and env.get("ALPACA_API_SECRET"):
                return env["ALPACA_API_KEY"].strip(), env["ALPACA_API_SECRET"].strip()
    return None


def _fetch_alpaca_3m_batch(tickers: list[str], mode: str) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]] | None:
    creds = _load_alpaca_creds()
    if creds is None:
        return None
    t0 = time.perf_counter()
    # Use IEX for 0-second delay live scans (powerhour/open_live); SIP for after-close preopen if >=15m past close
    feed = "iex" if mode in ("powerhour", "open_live") else "iex"
    headers = {"APCA-API-KEY-ID": creds[0], "APCA-API-SECRET-KEY": creds[1]}
    start_iso = (datetime.utcnow() - timedelta(days=5)).strftime("%Y-%m-%dT00:00:00Z")
    raw_map: dict[str, list[dict]] = {t: [] for t in tickers}
    try:
        for i in range(0, len(tickers), 40):
            batch = tickers[i : i + 40]
            base_params = {
                "symbols": ",".join(batch),
                "timeframe": "3Min",
                "start": start_iso,
                "limit": "10000",
                "adjustment": "split",
                "feed": feed,
            }
            page_token: str | None = None
            while True:
                p = dict(base_params)
                if page_token:
                    p["page_token"] = page_token
                url = f"https://data.alpaca.markets/v2/stocks/bars?{urllib.parse.urlencode(p)}"
                req = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(req, timeout=20) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                for sym, blist in (payload.get("bars") or {}).items():
                    if sym in raw_map and blist:
                        raw_map[sym].extend(blist)
                page_token = payload.get("next_page_token")
                if not page_token:
                    break
    except Exception as exc:
        logger.warning(f"Alpaca live 3Min fetch failed ({exc}); falling back to yfinance...")
        return None

    store: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]] = {}
    for tk, blist in raw_map.items():
        if not blist:
            continue
        df = pd.DataFrame(blist)
        df["ts"] = pd.to_datetime(df["t"], utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None)
        df = df.rename(columns={"o": "Open", "h": "High", "l": "Low", "c": "Close"}).set_index("ts")[["Open", "High", "Low", "Close"]].sort_index()
        df = df[~df.index.duplicated(keep="last")]
        hhmm = df.index.hour * 60 + df.index.minute
        df = df[(hhmm >= 9 * 60 + 30) & (hhmm < 16 * 60)]
        df = df[(df["High"] >= df["Low"]) & (df["Close"] > 0) & (df["Open"] > 0)]
        if len(df) >= 35:
            df = df.iloc[-65:]
            as_of = df.index[-1].strftime("%Y-%m-%d %H:%M ET")
            store[tk] = (
                df["Open"].to_numpy(dtype=float),
                df["High"].to_numpy(dtype=float),
                df["Low"].to_numpy(dtype=float),
                df["Close"].to_numpy(dtype=float),
                as_of,
            )
    if len(store) >= 20:
        logger.info(f"[Alpaca {feed.upper()}] Fetched {len(store)}/{len(tickers)} native 3Min tickers in {time.perf_counter() - t0:.2f}s.")
        return store
    return None


def fetch_batch_3m_bars(tickers: list[str], mode: str = "preopen") -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]]:
    """Prefer native Alpaca 3Min API when .env credentials exist; fallback cleanly to yfinance."""
    alp_store = _fetch_alpaca_3m_batch(tickers, mode=mode)
    if alp_store is not None:
        return alp_store

    t0 = time.perf_counter()
    logger.info(f"[yfinance] Batch downloading live 1m -> 3m bars for {len(tickers)} US leaders...")
    batch = yf.download(
        tickers, period="2d", interval="1m",
        auto_adjust=True, group_by="ticker", progress=False, threads=True,
    )
    if batch is None or batch.empty:
        raise RuntimeError("Yahoo Finance returned empty batch for 1m data.")

    lvl0 = set(batch.columns.get_level_values(0)) if isinstance(batch.columns, pd.MultiIndex) else set()
    store: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]] = {}

    for tk in tickers:
        try:
            sub = batch[tk] if tk in lvl0 else None
            if sub is None or sub.empty:
                continue
            sub = sub.rename(columns={c: str(c).strip().title() for c in sub.columns})
            if not all(c in sub.columns for c in ["Open", "High", "Low", "Close"]):
                continue
            d = sub[["Open", "High", "Low", "Close"]].dropna().copy()
            if d.empty:
                continue
            if d.index.tz is not None:
                d.index = d.index.tz_convert("America/New_York").tz_localize(None)
            else:
                d.index = pd.to_datetime(d.index)
            hhmm = d.index.hour * 60 + d.index.minute
            d = d[(hhmm >= 9 * 60 + 30) & (hhmm < 16 * 60)]
            if len(d) < 60:
                continue
            r3 = d.resample("3min", origin="start_day", offset="30min", label="left", closed="left").agg({
                "Open": "first", "High": "max", "Low": "min", "Close": "last",
            }).dropna()
            r3 = r3[(r3["High"] >= r3["Low"]) & (r3["Close"] > 0) & (r3["Open"] > 0)]
            if len(r3) >= 35:
                r3 = r3.iloc[-65:]
                as_of = r3.index[-1].strftime("%Y-%m-%d %H:%M ET")
                store[tk] = (
                    r3["Open"].to_numpy(dtype=float),
                    r3["High"].to_numpy(dtype=float),
                    r3["Low"].to_numpy(dtype=float),
                    r3["Close"].to_numpy(dtype=float),
                    as_of,
                )
        except Exception:
            continue

    logger.info(f"Fetched {len(store)}/{len(tickers)} tickers in {time.perf_counter() - t0:.1f}s.")
    return store


def _fetch_alpaca_most_active_options(top_stocks: int = 60, min_opt_vol: int = 10_000) -> list[tuple[str, int]]:
    """Query Alpaca stock most-actives + concurrent option snapshots to find today's highest option-volume tickers."""
    creds = _load_alpaca_creds()
    if creds is None:
        return []
    t0 = time.perf_counter()
    headers = {"APCA-API-KEY-ID": creds[0], "APCA-API-SECRET-KEY": creds[1]}
    try:
        req = urllib.request.Request(
            f"https://data.alpaca.markets/v1beta1/screener/stocks/most-actives?by=trades&top={top_stocks}",
            headers=headers,
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            actives = json.loads(resp.read().decode("utf-8")).get("most_actives") or []
        syms = [x["symbol"] for x in actives if x.get("symbol", "").isalpha() and len(x["symbol"]) <= 5]
        if not syms:
            return []

        def _opt_vol(sym: str) -> tuple[str, int]:
            try:
                r = urllib.request.Request(
                    f"https://data.alpaca.markets/v1beta1/options/snapshots/{sym}?limit=1000&feed=indicative",
                    headers=headers,
                )
                with urllib.request.urlopen(r, timeout=10) as resp2:
                    snaps = json.loads(resp2.read().decode("utf-8")).get("snapshots") or {}
                vol = sum(int((v.get("dailyBar") or {}).get("v", 0) or 0) for v in snaps.values())
                return sym, vol
            except Exception:
                return sym, 0

        with ThreadPoolExecutor(max_workers=8) as ex:
            ranked = list(ex.map(_opt_vol, syms))
        hot = sorted([(s, v) for s, v in ranked if v >= min_opt_vol], key=lambda x: x[1], reverse=True)
        existing = set(SCAN_TICKERS)
        added = [f"{s}({v // 1000}k)" for s, v in hot if s not in existing]
        logger.info(
            f"[Alpaca Options] Ranked {len(hot)} active option tickers (vol>={min_opt_vol:,}) in "
            f"{time.perf_counter() - t0:.2f}s; +{len(added)} new hot tickers: {', '.join(added[:12])}"
        )
        return hot
    except Exception as exc:
        logger.warning(f"Alpaca most-active options fetch skipped ({exc}).")
        return []


def run_scan(mode: str, top_plots: int = 3, no_plot: bool = False) -> dict:
    hot_opts = _fetch_alpaca_most_active_options(top_stocks=60, min_opt_vol=10_000)
    universe = list(dict.fromkeys(SCAN_TICKERS + [s for s, _ in hot_opts]))
    store = fetch_batch_3m_bars(universe, mode=mode)
    if not store:
        raise RuntimeError("No valid 3m data retrieved.")

    t_m = time.perf_counter()
    db = np.load(DB_PATH)
    X_db = db["X"].astype(np.float32)       # (188154, 30)
    F_db = db["F"].astype(np.float32)       # (188154, 20)
    lookback = int(db["lookback"])
    top_k = 80

    tks = sorted(store.keys())
    q_list, valid_tks = [], []
    for tk in tks:
        O, H, L, C, _ = store[tk]
        wc = C[-lookback:]
        sd = float(np.std(wc))
        if sd < 1e-7:
            continue
        zn = (wc - float(np.mean(wc))) / sd
        nm = float(np.linalg.norm(zn))
        if nm < 1e-7:
            continue
        q_list.append((zn / nm).astype(np.float32))
        valid_tks.append(tk)

    Q = np.vstack(q_list)                   # (N_tks, 30)
    sims = Q @ X_db.T                       # Single fast BLAS multiply!
    idx_top = np.argpartition(sims, -top_k, axis=1)[:, -top_k:]

    rows = []
    for k, tk in enumerate(valid_tks):
        O, H, L, C, as_of = store[tk]
        c_now = float(C[-1])
        span = max(float(np.max(H[-lookback:]) - np.min(L[-lookback:])), 1e-6)
        top_i = idx_top[k]
        top_s = sims[k, top_i]
        fut_paths = c_now + F_db[top_i] * span
        end_rel = (fut_paths[:, -1] - c_now) / span

        bull_m = end_rel > 0.15
        bear_m = end_rel < -0.15
        prob_a = float(bull_m.mean()) * 100.0
        prob_c = float(bear_m.mean()) * 100.0
        prob_b = 100.0 - prob_a - prob_c
        edge_long = prob_a - prob_c
        edge_short = prob_c - prob_a

        target_bull = float(np.median(fut_paths[bull_m, -1])) if bull_m.sum() >= 3 else float(np.percentile(fut_paths[:, -1], 75))
        target_bear = float(np.median(fut_paths[bear_m, -1])) if bear_m.sum() >= 3 else float(np.percentile(fut_paths[:, -1], 25))
        leg = detect_leg1_and_measured_move(H, L, C)

        tier = "WAIT"
        if prob_a >= 55.0 and edge_long >= 20.0:
            tier = "ULTRA_LONG"
        elif prob_c >= 55.0 and edge_short >= 20.0:
            tier = "ULTRA_SHORT"
        elif prob_a >= 50.0 and edge_long >= 15.0:
            tier = "STRONG_LONG"
        elif prob_c >= 50.0 and edge_short >= 15.0:
            tier = "STRONG_SHORT"

        rows.append({
            "Ticker": tk,
            "AsOf": as_of,
            "Price": round(c_now, 2),
            "Tier": tier,
            "ProbA_Bull%": round(prob_a, 1),
            "ProbB_Chop%": round(prob_b, 1),
            "ProbC_Bear%": round(prob_c, 1),
            "Edge_L": round(edge_long, 1),
            "Edge_S": round(edge_short, 1),
            "AvgSim": round(float(np.mean(top_s)), 3),
            "Bull_Trig": leg["trigger_up"],
            "Bull_TP": round(target_bull, 2),
            "Bear_Trig": leg["invalidation"],
            "Bear_TP": round(target_bear, 2),
        })

    match_ms = (time.perf_counter() - t_m) * 1000.0
    df_all = pd.DataFrame(rows)
    sample_ts = df_all["AsOf"].iloc[0] if not df_all.empty else datetime.now().strftime("%Y-%m-%d %H:%M ET")

    # Mode-specific ranking & report
    lines = ["=" * 98]
    if mode == "preopen":
        lines.append(f" 3m PRE-OPEN WATCHLIST SCAN (For Tomorrow 09:30-10:00 ET Golden Window) | AsOf: {sample_ts}")
        lines.append(f" Scanned {len(df_all)} US Leaders vs 188,154 1Y Analogs in {match_ms:.0f} ms | Peak: 09:45-10:00 ET (PF 2.21)")
    elif mode == "powerhour":
        lines.append(f" 3m POWER-HOUR PUT SCAN (For 15:00-15:45 ET Put Breakdown Window) | AsOf: {sample_ts}")
        lines.append(f" Scanned {len(df_all)} US Leaders vs 188,154 1Y Analogs in {match_ms:.0f} ms | OOS: 64.3% Win, PF 1.82")
    else:
        lines.append(f" 3m LIVE OPEN-DRIVE SCAN (09:30-10:00 ET Live Window) | AsOf: {sample_ts}")
        lines.append(f" Scanned {len(df_all)} US Leaders vs 188,154 1Y Analogs in {match_ms:.0f} ms")
    lines.append("=" * 98)

    long_picks, short_picks = pd.DataFrame(), pd.DataFrame()
    plot_queue: list[tuple[str, str]] = []

    if mode in ("preopen", "open_live"):
        long_picks = df_all.sort_values(["ProbA_Bull%", "Edge_L"], ascending=False).head(8).reset_index(drop=True)
        lines.append("")
        lines.append("--- [A] TOP SHORT-CALL CANDIDATES (Target: ULTRA_LONG ProbA>=55% & Edge>=+20% | Use 3-5 DTE Call) ---")
        lines.append(long_picks[["Ticker", "Tier", "Price", "ProbA_Bull%", "ProbC_Bear%", "Edge_L", "AvgSim", "Bull_Trig", "Bull_TP", "Bear_Trig"]].to_string(index=False))
        for tk in long_picks.head(top_plots)["Ticker"].tolist():
            plot_queue.append((tk, f"{mode}_LONG"))

    short_picks = df_all.sort_values(["ProbC_Bear%", "Edge_S"], ascending=False).head(8).reset_index(drop=True)
    lines.append("")
    if mode == "powerhour":
        lines.append("--- [B] TOP POWER-HOUR SHORT-PUT CANDIDATES (15:00-15:45 ET | Target: ULTRA_SHORT ProbC>=55% & Edge>=+20%) ---")
    else:
        lines.append("--- [B] TOP SHORT-PUT CANDIDATES (Target: ULTRA_SHORT ProbC>=55% & Edge>=+20% | Use 3-5 DTE Put) ---")
    lines.append(short_picks[["Ticker", "Tier", "Price", "ProbC_Bear%", "ProbA_Bull%", "Edge_S", "AvgSim", "Bear_Trig", "Bear_TP", "Bull_Trig"]].to_string(index=False))

    if mode == "powerhour":
        for tk in short_picks.head(top_plots)["Ticker"].tolist():
            plot_queue.append((tk, f"{mode}_SHORT"))
    elif mode in ("preopen", "open_live"):
        # Also plot top 2 Short candidates for pre-open watchlist
        for tk in short_picks.head(2)["Ticker"].tolist():
            if not any(t == tk for t, _ in plot_queue):
                plot_queue.append((tk, f"{mode}_SHORT"))

    lines.append("")
    if mode == "powerhour":
        lines.append("Rule: Execute ONLY ULTRA_SHORT (ProbC>=55%, Edge>=20%) during 15:00-15:45 ET (3-5 DTE Put; flat by 15:54 ET). Do NOT chase Calls in Power Hour.")
    else:
        lines.append("Rule: Execute ONLY ULTRA_LONG/ULTRA_SHORT (Prob>=55%, Edge>=20%) during 09:30-10:00 ET (Peak 09:45-10:00). STOP trading short options after 10:15 ET!")

    summary_txt = "\n".join(lines)
    print("\n" + summary_txt)

    # Save TXT & JSON
    txt_path = OUTPUTS_DIR / f"scan_3m_{mode}.txt"
    json_path = OUTPUTS_DIR / f"scan_3m_{mode}.json"
    txt_path.write_text(summary_txt, encoding="utf-8")

    # Auto-generate scenario roadmap PNGs for Top candidates
    generated_charts = []
    if not no_plot:
        for tk, tag in plot_queue:
            O, H, L, C, as_of = store[tk]
            out_stem = f"scan_{mode}_{tk}"
            res_p = predict_3m_scenarios(O, H, L, C, label=f"{tk} 3m [{tag}] ({as_of})", out_stem=out_stem, calibrated=True)
            generated_charts.append(res_p["output_chart"])

    payload = {
        "mode": mode,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "as_of_et": sample_ts,
        "tickers_scanned": len(df_all),
        "match_ms": round(match_ms, 1),
        "top_long_candidates": long_picks.to_dict("records") if not long_picks.empty else [],
        "top_short_candidates": short_picks.to_dict("records") if not short_picks.empty else [],
        "generated_charts": generated_charts,
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    logger.info(f"Saved {mode} scan -> {txt_path} & {json_path} ({len(generated_charts)} charts)")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Automated 47-Stock 3m Golden-Window Scanner (Pre-Open & Power-Hour)")
    parser.add_argument("--mode", "-m", required=True, choices=["preopen", "powerhour", "open_live"], help="Scan window mode")
    parser.add_argument("--top-plots", type=int, default=3, help="Number of top scenario roadmap charts to generate (default: 3)")
    parser.add_argument("--no-plot", action="store_true", help="Skip generating PNG charts")
    args = parser.parse_args()
    run_scan(mode=args.mode, top_plots=args.top_plots, no_plot=args.no_plot)


if __name__ == "__main__":
    main()
