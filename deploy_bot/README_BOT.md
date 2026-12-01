# US K-Line Pattern ML — Standalone Deployment & Bot Guide (`deploy_bot/`)

100% self-contained deployment package (no PyTorch required; only LightGBM + NumPy/Pandas/Matplotlib/yfinance).

---

## 1. Setup & Optional Alpaca Live 3Min API

```bash
pip install -r requirements.txt
```

**Optional (Recommended for 3m Intraday Scanning):** Create a local git-ignored `.env` inside `deploy_bot/.env` (or repo root `.env`) with your free Alpaca Paper API credentials:

```env
ALPACA_API_KEY=<YOUR_ALPACA_API_KEY>
ALPACA_API_SECRET=<YOUR_ALPACA_API_SECRET>
ALPACA_BASE_URL=https://paper-api.alpaca.markets
```

When `.env` is present, `scan_3m_windows.py` automatically:
1. Queries Alpaca `most-actives` (top 60 US stocks by trades) + concurrent `options/snapshots` to rank **today's top live option-volume tickers (`opt_vol >= 10,000`)** (~4s) and merges them into the static 130-ticker universe (**Full QQQ Nasdaq-100 + SPY/IWM + 23 non-QQQ US leaders** → **~150+ tickers total**).
2. Fetches **0-second-delay native `3Min` bars** via Alpaca IEX (~9s) instead of `yfinance`.
3. If no `.env` is found, falls back cleanly to the static 130-ticker universe + `yfinance`.

---

## 2. Daily Swing Bot (`run_daily_bot.py`) — 10-Year Validated (2016–2026)

1. **85% Stock Core (`Model B2`, 500-Stock ML, Always Active, 5 slots)**
   - Ranks liquid S&P 500 bullish chart patterns (`Vol >= 1M`, `Dollar Vol >= $50M`), giving `+0.15` priority to `neutral_ma` / `bear_ma` base reversals.
   - Exit rule: Close-only structural Stop-Loss + move SL to breakeven & trail `2.5 × ATR` once `>= +1.5R` + 40-day stagnation exit.
   - 10-Year standalone (`$5,000` start): `$98,011` (Ann `+31.5%`, Sharpe `1.28`, MaxDD `-32.0%`, 10/11 years positive).
2. **15% Option Profit Pool (`Cap 15%`, `Skim 25%` of monthly Stock Core profits)**
   - **Never drains Stock Core principal in bear markets**: Skims 25% of positive monthly Stock Core gains into the Option Pool (capped at 15% of total equity; locks excess `>15%` back into Stock Core).
   - **Dual SPY Gate (`SPY > MA60` + 10d Chart Bear Cooldown)**:
     - **GREEN Gate** → Strict `[CrossTF]` Calls (`[2A]`): MUST have BOTH Bullish Chart + Bullish Short-Term Candlestick within 5 trading days (`~is_trap`, `GOLDEN*` tie-break). Auto-switches `BUY 65Δ Call (60d)` vs `SPREAD 65Δ/25Δ Call (60d)`.
     - **RED Gate** → Pauses Calls, opens **Bear Put Spreads** (`[2B]`): Model A1 top Bearish Chart breakdowns using `SPREAD -60Δ/-25Δ Put (45d)`.
   - 10-Year Full Cycle (`Call[CrossTF] + Stock Bear Put Spread`, Cap 15%): **`$5,000 → $122,578`** (Ann `+34.2%`, Sharpe `1.08`, MaxDD `-33.0%`, Calmar `1.04`).

```bash
python run_daily_bot.py --capital 5000 --refresh
```

**Outputs (`outputs/`):**
- `latest_summary.txt` / `latest_signal.json` — Daily report & machine-readable payload.
- `market_spy_qqq.png` — 100-day SPY & QQQ K-line charts with MA5/20/60/120 & short-term `▲/▼` markers.
- `top_core_stocks.png`, `top_option_picks.png` (GREEN Gate Calls), `top_put_spreads.png` (RED Gate Put Spreads).

---

## 3. Intraday 3-Minute Golden-Window Scanner (`scan_3m_windows.py`)

Uses `models/analog_3m_db.npz` (**188,154 1-Year Alpaca SIP patterns**, pure NumPy cosine matching in ~0.6s). Validated on 63 completely unseen trading days (exact intraday Theta + spread):

| Golden Window (ET) | Direction | Validated Edge (3 DTE ATM, `Prob >= 55% & Edge >= 20%`) | Action |
|---|---|---|---|
| **`09:30 – 10:00 ET`** (Peak `09:45–10:00`) | **ULTRA LONG (Short Call)** | **68.2% Win, +6.47% avg, PF 2.21** (0DTE +9.06%) | Main intraday short-Call window |
| **`09:30 – 10:00 ET`** | **ULTRA SHORT (Short Put)** | **55.6% Win, +1.34% avg, PF 1.30** | Secondary opening Put window |
| **`10:15 – 15:00 ET`** | **DEAD ZONE** | Negative EV for both Calls & Puts (PF 0.35–0.82) | **NO SHORT OPTIONS** |
| **`15:00 – 15:45 ET`** (Power Hour) | **ULTRA SHORT (Short Put)** | **64.3% Win, +2.18% avg, PF 1.82** (0DTE +8.72%) | Power-Hour Put breakdown window |

---

## 4. Automated Daily Schedule (US Trading Days, ET)

```bash
# 1) 09:45 ET — Live Peak-Window Scan (09:45–10:00 ET Short Call / Short Put)
python scan_3m_windows.py --mode open_live

# 2) 14:55 ET — Pre-Power-Hour Short Put Scanner (for 15:00–15:45 ET Put window)
python scan_3m_windows.py --mode powerhour

# 3) 16:15 ET (After Close) — Daily Swing Bot + Tomorrow Morning 09:30–10:00 ET Pre-Open Watchlist
python run_daily_bot.py --capital 5000 --refresh
python scan_3m_windows.py --mode preopen
```

---

## 5. On-Demand Single-Ticker & Screenshot Tools

```bash
# Instant 3m 3-route (+60m) scenario roadmap for any US ticker
python predict_3m_paths.py --ticker NVDA

# Pure-pixel 3m screenshot scenario predictor (zero internet, mobile/desktop dark-mode supported)
python predict_3m_paths.py outputs/input.png --y-max <HIGH> --y-min <LOW> --last-close <PRICE>

# Pure-pixel candlestick structure analyzer (any market / timeframe)
python analyze_screenshot.py outputs/input.png --y-max <HIGH> --y-min <LOW> --last-close <PRICE>

# Multi-timeframe live K-line analyzer (5m / 15m / 30m / 1h / 1d)
python analyze_ticker.py AAPL --interval 15m
```
