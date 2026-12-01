# US K-Line Pattern ML — Final Daily Automated Bot (`deploy_bot/`)

100% self-contained deployment package (no PyTorch required; only LightGBM + NumPy/Pandas/Matplotlib/yfinance).

## Final Validated Strategy (10-Year 2016–2026 & 3-Year Strict OOS 2024–2026)

1. **85% Stock Core (`Model B2`, 500-Stock ML, Always Active, 5 slots)**
   - Ranks liquid S&P 500 bullish chart patterns (`Vol >= 1M`, `Dollar Vol >= $50M`), giving `+0.15` priority to `neutral_ma` / `bear_ma` base reversals.
   - Exit rule: Close-only structural Stop-Loss + move SL to breakeven & trail `2.5 × ATR` once `>= +1.5R` + 40-day stagnation exit.
   - 10-Year standalone benchmark (`$5,000` start): `$98,011` (Ann `+31.5%`, Sharpe `1.28`, MaxDD `-32.0%`, 10/11 years positive).
2. **15% Option Profit Pool (`Cap 15%`, `Skim 25%` of monthly Stock Core profits)**
   - **Never drains Stock Core principal in bear markets**: Start 100% in Stock Core, skim 25% of positive monthly Stock Core gains into the Option Pool (capped at 15% of total equity; lock excess `>15%` back into Stock Core).
   - **Dual SPY Gate (`SPY > MA60` + Bear Pattern Cooldown)**:
     - **GREEN Gate (`SPY > MA60` & no 10d Chart Bear cooldown)** → Open **Strict `[CrossTF]` Calls** (`[2A]`): MUST have BOTH a Bullish Chart Pattern AND a Bullish Short-Term Candlestick within 5 trading days (`~is_trap`, `GOLDEN*` tie-break). Smart switch: `BUY 65Δ Call (60d)` if affordable, else `SPREAD 65Δ/25Δ Call (60d)`.
     - **RED Gate (`SPY < MA60` or 10d Chart Bear cooldown)** → Pause Calls, optionally open **Bear Put Spreads** (`[2B]`): Model A1 top Bearish Chart breakdowns (`bull_ma`/`neutral_ma` preferred) using `SPREAD -60Δ/-25Δ Put (45d)`.
   - 10-Year Full Cycle (`Call[CrossTF] + Stock Bear Put Spread`, Cap 15%): `$5,000 → $122,578` (Ann `+34.2%`, Sharpe `1.08`, MaxDD `-33.0%`, Calmar `1.04`).

## Quick Start

```bash
pip install -r requirements.txt

# Daily run (downloads latest SPY, QQQ & S&P 500 daily bars after US market close)
python run_daily_bot.py --capital 5000 --refresh

# Custom capital or core weight
python run_daily_bot.py --capital 10000 --core-weight 0.85 --refresh
```

## Outputs (`outputs/`)

- `latest_summary.txt` — Human-readable daily report (`SPY & QQQ`, `85% Stock Core`, `Strict CrossTF Calls`, `SPY-RED Bear Put Spreads`, `Short-Term Fillers`).
- `latest_signal.json` — Machine-readable payload for Grok Bot / Telegram / Discord automation.
- `market_spy_qqq.png` — 100-day SPY & QQQ K-line charts with MA5/20/60/120 ribbons, chart overlays, and short-term `▲/▼` markers.
- `top_core_stocks.png` — Top 6 Stock Core setups with structural SL, `+1.5R`, Resonance badges, and short-term `▲/▼` markers.
- `top_option_picks.png` — Top 6 Strict CrossTF Call setups (for SPY GREEN Gate).
- `top_put_spreads.png` — Top 6 Bear Put Spread setups (for SPY RED Gate).

---

## Intraday 3-Minute Golden-Window Tools (`analog_3m_db.npz`, 188,154 1-Year SIP Patterns)

Validated on 63 completely unseen trading days (47 US leaders, exact intraday Theta + spread):

| Golden Window (ET) | Direction | Validated Edge (3 DTE ATM, `Prob >= 55% & Edge >= 20%`) | Action |
|---|---|---|---|
| **`09:30 – 10:00 ET`** (Peak `09:45–10:00`) | **ULTRA LONG (Short Call)** | **68.2% Win, +6.47% avg, PF 2.21** (0DTE +9.06%) | Main intraday short-Call window |
| **`09:30 – 10:00 ET`** | **ULTRA SHORT (Short Put)** | **55.6% Win, +1.34% avg, PF 1.30** | Secondary opening Put window |
| **`10:15 – 15:00 ET`** | **DEAD ZONE** | Negative EV for both Calls & Puts (PF 0.35–0.82) | **NO SHORT OPTIONS** |
| **`15:00 – 15:45 ET`** (Power Hour) | **ULTRA SHORT (Short Put)** | **64.3% Win, +2.18% avg, PF 1.82** (0DTE +8.72%) | Power-Hour Put breakdown window |

### Automated Daily Schedule (ET / US Trading Days Mon–Fri)

```bash
# 1) 14:55 ET — Pre-Power-Hour Short Put Scanner (for 15:00-15:45 ET Put window)
python scan_3m_windows.py --mode powerhour

# 2) 16:15 ET (After Close) — Daily Swing Bot + Tomorrow Morning 09:30-10:00 ET Pre-Open Watchlist
python run_daily_bot.py --capital 5000 --refresh
python scan_3m_windows.py --mode preopen

# 3) Optional 09:45 ET — Live Peak-Window Scan (09:45-10:00 ET)
python scan_3m_windows.py --mode open_live

# 4) Instant On-Demand Single Chart / Screenshot Roadmap
python predict_3m_paths.py --ticker NVDA
python predict_3m_paths.py outputs/input.png --y-max <HIGH> --y-min <LOW> --last-close <PRICE>
```
