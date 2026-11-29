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
