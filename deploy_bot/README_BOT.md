# Plan B+C Smart Hybrid — Daily S&P 500 Trading Bot (`deploy_bot`)

這是一個**完全獨立、免重訓、免 PyTorch** 的每日自動化選股與選擇權掃描套件。
只要將整個 `deploy_bot/` 資料夾複製到你的 Grok Bot 電腦，即可每日盤後自動執行。

## 策略核心（Plan B+C Smart Hybrid）
1. **70% 正股底倉（5 槽，`Model B2` 500 檔 ML）**：
   - 不受 SPY 紅燈限制，專挑全 S&P 500 抗跌穩健的中長期做多型態。
   - 出場規則：正股收盤跌破結構止損（`Close_SL`）即出場；持有滿 40 交易日未達 `+1.5R` 停滯換股；突破 `+1.5R` 後移至保本並啟動 `2.5×ATR` 移動停利。
2. **30% 選擇權衛星（2 槽，`Model A1` 31 檔 ML ＋ SPY 綠燈開關）**：
   - **只在 SPY 亮 `GREEN` 燈時開新倉**（若 SPY 觸發中長期空頭型態則亮 `RED` 燈冷卻 10 個交易日）。
   - **智慧切換**：單口 `65Δ / 60 DTE` Call 在單槽預算內（含 15% 彈性）就**單買 Call**；超過預算的高價股自動改打 **`65Δ / 25Δ` Bull Call Spread（多頭價差單）**。
   - 出場規則：正股收盤跌破 `Close_SL` 或剩餘到期日 ≤ 7 天強制平倉（價差單獲利達最大寬度 80% 提前止盈）。
3. **每月再平衡鎖利**：每個月第 1 個交易日，將總帳戶重新調整回 **70% 正股 / 30% 選擇權**。

---

## 快速安裝（在你的 Grok Bot 電腦）

```bash
cd deploy_bot
pip install -r requirements.txt
```

## 每日盤後執行指令

```bash
# 預設 $5,000 本金，自動抓取最新 SPY 與 S&P 500 收盤資料並繪圖
python run_daily_bot.py --capital 5000 --refresh

# 之後資金長大成 $10,000（可把正股改 7 槽、選擇權改 3 槽）
python run_daily_bot.py --capital 10000 --core-slots 7 --opt-slots 3 --refresh
```

## 產出檔案（供 Grok Bot 直接讀取推播）
執行完畢後會自動更新 `deploy_bot/outputs/`：
- `latest_signal.json`：結構化 JSON（含 SPY 燈號、SPY/QQQ 大盤 Setup、正股 Top 8、選擇權 Top 6 與完整價位）
- `latest_summary.txt`：可直接發送到聊天室的純文字日報
- `market_spy_qqq.png`：**SPY & QQQ 大盤 K 線圖**（含 100 日走勢、MA5/20/60/120 多空帶、最新型態與大盤燈號）
- `top_core_stocks.png`：**70% 正股底倉（`B2`）前 6 名 K 線圖**（含 MA5/20/60/120 多空帶、最外沿型態線、SL 與 +1.5R 線）
- `top_option_picks.png`：**30% 選擇權衛星（`A1`）前 6 名 K 線圖**（含單買 Call 或多頭價差下單建議、SL 與 +1.5R 線）

## 自動排程範例
* **Linux / macOS (`crontab -e`)** — 美東時間收盤後（假設主機為 UTC，每週一至五 21:30 UTC）：
  ```cron
  30 21 * * 1-5 cd /path/to/deploy_bot && python3 run_daily_bot.py --capital 5000 --refresh >> outputs/bot.log 2>&1
  ```
* **Windows 工作排程器**：新增每日（週一～週五）觸發器，程式選 `python.exe`，引數填 `run_daily_bot.py --capital 5000 --refresh`，開始位置填 `deploy_bot` 資料夾路徑。
