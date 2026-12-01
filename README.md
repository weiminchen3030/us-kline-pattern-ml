# US Stock K-Line Pattern ML & Intraday 3m Scenario Bot

結合 **日線中長波段雙引擎（10 年全週期回測驗證）**、**日內 3 分鐘黃金時段短選擇權掃描器（1 年 188,154 筆 SIP 樣本純 NumPy 類比引擎）** 與 **純圖像截圖／即時多週期 K 線分析工具** 的完整美股自動化量化系統。

可直接獨立部署於任意電腦或搭配 **Grok Bot / Telegram / Discord** 排程執行（見 [`deploy_bot/`](deploy_bot/)）。

---

## 核心四大模組

### 1. 日線雙引擎自動波段 Bot（`deploy_bot/run_daily_bot.py`）
以 **498 檔 S&P 500 成分股、10 年全週期（2016–2026）** 嚴格樣本外驗證的雙引擎架構：

| 引擎 | 資金配置 | 策略與風控邏輯 | 10 年回測表現（`$5,000` 起步） |
|---|---|---|---|
| **核心股票池 (`Model B2`)** | **85%**（5 檔常駐） | S&P 500 流動性篩選（日均量 ≥ 1M、成交額 ≥ `$50M`），LightGBM 排序 10 種中長期型態，優先底部反轉（`neutral_ma`/`bear_ma` +0.15）；收盤確認結構止損、獲利 `+1.5R` 移保本並以 `2.5 × ATR` 移動停利、40 日滯漲出場。 | 單獨運作：`$98,011`<br>年化 `+31.5%` / Sharpe `1.28` / MaxDD `-32.0%` |
| **獲利池選擇權 (`Cap 15%`)** | **最高 15%**（僅由獲利撥入） | **絕不倒貼本金**：每月僅從核心股票正報酬抽 25% 注入獲利池，超額 >15% 鎖回股票核心。<br>• **SPY 綠燈（`SPY > MA60` 且無 10 日空頭型態冷卻）** → 嚴格 `[CrossTF]` 跨週期共振 Call（圖表多頭 + 5 日內短期 K 線多頭，剔除 `!TRAP`，`GOLDEN*` 優先），自動切換 `65Δ Call (60DTE)` 或 `65Δ/25Δ Call Spread`。<br>• **SPY 紅燈（`SPY < MA60` 或空頭冷卻）** → 暫停做多 Call，切換熊市價差 `Bear Put Spread (-60Δ/-25Δ, 45DTE)`。 | 雙引擎合體：**`$122,578`**<br>年化 **`+34.2%`** / Sharpe `1.08` / MaxDD **`-33.0%`** / Calmar `1.04` |

---

### 2. 日內 3 分鐘黃金時段短選擇權掃描器（`deploy_bot/scan_3m_windows.py`）
使用 **1 年期 Alpaca SIP 完整逐筆 3m 資料**建構的純 NumPy 歷史類比庫（`models/analog_3m_db.npz`，**188,154 筆跨牛熊樣本**，單次矩陣比對僅 **~0.6 秒**）。

經 63 個完全未見樣本外交易日（含盤中 Theta 衰減與買賣價差）分時段回測驗證，**僅 `ULTRA` 等級（`Prob ≥ 55%` 且 `Edge ≥ +20%`）具顯著正期望值**，且嚴格受限於以下黃金時段：

| 美東時間 (ET) | 方向 | 嚴格樣本外驗證（3 DTE ATM 短選擇權） | 操作規則 |
|---|---|---|---|
| **`09:30 – 10:00 ET`**（高峰 **`09:45–10:00`**） | **🔥 ULTRA LONG（短 Call）** | **勝率 68.2% / 均報酬 +6.47% / PF 2.21**（0DTE +9.06%） | **主戰場**：先看昨日收盤 `preopen`，隔天 `09:45 ET` 消化完開盤洗盤後確認進場 |
| **`09:30 – 10:00 ET`** | **ULTRA SHORT（短 Put）** | 勝率 55.6% / 均報酬 +1.34% / PF 1.30 | 次要開盤做空窗口 |
| **`10:15 – 15:00 ET`** | **⛔ 負期望值死區** | 多空皆負報酬（PF `0.35 – 0.82`） | **嚴禁交易短選擇權** |
| **`15:00 – 15:45 ET`**（Power Hour） | **🔥 ULTRA SHORT（短 Put）** | **勝率 64.3% / 均報酬 +2.18% / PF 1.82**（0DTE +8.72%） | **尾盤殺盤做空黃金窗口**（`14:55 ET` 啟動掃描） |

**動態掃描宇宙（約 150+ 檔，全程 ~14 秒）：**
- 固定核心：**全部 QQQ（Nasdaq-100）成分股** + `SPY` / `IWM` + 23 檔非 QQQ 美股權值與高流動性龍頭（共 130 檔）。
- 動態擴充：若有設定 Alpaca API Key（`.env`），每次掃描自動先向 Alpaca 拉取當日全美股 `most-actives` 前 60 檔並並行加總 `options/snapshots` 成交量，將 **`當日期權成交量 ≥ 10,000 口`** 的突發熱門黑馬股即時併入掃描，且改用 **Alpaca IEX 0 延遲原生 3Min K 線**（無 `.env` 時自動退回 `yfinance`）。

---

### 3. 3 分鐘三路線情境預測與純像素截圖辨識（`predict_3m_paths.py` / `analyze_screenshot.py`）
- **任意截圖直接預測（零聯網、支援手機/電腦暗黑版 TradingView / 券商 App）**：自動濾除成交量柱、指標覆蓋色塊、手機狀態列與右側價格標籤，以像素精準提取 K 線並進行 188,154 筆類比比對，輸出 **A（看多）/ B（震盪）/ C（看空）三路線未來 60 分鐘路徑圖**與明確交易指令（`ULTRA LONG` / `ULTRA SHORT` / `WAIT` + 觸發價 / TP / SL）。
- **單一美股即時多週期分析（`analyze_ticker.py`）**：支援 `5m / 15m / 30m / 1h / 1d` 即時拉取 K 線並繪製結構止損與目標價。

---

### 4. 涵蓋的 20 種 K 線與圖表型態
- **短期 10 種 K 線組合（1–3 根）**：`hammer`、`shooting_star`、`doji`、`bullish_engulfing`、`bearish_engulfing`、`morning_star`、`evening_star`、`three_white_soldiers`、`three_black_crows`、`bullish_harami`
- **中長期 10 種圖表型態（60 根視窗）**：`double_bottom`、`double_top`、`head_and_shoulders`、`inverse_head_and_shoulders`、`ascending_triangle`、`descending_triangle`、`symmetrical_triangle`、`bull_flag`、`bear_flag`、`cup_and_handle`

---

## 專案目錄結構

```text
us-kline-pattern-ml/
├── deploy_bot/                      # ★ 獨立部署套件（無需 PyTorch，可直接給 Grok Bot 執行）
│   ├── run_daily_bot.py             # 日線雙引擎 Bot（85% 股票核心 + 15% 獲利池 Call/Put Spread）
│   ├── scan_3m_windows.py           # 日內 3m 黃金時段掃描器（全 QQQ + 龍頭 + 今日期權爆量股）
│   ├── predict_3m_paths.py          # 單檔 / 截圖 3m 三路線情境預測（+60 分鐘路線圖）
│   ├── analyze_ticker.py            # 單檔美股即時多週期 K 線分析（5m/15m/30m/1h/1d）
│   ├── analyze_screenshot.py        # 純像素 K 線截圖提取與結構分析（免網路、跨市場）
│   ├── models/                      # 預訓練 LightGBM 模型 + 1 年期 3m 類比庫（analog_3m_db.npz）
│   ├── requirements.txt             # 輕量依賴套件
│   └── README_BOT.md                # 部署、.env 設定與 Grok Bot 排程手冊
├── backtest_10y_*.py                # 10 年全週期回測腳本（雙引擎、Macro Gate、Profit Pool、Call+Put）
├── backtest_3m_analog_short_call.py # 日內 3m 類比引擎分時段短選擇權回測驗證
├── fetch_alpaca_3m_1year.py         # Alpaca 1 年期 SIP 3Min 歷史資料下載腳本
├── patterns_short.py / patterns_chart.py / features.py  # 嚴格無前視型態與特徵引擎
└── .gitignore                       # 已隔離 *.env 與大型暫存資料
```

---

## 快速開始（部署與每日排程）

```bash
git clone https://github.com/weiminchen3030/us-kline-pattern-ml.git
cd us-kline-pattern-ml/deploy_bot
pip install -r requirements.txt
```

> **選用（強烈建議）**：在 `deploy_bot/.env` 填入免費的 Alpaca Paper API Key（**請勿提交到 Git**），即可啟用 **0 延遲原生 `3Min` K 線** 與 **當日期權最活躍股動態併入**：
> ```env
> ALPACA_API_KEY=<YOUR_ALPACA_API_KEY>
> ALPACA_API_SECRET=<YOUR_ALPACA_API_SECRET>
> ALPACA_BASE_URL=https://paper-api.alpaca.markets
> ```

### 每日建議自動化排程（美東時間 ET，週一至週五）

```bash
# 1. 09:45 ET — 開盤黃金高峰即時掃描（09:45–10:00 ET 短 Call / 短 Put）
python scan_3m_windows.py --mode open_live

# 2. 14:55 ET — 尾盤 Power Hour 短 Put 掃描（鎖定 15:00–15:45 ET）
python scan_3m_windows.py --mode powerhour

# 3. 16:15 ET — 盤後日報（日線雙引擎波段 Bot + 隔天早盤 3m 預備觀察名單）
python run_daily_bot.py --capital 5000 --refresh
python scan_3m_windows.py --mode preopen
```

### 即時手動／互動查詢

```bash
# 查詢任意美股 3m 走勢與短選擇權建議
python predict_3m_paths.py --ticker NVDA

# 直接丟一張 3m K 線截圖預測未來 60 分鐘三路線
python predict_3m_paths.py outputs/input.png --y-max 190.5 --y-min 184.2 --last-close 187.8

# 查詢任意美股多週期 K 線型態（5m / 15m / 30m / 1h / 1d）
python analyze_ticker.py AAPL --interval 15m
```

詳細的 Bot 輸出欄位與自動化整合說明請參閱 [`deploy_bot/README_BOT.md`](deploy_bot/README_BOT.md)。
