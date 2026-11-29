# US Stock K-Line Pattern Recognition & Return Prediction ML

美股 K 線型態辨識（短期 10 種 + 中長期 10 種）與型態後續漲跌勝率預測（含樣本外回測）完整機器學習專案。

## 涵蓋的 20 種型態

### 短期 10 種 K 線組合（1–3 根日 K，持有期 5 個交易日）
1. `hammer`（錘子線，多）
2. `shooting_star`（流星線，空）
3. `doji`（十字星，中性）
4. `bullish_engulfing`（多頭吞噬，多）
5. `bearish_engulfing`（空頭吞噬，空）
6. `morning_star`（晨星，多）
7. `evening_star`（夜星，空）
8. `three_white_soldiers`（紅三兵，多）
9. `three_black_crows`（三隻烏鴉，空）
10. `bullish_harami`（多頭母子線，多）

### 中長期 10 種圖表型態（60 日滾動視窗，持有期 20 個交易日）
1. `double_bottom`（W 底 / 雙重底，多）
2. `double_top`（M 頭 / 雙重頂，空）
3. `head_and_shoulders`（頭肩頂，空）
4. `inverse_head_and_shoulders`（頭肩底，多）
5. `ascending_triangle`（上升三角形，多）
6. `descending_triangle`（下降三角形，空）
7. `symmetrical_triangle`（對稱三角形，中性）
8. `bull_flag`（多頭旗形，多）
9. `bear_flag`（空頭旗形，空）
10. `cup_and_handle`（杯柄型態，多）

## 專案結構

- `config.py`：標的清單（33 檔美股）、時間切分（Train 2015–2022 / Val 2023 / Test 2024–2026）與型態設定
- `data_loader.py`：透過 `yfinance` 下載並快取美股還原日 K 資料
- `features.py`：無未來函數（Strictly Causal）的 K 線幾何特徵與大盤/趨勢體制特徵
- `patterns_short.py`：短期 10 種 K 線組合標註器
- `patterns_chart.py`：中長期 10 種圖表型態標註器與 60 維形狀/趨勢線結構特徵擷取
- `build_datasets.py`：建立訓練、驗證與測試資料集
- `train_pattern_classifiers.py`：訓練並比較 LightGBM 與 MLP 類神經網路的型態分類器
- `train_return_and_backtest.py`：訓練 Meta-Labeling 勝率過濾模型並執行 2024–2026 樣本外回測
- `visualize_results.py`：輸出混淆矩陣、淨值曲線、勝率對比與真實美股型態案例圖
- `predict_latest.py`：即時掃描任意美股最新 K 線型態與 ML 勝率評估

## 快速執行

```bash
python data_loader.py
python build_datasets.py
python train_pattern_classifiers.py
python train_return_and_backtest.py
python visualize_results.py
python predict_latest.py SPY QQQ AAPL NVDA TSLA MSFT
```
