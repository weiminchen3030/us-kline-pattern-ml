"""Configuration for US Stock K-Line Pattern Recognition & Return Prediction ML."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"
PLOTS_DIR = OUTPUTS_DIR / "plots"

for d in [RAW_DATA_DIR, PROCESSED_DIR, MODELS_DIR, OUTPUTS_DIR, PLOTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# Representative liquid US stocks across sectors + SPY benchmark
US_TICKERS = [
    "SPY", "QQQ",
    "AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "META", "TSLA", "AMD",
    "AVGO", "NFLX", "CRM", "ORCL", "INTC", "QCOM",
    "JPM", "BAC", "GS", "V", "MA",
    "UNH", "JNJ", "LLY", "PFE",
    "XOM", "CVX", "WMT", "COST", "HD", "DIS", "BA", "CAT",
]

START_DATE = "2015-01-01"
END_DATE = "2026-11-26"

# Strict chronological split to prevent any look-ahead bias
TRAIN_END = "2022-12-31"
VAL_END = "2023-12-31"
# Test period: 2024-01-01 onwards

# 18 Short-Term Candlestick Patterns (1-3 bars)
SHORT_TERM_PATTERNS = {
    "hammer": {"cn": "錘子線", "bias": 1},
    "inverted_hammer": {"cn": "倒錘子線", "bias": 1},
    "shooting_star": {"cn": "流星線", "bias": -1},
    "hanging_man": {"cn": "上吊線", "bias": -1},
    "doji": {"cn": "十字星", "bias": 0},
    "bullish_marubozu": {"cn": "光頭光腳大陽線", "bias": 1},
    "bullish_engulfing": {"cn": "多頭吞噬", "bias": 1},
    "bearish_engulfing": {"cn": "空頭吞噬", "bias": -1},
    "bullish_harami": {"cn": "多頭母子線", "bias": 1},
    "bearish_harami": {"cn": "空頭母子線", "bias": -1},
    "piercing_line": {"cn": "貫穿線 (曙光初現)", "bias": 1},
    "dark_cloud_cover": {"cn": "烏雲蓋頂", "bias": -1},
    "tweezer_bottom": {"cn": "鑷子底", "bias": 1},
    "tweezer_top": {"cn": "鑷子頂", "bias": -1},
    "morning_star": {"cn": "晨星", "bias": 1},
    "evening_star": {"cn": "夜星", "bias": -1},
    "three_white_soldiers": {"cn": "紅三兵", "bias": 1},
    "three_black_crows": {"cn": "三隻烏鴉", "bias": -1},
}

# 18 Medium/Long-Term Chart Patterns (60-bar windows)
CHART_PATTERNS = {
    "double_bottom": {"cn": "W底 (雙重底)", "bias": 1},
    "double_top": {"cn": "M頭 (雙重頂)", "bias": -1},
    "triple_bottom": {"cn": "三重底", "bias": 1},
    "triple_top": {"cn": "三重頂", "bias": -1},
    "head_and_shoulders": {"cn": "頭肩頂", "bias": -1},
    "inverse_head_and_shoulders": {"cn": "頭肩底", "bias": 1},
    "ascending_triangle": {"cn": "上升三角形", "bias": 1},
    "descending_triangle": {"cn": "下降三角形", "bias": -1},
    "symmetrical_triangle": {"cn": "對稱三角形", "bias": 0},
    "rising_wedge": {"cn": "上升楔形", "bias": -1},
    "falling_wedge": {"cn": "下降楔形", "bias": 1},
    "bull_flag": {"cn": "多頭旗形", "bias": 1},
    "bear_flag": {"cn": "空頭旗形", "bias": -1},
    "ascending_channel": {"cn": "上升通道", "bias": 1},
    "descending_channel": {"cn": "下降通道", "bias": -1},
    "rectangle_consolidation": {"cn": "箱型整理", "bias": 0},
    "cup_and_handle": {"cn": "杯柄型態", "bias": 1},
    "rounding_bottom": {"cn": "圓弧底", "bias": 1},
}

# Forward holding horizons (trading days)
SHORT_HORIZON = 5
CHART_HORIZON = 20
CHART_WINDOW = 60
TRANSACTION_COST = 0.001  # 0.1% round-trip slippage + commission
RANDOM_STATE = 42
