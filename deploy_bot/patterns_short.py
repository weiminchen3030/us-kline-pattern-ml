"""Vectorized detector and labeler for 18 classic short-term candlestick patterns."""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import SHORT_TERM_PATTERNS


def detect_short_term_patterns(df: pd.DataFrame) -> pd.DataFrame:
    """Detect 18 short-term candlestick patterns on a feature-enriched OHLCV DataFrame.

    Adds boolean columns `pat_<name>` and a single primary label `short_pattern`
    (with 3-bar > 2-bar > 1-bar priority).
    """
    out = df.copy()
    o, h, l, c = out["Open"], out["High"], out["Low"], out["Close"]
    body = c - o
    abs_body = body.abs()

    o1, h1, l1, c1 = o.shift(1), h.shift(1), l.shift(1), c.shift(1)
    o2, c2 = o.shift(2), c.shift(2)
    body1, abs_body1 = body.shift(1), abs_body.shift(1)
    ret5_1 = out["ret_5d"].shift(1)
    atr = out["atr_14"].clip(lower=1e-9)

    br = out["body_ratio"]
    abr = out["abs_body_ratio"]
    usr = out["upper_shadow_ratio"]
    lsr = out["lower_shadow_ratio"]
    ratr = out["range_atr"]

    br1, abr1, usr1, lsr1, ratr1 = (
        out["body_ratio_lag1"],
        out["abs_body_ratio_lag1"],
        out["upper_shadow_ratio_lag1"],
        out["lower_shadow_ratio_lag1"],
        out["range_atr_lag1"],
    )
    br2, usr2, lsr2, ratr2 = (
        out["body_ratio_lag2"],
        out["upper_shadow_ratio_lag2"],
        out["lower_shadow_ratio_lag2"],
        out["range_atr_lag2"],
    )

    pos20 = out["pos_in_20d"]
    downtrend = (out["ret_5d"] < -0.012) | (pos20 < 0.35)
    uptrend = (out["ret_5d"] > 0.012) | (pos20 > 0.65)
    mid1 = 0.5 * (o1 + c1)
    mid2 = 0.5 * (o2 + c2)

    # --- 1-bar patterns (6) ---
    # 1. Hammer (錘子線)
    hammer = downtrend & (abr <= 0.35) & (lsr >= 0.55) & (usr <= 0.16) & (ratr >= 0.60)
    # 2. Inverted Hammer (倒錘子線)
    inverted_hammer = downtrend & (abr <= 0.35) & (usr >= 0.55) & (lsr <= 0.16) & (ratr >= 0.60)
    # 3. Shooting Star (流星線)
    shooting_star = uptrend & (abr <= 0.35) & (usr >= 0.55) & (lsr <= 0.16) & (ratr >= 0.60)
    # 4. Hanging Man (上吊線)
    hanging_man = uptrend & (abr <= 0.35) & (lsr >= 0.55) & (usr <= 0.16) & (ratr >= 0.60)
    # 5. Doji (十字星)
    doji = (abr <= 0.08) & (usr >= 0.22) & (lsr >= 0.22) & (ratr >= 0.50)
    # 6. Bullish Marubozu (光頭光腳大陽線)
    bullish_marubozu = (br >= 0.88) & (usr <= 0.06) & (lsr <= 0.06) & (ratr >= 1.05)

    # --- 2-bar patterns (8) ---
    # 7. Bullish Engulfing (多頭吞噬)
    bullish_engulfing = (
        ((ret5_1 < 0.0) | (pos20 < 0.45))
        & (body1 < 0) & (abr1 >= 0.25)
        & (body > 0) & (abr >= 0.48)
        & (o <= c1 * 1.003) & (c >= o1 * 0.997)
        & (abs_body >= 1.05 * abs_body1) & (ratr >= 0.70)
    )
    # 8. Bearish Engulfing (空頭吞噬)
    bearish_engulfing = (
        ((ret5_1 > 0.0) | (pos20 > 0.55))
        & (body1 > 0) & (abr1 >= 0.25)
        & (body < 0) & (abr >= 0.48)
        & (o >= c1 * 0.997) & (c <= o1 * 1.003)
        & (abs_body >= 1.05 * abs_body1) & (ratr >= 0.70)
    )
    # 9. Bullish Harami (多頭母子線)
    bullish_harami = (
        ((ret5_1 < 0.0) | (pos20 < 0.45))
        & (br1 <= -0.45) & (ratr1 >= 0.75)
        & (body > 0) & (abs_body <= 0.60 * abs_body1)
        & (o >= c1 * 0.998) & (c <= o1 * 1.002)
    )
    # 10. Bearish Harami (空頭母子線)
    bearish_harami = (
        ((ret5_1 > 0.0) | (pos20 > 0.55))
        & (br1 >= 0.45) & (ratr1 >= 0.75)
        & (body < 0) & (abs_body <= 0.60 * abs_body1)
        & (o <= c1 * 1.002) & (c >= o1 * 0.998)
    )
    # 11. Piercing Line (貫穿線 / 曙光初現)
    piercing_line = (
        ((ret5_1 < 0.0) | (pos20 < 0.40))
        & (br1 <= -0.45) & (ratr1 >= 0.75)
        & (br >= 0.45) & (ratr >= 0.75)
        & (o < c1) & (c > mid1) & (c < o1)
    )
    # 12. Dark Cloud Cover (烏雲蓋頂)
    dark_cloud_cover = (
        ((ret5_1 > 0.0) | (pos20 > 0.60))
        & (br1 >= 0.45) & (ratr1 >= 0.75)
        & (br <= -0.45) & (ratr >= 0.75)
        & (o > c1) & (c < mid1) & (c > o1)
    )
    # 13. Tweezer Bottom (鑷子底)
    tweezer_bottom = (
        ((ret5_1 < 0.0) | (pos20 < 0.35))
        & (body1 < 0) & (body > 0)
        & ((l - l1).abs() <= 0.08 * atr)
        & (ratr1 >= 0.55) & (ratr >= 0.55)
    )
    # 14. Tweezer Top (鑷子頂)
    tweezer_top = (
        ((ret5_1 > 0.0) | (pos20 > 0.65))
        & (body1 > 0) & (body < 0)
        & ((h - h1).abs() <= 0.08 * atr)
        & (ratr1 >= 0.55) & (ratr >= 0.55)
    )

    # --- 3-bar patterns (4) ---
    # 15. Morning Star (晨星)
    morning_star = (
        (br2 <= -0.42) & (ratr2 >= 0.65)
        & (abr1 <= 0.32) & (br >= 0.42)
        & (c >= mid2) & (pos20.shift(2) < 0.50)
    )
    # 16. Evening Star (夜星)
    evening_star = (
        (br2 >= 0.42) & (ratr2 >= 0.65)
        & (abr1 <= 0.32) & (br <= -0.42)
        & (c <= mid2) & (pos20.shift(2) > 0.50)
    )
    # 17. Three White Soldiers (紅三兵)
    three_white_soldiers = (
        (br >= 0.45) & (br1 >= 0.45) & (br2 >= 0.45)
        & (c > c1) & (c1 > c2) & (o >= o1) & (o1 >= o2)
        & (usr <= 0.30) & (usr1 <= 0.30) & (usr2 <= 0.30)
    )
    # 18. Three Black Crows (三隻烏鴉)
    three_black_crows = (
        (br <= -0.45) & (br1 <= -0.45) & (br2 <= -0.45)
        & (c < c1) & (c1 < c2) & (o <= o1) & (o1 <= o2)
        & (lsr <= 0.30) & (lsr1 <= 0.30) & (lsr2 <= 0.30)
    )

    # Ordered highest priority -> lowest priority (3-bar > 2-bar > 1-bar)
    flags = {
        "morning_star": morning_star,
        "evening_star": evening_star,
        "three_white_soldiers": three_white_soldiers,
        "three_black_crows": three_black_crows,
        "piercing_line": piercing_line,
        "dark_cloud_cover": dark_cloud_cover,
        "bullish_engulfing": bullish_engulfing,
        "bearish_engulfing": bearish_engulfing,
        "bullish_harami": bullish_harami,
        "bearish_harami": bearish_harami,
        "tweezer_bottom": tweezer_bottom,
        "tweezer_top": tweezer_top,
        "bullish_marubozu": bullish_marubozu,
        "hammer": hammer,
        "inverted_hammer": inverted_hammer,
        "shooting_star": shooting_star,
        "hanging_man": hanging_man,
        "doji": doji,
    }

    label = pd.Series("none", index=out.index, dtype="object")
    for name in reversed(list(flags.keys())):
        cond = flags[name].fillna(False)
        out[f"pat_{name}"] = cond.astype(int)
        label = np.where(cond, name, label)

    out["short_pattern"] = label
    out["short_bias"] = out["short_pattern"].map(
        lambda x: SHORT_TERM_PATTERNS[x]["bias"] if x in SHORT_TERM_PATTERNS else 0
    )
    return out
