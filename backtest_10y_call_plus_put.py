"""10-Year (2016-2026) & 3-Year Strict OOS (2024-2026) Backtest:
Adding Long Put / Bear Put Spreads during SPY RED Gate (SPY < MA60 or SPY Bear Pattern)
on top of the Profit-Pool Call Engine (Cap 15%, Skim 25%)!

Tests:
  1. Baseline: 100% Stock Core B2 (5-slot)
  2. Call-Only Profit Pool (Cap 15%, Skim 25%, SPY>MA60) [Golden] & [CrossTF]
  3. Call + SPY Index Put (on SPY RED: Buy -65Δ SPY Put, 45/60 DTE)
  4. Call + SPY Index Bear Put Spread (on SPY RED: -65Δ/-25Δ SPY Put Spread)
  5. Call + SPY Put ONLY on SPY Chart Bear Pattern (10d trigger)
  6. Call + Mega-Cap Bearish Chart Pattern Puts (31 liquid US leaders, Bearish Chart + ML, on SPY RED)
  7. Pure Bearish Put Sleeve (100% Put test on SPY RED to verify standalone Put expectancy!)
"""
from __future__ import annotations

import logging
import warnings

import joblib
import numpy as np
import pandas as pd
from scipy.stats import norm

from analyze_ma_alignment_combos import _score_ml_probs
from backtest_10slot_portfolio import build_spy_gates
from backtest_10y_confluence_and_hybrid import START_10Y, _yearly_returns
from backtest_10y_macro_gate import CACHE_PATH
from backtest_10y_profit_pool import run_profit_pool_sim
from backtest_dual_track_exit import run_dual_track_portfolio
from backtest_rr_exits import compute_structural_sl
from config import CHART_PATTERNS, MODELS_DIR, OUTPUTS_DIR, RAW_DATA_DIR, VAL_END
from features import REGIME_FEATURE_COLS, add_base_features, compute_atr
from patterns_chart import scan_chart_patterns_for_df
from simulate_5k_account import Opt5KPos, SINGLE_FEE, SPREAD_FEE, SPREAD_RT_SLIP, _price_pos
from simulate_call_options import OPTION_RT_SPREAD, RISK_FREE_RATE, bs_call_price, strike_for_target_delta
from validate_sp500_and_ew import _equity_stats

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def bs_put_price(S: float, K: float, T: float, r: float, sigma: float) -> float:
    """Black-Scholes European Put price (with realistic +3% put IV skew)."""
    if T <= 1e-6:
        return max(K - S, 0.0)
    sigma = max(sigma + 0.03, 0.08)
    sqrt_t = np.sqrt(T)
    d1 = (np.log(S / K) + (r + 0.5 * sigma * sigma) * T) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t
    return float(max(K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1), 1e-4))


def put_strike_for_delta(S: float, T: float, r: float, sigma: float, abs_delta: float) -> float:
    """Solve strike K such that Put Delta = -abs_delta (so N(d1) = 1 - abs_delta)."""
    sigma = max(sigma + 0.03, 0.08)
    d1 = float(norm.ppf(np.clip(1.0 - abs_delta, 0.05, 0.95)))
    sqrt_t = np.sqrt(max(T, 1e-4))
    ln_s_k = d1 * sigma * sqrt_t - (r + 0.5 * sigma * sigma) * T
    return float(S / np.exp(ln_s_k))


def _price_put(S: float, k_long: float, k_short: float | None, T: float, iv: float) -> float:
    p_long = bs_put_price(S, k_long, T, RISK_FREE_RATE, iv)
    if k_short is None:
        return p_long
    p_short = bs_put_price(S, k_short, T, RISK_FREE_RATE, iv)
    return max(p_long - p_short, 0.01)


def run_call_and_put_sim(
    dates: pd.DatetimeIndex,
    panels: dict[str, pd.DataFrame],
    iv_panel: pd.DataFrame,
    spy_raw: pd.DataFrame,
    spy_gates: pd.DataFrame,
    spy_gt_ma60: pd.Series,
    eq_core_unit: pd.Series,
    cm_call: dict,
    sm_call: dict,
    cm_put: dict | None,
    put_mode: str = "none",         # "none", "spy_put", "spy_spread", "spy_pat_put", "stock_put", "stock_spread"
    profit_skim_pct: float = 0.25,
    max_opt_share: float = 0.15,
    initial_capital: float = 5_000.0,
    put_dte: int = 45,
) -> tuple[pd.Series, dict]:
    full_dates = panels["close"].index
    full_date_to_idx = {d: i for i, d in enumerate(full_dates)}
    low_arrays = {t: panels["low"][t].to_numpy(dtype=float) for t in panels["low"].columns}

    H = panels["high"].reindex(dates)
    L = panels["low"].reindex(dates)
    C = panels["close"].reindex(dates)
    A = panels["atr"].reindex(dates)
    IV = iv_panel.reindex(dates).ffill().fillna(0.30)

    spy_c_s = spy_raw["Close"].reindex(dates).ffill()
    spy_rv20 = spy_raw["Close"].pct_change().rolling(20, min_periods=10).std() * np.sqrt(252.0)
    spy_iv_s = (spy_rv20 * 1.15).clip(lower=0.12, upper=0.90).reindex(dates).ffill().fillna(0.20)
    spy_atr_s = compute_atr(spy_raw, 14).reindex(dates).ffill()

    gates = spy_gates.reindex(dates).fillna(False)
    macro_ok = spy_gt_ma60.reindex(dates).fillna(False)
    r_core = eq_core_unit.reindex(dates).pct_change().fillna(0.0).to_numpy(dtype=float)

    core_val = initial_capital
    opt_cash = 0.0
    core_month_start = core_val
    call_pos: dict[str, Opt5KPos] = {}
    put_pos: dict[str, dict] = {}
    eq_dollars = np.full(len(dates), initial_capital, dtype=float)

    call_rets, put_rets = [], []

    for i, dt in enumerate(dates):
        if i > 0:
            core_val *= (1.0 + r_core[i])

        spy_s_bear = bool(gates.at[dt, "spy_short_bear"])
        spy_c_bear = bool(gates.at[dt, "spy_chart_bear"])
        is_macro_green = bool(macro_ok.at[dt])
        call_allowed = (not spy_c_bear) and is_macro_green
        if put_mode == "spy_pat_put":
            put_allowed = spy_c_bear
        else:
            put_allowed = (not is_macro_green) or spy_c_bear

        # 1) Mark-to-market & exit Calls
        if i > 0:
            to_close = []
            for tk, pos in call_pos.items():
                curr_h, curr_c, curr_iv = float(H.at[dt, tk]), float(C.at[dt, tk]), float(IV.at[dt, tk])
                if not (np.isfinite(curr_c) and curr_c > 0):
                    continue
                pos.days_held += 1
                cal_dte = (pos.expiry_date - dt).days
                pos.curr_px = _price_pos(curr_c, pos.k_long, pos.k_short, max(cal_dte, 0) / 365.0, curr_iv)
                eff_sl = pos.sl_stock_px if not pos.is_runner else max(pos.sl_stock_px, pos.best_stock_px - pos.trail_atr * pos.entry_atr)
                ex = (curr_c <= eff_sl) or (cal_dte <= 7)
                if (not ex) and (not pos.is_runner) and (curr_c >= pos.entry_stock_px + pos.runner_threshold_r * pos.risk_r):
                    pos.is_runner = True
                    pos.sl_stock_px = max(pos.sl_stock_px, pos.entry_stock_px)
                if (not ex) and pos.is_spread and pos.k_short is not None and pos.curr_px >= 0.80 * max(pos.k_short - pos.k_long, 0.5):
                    ex = True
                if (not ex) and (not pos.is_runner) and (pos.days_held >= pos.stagnation_days):
                    ex = True
                if (not ex) and (pos.days_held >= pos.max_runner_days):
                    ex = True
                pos.best_stock_px = max(pos.best_stock_px, curr_h)
                if ex:
                    hs = 0.5 * (SPREAD_RT_SLIP if pos.is_spread else OPTION_RT_SPREAD)
                    fee = SPREAD_FEE if pos.is_spread else SINGLE_FEE
                    proc = max(pos.contracts * 100.0 * pos.curr_px * (1.0 - hs) - pos.contracts * fee, 0.0)
                    cost = pos.contracts * 100.0 * pos.entry_px * (1.0 + hs) + pos.contracts * fee
                    opt_cash += proc
                    call_rets.append(proc / cost - 1.0)
                    to_close.append(tk)
            for tk in to_close:
                del call_pos[tk]

            # 2) Mark-to-market & exit Puts
            p_close = []
            for tk, pp in put_pos.items():
                if tk == "SPY":
                    curr_c = float(spy_c_s.at[dt])
                    curr_iv = float(spy_iv_s.at[dt])
                else:
                    curr_c = float(C.at[dt, tk])
                    curr_iv = float(IV.at[dt, tk])
                if not (np.isfinite(curr_c) and curr_c > 0):
                    continue
                pp["days_held"] += 1
                cal_dte = (pp["expiry_date"] - dt).days
                pp["curr_px"] = _price_put(curr_c, pp["k_long"], pp["k_short"], max(cal_dte, 0) / 365.0, curr_iv)
                pp["best_low"] = min(pp["best_low"], curr_c)

                # Exit Put when: SPY reclaims MA60 & Green (regime flipped!), OR stock breaks above SL, OR 20d stagnation, OR 7 DTE, OR +80% spread TP
                ex = (cal_dte <= 7) or (curr_c >= pp["sl_px"]) or (pp["days_held"] >= 20)
                if tk == "SPY" and call_allowed and pp["days_held"] >= 3:
                    ex = True
                if (not ex) and pp["is_spread"] and pp["k_short"] is not None:
                    max_w = max(pp["k_long"] - pp["k_short"], 0.5)
                    if pp["curr_px"] >= 0.75 * max_w:
                        ex = True
                if (not ex) and (not pp["is_spread"]) and (pp["curr_px"] >= pp["entry_px"] * 1.80):
                    ex = True  # Take +80% profit on single Put before V-rebound eats it!

                if ex:
                    hs = 0.5 * (SPREAD_RT_SLIP if pp["is_spread"] else OPTION_RT_SPREAD)
                    fee = SPREAD_FEE if pp["is_spread"] else SINGLE_FEE
                    proc = max(pp["contracts"] * 100.0 * pp["curr_px"] * (1.0 - hs) - pp["contracts"] * fee, 0.0)
                    cost = pp["contracts"] * 100.0 * pp["entry_px"] * (1.0 + hs) + pp["contracts"] * fee
                    opt_cash += proc
                    put_rets.append(proc / cost - 1.0)
                    p_close.append(tk)
            for tk in p_close:
                del put_pos[tk]

        # 3) Month-start Profit-Pool Skim & Cap Lock
        opt_mv = sum(p.contracts * 100.0 * p.curr_px for p in call_pos.values()) + sum(p["contracts"] * 100.0 * p["curr_px"] for p in put_pos.values())
        if i > 0 and dates[i].month != dates[i - 1].month:
            total_eq = core_val + opt_cash + opt_mv
            opt_tot = opt_cash + opt_mv
            cap_opt = total_eq * max_opt_share
            if opt_tot > cap_opt:
                excess = min(opt_tot - cap_opt, opt_cash)
                core_val += excess
                opt_cash -= excess
            elif (core_val > core_month_start) and (opt_tot < cap_opt):
                skim = min((core_val - core_month_start) * profit_skim_pct, cap_opt - opt_tot)
                if skim > 0:
                    core_val -= skim
                    opt_cash += skim
            core_month_start = core_val

        # 4) Open Calls on GREEN Gate
        opt_sleeve_eq = opt_cash + sum(p.contracts * 100.0 * p.curr_px for p in call_pos.values()) + sum(p["contracts"] * 100.0 * p["curr_px"] for p in put_pos.values())
        slot_budget = opt_sleeve_eq / 2.0
        full_i = full_date_to_idx[dt]

        if call_allowed and len(call_pos) < 2 and opt_cash >= 50.0:
            for leg, cmap, pk in [("chart_long", cm_call, "chart_pattern"), ("short_long", sm_call, "short_pattern")]:
                if leg == "short_long" and spy_s_bear:
                    continue
                if dt not in cmap:
                    continue
                for row in cmap[dt]:
                    if len(call_pos) >= 2 or opt_cash < 50.0:
                        break
                    tk = row["ticker"]
                    if tk in call_pos:
                        continue
                    px, atr, iv = float(C.at[dt, tk]), float(A.at[dt, tk]), float(IV.at[dt, tk])
                    if not (np.isfinite(px) and np.isfinite(atr) and np.isfinite(iv) and px > 0 and atr > 0):
                        continue
                    T0 = 60.0 / 365.0
                    kl = strike_for_target_delta(px, T0, RISK_FREE_RATE, iv, 0.65)
                    ks_c = strike_for_target_delta(px, T0, RISK_FREE_RATE, iv, 0.25)
                    avail = min(opt_cash, slot_budget * 1.15)
                    p_s = bs_call_price(px, kl, T0, RISK_FREE_RATE, iv)
                    c_s = 100.0 * p_s * (1.0 + 0.5 * OPTION_RT_SPREAD) + SINGLE_FEE
                    chosen_sp, epx, ks_u, cost1 = False, 0.0, None, 1e9
                    if p_s > 0.10 and c_s <= avail:
                        epx, cost1 = p_s, c_s
                    elif ks_c > kl * 1.01:
                        p_sp = _price_pos(px, kl, ks_c, T0, iv)
                        c_sp = 100.0 * p_sp * (1.0 + 0.5 * SPREAD_RT_SLIP) + SPREAD_FEE
                        if p_sp > 0.15 and c_sp <= avail:
                            chosen_sp, epx, ks_u, cost1 = True, p_sp, ks_c, c_sp
                    if epx == 0.0:
                        continue
                    nc = int(avail // cost1)
                    if nc < 1:
                        continue
                    opt_cash -= nc * cost1
                    pat = row[pk]
                    sl_p = compute_structural_sl(pat, leg, px, atr, low_arrays[tk], full_i)
                    call_pos[tk] = Opt5KPos(
                        ticker=tk, leg=leg, is_spread=chosen_sp, contracts=nc,
                        entry_stock_px=px, entry_px=epx, curr_px=epx, k_long=kl, k_short=ks_u,
                        expiry_date=dt + pd.Timedelta(days=60), entry_atr=atr,
                        risk_r=max(px - sl_p, px * 0.02), sl_stock_px=sl_p,
                        stagnation_days=40 if leg == "chart_long" else 7,
                        runner_threshold_r=1.5 if leg == "chart_long" else 1.0,
                        max_runner_days=60 if leg == "chart_long" else 20, trail_atr=2.5, best_stock_px=px,
                    )

        # 5) Open Puts on RED Gate (only when put_mode != "none")
        if put_mode != "none" and put_allowed and len(put_pos) < 1 and opt_cash >= 50.0:
            T0 = put_dte / 365.0
            avail = min(opt_cash, opt_sleeve_eq * 0.50)
            if put_mode in ("spy_put", "spy_spread", "spy_pat_put"):
                px = float(spy_c_s.at[dt])
                iv = float(spy_iv_s.at[dt])
                atr = float(spy_atr_s.at[dt])
                kl = put_strike_for_delta(px, T0, RISK_FREE_RATE, iv, 0.55)
                ks_c = put_strike_for_delta(px, T0, RISK_FREE_RATE, iv, 0.25)
                chosen_sp, epx, ks_u, cost1 = False, 0.0, None, 1e9
                if put_mode != "spy_spread":
                    p_s = bs_put_price(px, kl, T0, RISK_FREE_RATE, iv)
                    c_s = 100.0 * p_s * (1.0 + 0.5 * OPTION_RT_SPREAD) + SINGLE_FEE
                    if p_s > 0.10 and c_s <= avail:
                        epx, cost1 = p_s, c_s
                if epx == 0.0 and kl > ks_c * 1.01:
                    p_sp = _price_put(px, kl, ks_c, T0, iv)
                    c_sp = 100.0 * p_sp * (1.0 + 0.5 * SPREAD_RT_SLIP) + SPREAD_FEE
                    if p_sp > 0.15 and c_sp <= avail:
                        chosen_sp, epx, ks_u, cost1 = True, p_sp, ks_c, c_sp
                if epx > 0 and avail >= cost1:
                    nc = int(avail // cost1)
                    if nc >= 1:
                        opt_cash -= nc * cost1
                        put_pos["SPY"] = {
                            "is_spread": chosen_sp, "contracts": nc, "entry_px": epx, "curr_px": epx,
                            "k_long": kl, "k_short": ks_u, "expiry_date": dt + pd.Timedelta(days=put_dte),
                            "sl_px": px + 2.0 * atr, "best_low": px, "days_held": 0,
                        }
            elif put_mode in ("stock_put", "stock_spread") and cm_put and dt in cm_put:
                for row in cm_put[dt]:
                    tk = row["ticker"]
                    if tk in put_pos or tk not in C.columns:
                        continue
                    px, atr, iv = float(C.at[dt, tk]), float(A.at[dt, tk]), float(IV.at[dt, tk])
                    if not (np.isfinite(px) and np.isfinite(atr) and np.isfinite(iv) and px > 0 and atr > 0):
                        continue
                    kl = put_strike_for_delta(px, T0, RISK_FREE_RATE, iv, 0.60)
                    ks_c = put_strike_for_delta(px, T0, RISK_FREE_RATE, iv, 0.25)
                    chosen_sp, epx, ks_u, cost1 = False, 0.0, None, 1e9
                    if put_mode == "stock_put":
                        p_s = bs_put_price(px, kl, T0, RISK_FREE_RATE, iv)
                        c_s = 100.0 * p_s * (1.0 + 0.5 * OPTION_RT_SPREAD) + SINGLE_FEE
                        if p_s > 0.10 and c_s <= avail:
                            epx, cost1 = p_s, c_s
                    if epx == 0.0 and kl > ks_c * 1.01:
                        p_sp = _price_put(px, kl, ks_c, T0, iv)
                        c_sp = 100.0 * p_sp * (1.0 + 0.5 * SPREAD_RT_SLIP) + SPREAD_FEE
                        if p_sp > 0.15 and c_sp <= avail:
                            chosen_sp, epx, ks_u, cost1 = True, p_sp, ks_c, c_sp
                    if epx > 0 and avail >= cost1:
                        nc = int(avail // cost1)
                        if nc >= 1:
                            opt_cash -= nc * cost1
                            put_pos[tk] = {
                                "is_spread": chosen_sp, "contracts": nc, "entry_px": epx, "curr_px": epx,
                                "k_long": kl, "k_short": ks_u, "expiry_date": dt + pd.Timedelta(days=put_dte),
                                "sl_px": px * 1.08, "best_low": px, "days_held": 0,
                            }
                            break

        opt_mv_end = sum(p.contracts * 100.0 * p.curr_px for p in call_pos.values()) + sum(p["contracts"] * 100.0 * p["curr_px"] for p in put_pos.values())
        eq_dollars[i] = max(core_val + opt_cash + opt_mv_end, 1.0)

    eq_s = pd.Series(eq_dollars, index=dates)
    st = _equity_stats(eq_s / initial_capital)
    st["final_dollars"] = round(float(eq_s.iloc[-1]), 2)
    st["call_trd"] = len(call_rets)
    st["put_trd"] = len(put_rets)
    st["put_win"] = round(float(np.mean(np.array(put_rets) > 0)) * 100.0, 1) if put_rets else 0.0
    st["put_avg"] = round(float(np.mean(put_rets)) * 100.0, 1) if put_rets else 0.0
    return eq_s, st


def main() -> None:
    spy_gates = build_spy_gates()
    spy_raw = pd.read_csv(RAW_DATA_DIR / "SPY.csv", index_col=0, parse_dates=True)
    all_dates = spy_gates.index[spy_gates.index >= START_10Y]
    oos_dates = spy_gates.index[spy_gates.index > pd.Timestamp(VAL_END)]
    spy_c = spy_raw["Close"]
    spy_gt_ma60 = (spy_c > spy_c.rolling(60, min_periods=60).mean()).reindex(spy_gates.index).fillna(False)

    b = pd.read_pickle(CACHE_PATH)
    panel_dfs, iv_panel, c_all, s_all = b["panel_dfs"], b["iv_panel"], b["c_all"].copy(), b["s_all"].copy()

    chart_meta_500 = joblib.load(MODELS_DIR / "sp500_chart_pattern_return_meta.joblib")
    chart_meta_31 = joblib.load(MODELS_DIR / "chart_pattern_return_meta.joblib")
    short_meta_500 = joblib.load(MODELS_DIR / "sp500_short_term_return_meta.joblib")
    short_meta_31 = joblib.load(MODELS_DIR / "short_term_return_meta.joblib")

    c_all["ml_b2"] = _score_ml_probs(c_all, chart_meta_500, "chart_pattern", "chart_bias")
    c_all["ml_a1"] = _score_ml_probs(c_all, chart_meta_31, "chart_pattern", "chart_bias")
    s_all["ml_b2"] = _score_ml_probs(s_all, short_meta_500, "short_pattern", "short_bias")
    s_all["ml_a1"] = _score_ml_probs(s_all, short_meta_31, "short_pattern", "short_bias")

    def _m(cp, sp):
        cm = {pd.Timestamp(dt): g.sort_values("rank_score", ascending=False)[["ticker", "chart_pattern", "ma_regime", "ml_prob", "rank_score"]].to_dict("records") for dt, g in cp.groupby("date")} if not cp.empty else {}
        sm = {pd.Timestamp(dt): g.sort_values("rank_score", ascending=False)[["ticker", "short_pattern", "ma_regime", "ml_prob", "rank_score"]].to_dict("records") for dt, g in sp.groupby("date")} if not sp.empty else {}
        return cm, sm

    ma = 0.15 * c_all["ma_regime"].isin(["neutral_ma", "bear_ma"]).astype(int)
    cp_b2 = c_all.copy(); cp_b2["ml_prob"] = cp_b2["ml_b2"]; cp_b2["rank_score"] = cp_b2["ml_b2"] + ma
    sp_b2 = s_all.copy(); sp_b2["ml_prob"] = sp_b2["ml_b2"]; sp_b2["rank_score"] = sp_b2["ml_b2"]
    cm_b2, sm_b2 = _m(cp_b2, sp_b2)

    cp_a1 = c_all.copy(); cp_a1["ml_prob"] = cp_a1["ml_a1"]; cp_a1["rank_score"] = cp_a1["ml_a1"] + ma
    sp_a1 = s_all.copy(); sp_a1["ml_prob"] = sp_a1["ml_a1"]; sp_a1["rank_score"] = sp_a1["ml_a1"]
    cp_gd = cp_a1[~cp_a1["is_trap"]].copy(); cp_gd["rank_score"] += 0.05 * cp_gd["is_golden"].astype(float)
    cm_gd, sm_gd = _m(cp_gd, sp_a1)
    cp_ct = cp_a1[cp_a1["is_cross_5d"] & (~cp_a1["is_trap"])].copy(); cp_ct["rank_score"] += 0.05 * cp_ct["is_golden"].astype(float)
    cm_ct, _ = _m(cp_ct, sp_a1.iloc[0:0].copy())

    # Scan 31 mega-cap US stocks for Bearish Chart Patterns (for stock Put test)
    logger.info("Scanning 31 mega-cap stocks for 10-year bearish chart patterns (for Stock Puts)...")
    bear_rows = []
    for csv_f in sorted(RAW_DATA_DIR.glob("*.csv")):
        tk = csv_f.stem
        if tk in ("SPY", "QQQ"):
            continue
        raw = pd.read_csv(csv_f, index_col=0, parse_dates=True)
        if len(raw) < 250 or tk not in panel_dfs["close"].columns:
            continue
        feat = add_base_features(raw, spy_df=spy_raw)
        pos10 = np.where(feat.index >= START_10Y)[0]
        if len(pos10) == 0:
            continue
        cdf = scan_chart_patterns_for_df(feat, ticker=tk, stride=3, min_history=max(200, int(pos10[0])))
        cb = cdf[cdf["chart_bias"] == -1].copy()
        if not cb.empty:
            cb["date"] = pd.to_datetime(cb["date"])
            c = raw["Close"]
            ma20, ma60, ma120 = c.rolling(20).mean(), c.rolling(60).mean(), c.rolling(120).mean()
            mreg = pd.Series(np.where((ma20 > ma60) & (ma60 > ma120), "bull_ma", np.where((ma120 > ma60) & (ma60 > ma20), "bear_ma", "neutral_ma")), index=raw.index)
            rs = feat[REGIME_FEATURE_COLS].copy(); rs["ma_regime"] = mreg; rs["date"] = rs.index
            cb = cb.merge(rs, on="date", how="left")
            bear_rows.append(cb)

    cm_put_stk = {}
    if bear_rows:
        cb_all = pd.concat(bear_rows, ignore_index=True)
        # Prefer bearish patterns in bull_ma / neutral_ma (top breakdowns, not oversold bear_ma traps!)
        cb_all["ml_prob"] = _score_ml_probs(cb_all, chart_meta_31, "chart_pattern", "chart_bias")
        cb_all["rank_score"] = cb_all["ml_prob"] + 0.15 * cb_all["ma_regime"].isin(["bull_ma", "neutral_ma"]).astype(int)
        cm_put_stk = {pd.Timestamp(dt): g.sort_values("rank_score", ascending=False)[["ticker", "chart_pattern", "ma_regime", "ml_prob", "rank_score"]].to_dict("records") for dt, g in cb_all.groupby("date")}

    kw = dict(close_only_sl=True, stagnation_days_chart=40, runner_r=1.5, tp_r=None, trail_atr=2.5)
    eq10_c, _ = run_dual_track_portfolio(all_dates, panel_dfs, spy_gates, cm_b2, sm_b2, use_spy_gate=False, max_slots=5, **kw)
    eq3_c, _ = run_dual_track_portfolio(oos_dates, panel_dfs, spy_gates, cm_b2, sm_b2, use_spy_gate=False, max_slots=5, **kw)

    tests = [
        ("1. Call-Only [Golden, Cap15%]", cm_gd, sm_gd, None, "none"),
        ("2. Call[Golden] + SPY Single Put (SPY<MA60/Bear)", cm_gd, sm_gd, None, "spy_put"),
        ("3. Call[Golden] + SPY Bear Put Spread (SPY<MA60/Bear)", cm_gd, sm_gd, None, "spy_spread"),
        ("4. Call[Golden] + SPY Put ONLY on SPY Bear Pattern", cm_gd, sm_gd, None, "spy_pat_put"),
        ("5. Call[Golden] + Stock Bear Put (31 Leaders, SPY RED)", cm_gd, sm_gd, cm_put_stk, "stock_put"),
        ("6. Call[Golden] + Stock Bear Spread (31 Leaders, SPY RED)", cm_gd, sm_gd, cm_put_stk, "stock_spread"),
        ("7. Call-Only [CrossTF, Cap15%]", cm_ct, {}, None, "none"),
        ("8. Call[CrossTF] + SPY Bear Put Spread (SPY RED)", cm_ct, {}, None, "spy_spread"),
        ("9. Call[CrossTF] + Stock Bear Spread (31 Leaders, SPY RED)", cm_ct, {}, cm_put_stk, "stock_spread"),
    ]

    r10, r3 = [], []
    for nm, cmc, smc, cmp_, pmode in tests:
        _, s10 = run_call_and_put_sim(all_dates, panel_dfs, iv_panel, spy_raw, spy_gates, spy_gt_ma60, eq10_c, cmc, smc, cmp_, put_mode=pmode)
        _, s3 = run_call_and_put_sim(oos_dates, panel_dfs, iv_panel, spy_raw, spy_gates, spy_gt_ma60, eq3_c, cmc, smc, cmp_, put_mode=pmode)
        r10.append({"Strategy": nm, "Call/Put": f"{s10['call_trd']}/{s10['put_trd']}", "PutWin%": s10["put_win"], "PutAvg%": s10["put_avg"], "Ann10Y%": s10["ann_ret_pct"], "Shp10Y": s10["sharpe"], "DD10Y%": s10["max_dd_pct"], "Calmar": s10["calmar"], "End10Y": f"${s10['final_dollars']:,.0f}"})
        r3.append({"Strategy": nm, "Call/Put": f"{s3['call_trd']}/{s3['put_trd']}", "PutWin%": s3["put_win"], "PutAvg%": s3["put_avg"], "AnnOOS%": s3["ann_ret_pct"], "ShpOOS": s3["sharpe"], "DDOOS%": s3["max_dd_pct"], "Calmar": s3["calmar"], "EndOOS": f"${s3['final_dollars']:,.0f}"})

    print("\n=== 10-YEAR FULL CYCLE (2016-2026, $5,000 START): CALL-ONLY vs CALL + PUT ===")
    print(pd.DataFrame(r10).to_string(index=False))
    print("\n=== 3-YEAR STRICT OOS (2024-2026, $5,000 START): CALL-ONLY vs CALL + PUT ===")
    print(pd.DataFrame(r3).to_string(index=False))


if __name__ == "__main__":
    main()
