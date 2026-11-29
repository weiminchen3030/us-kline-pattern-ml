"""Live US stock K-line pattern scanner using LightGBM + PyTorch 1D-CNN Ensemble & Return Meta-Models.

Usage:
    python predict_latest.py NVDA AAPL TSLA MSFT SPY --plot
"""

from __future__ import annotations

import sys
from pathlib import Path

_PT_PKG = Path(__file__).resolve().parent / "pt_pkg"
if _PT_PKG.exists() and str(_PT_PKG) not in sys.path:
    sys.path.insert(0, str(_PT_PKG))

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import (
    CHART_PATTERNS,
    CHART_WINDOW,
    MODELS_DIR,
    PLOTS_DIR,
    SHORT_TERM_PATTERNS,
)
from data_loader import fetch_ticker
from features import add_base_features
from patterns_chart import extract_window_features_and_label
from patterns_short import detect_short_term_patterns
from visualize_all_patterns import add_ma_columns, add_ma_figure_legend, draw_candlesticks, _draw_chart_overlay, _set_date_xticks


def _predict_meta_prob(meta_bundle: dict, row_dict: dict, pattern_name: str, bias: int) -> float:
    feat_cols = meta_bundle["feature_cols"]
    x = np.zeros((1, len(feat_cols)), dtype=float)
    pat_col = f"pat_{pattern_name}"
    bias_col = meta_bundle["bias_col"]
    for i, c in enumerate(feat_cols):
        if c == pat_col:
            x[0, i] = 1.0
        elif c == bias_col:
            x[0, i] = float(bias)
        elif c in row_dict:
            val = row_dict[c]
            x[0, i] = 0.0 if (val is None or not np.isfinite(val)) else float(val)
    return float(meta_bundle["model"].predict_proba(x)[0, 1])


def _load_cnn_if_available():
    pt_path = MODELS_DIR / "chart_pattern_cnn.pt"
    pre_path = MODELS_DIR / "chart_pattern_cnn_preproc.joblib"
    if not (pt_path.exists() and pre_path.exists()):
        return None
    try:
        import torch
        from train_chart_cnn import MultiScaleChartNet

        ckpt = torch.load(pt_path, map_location="cpu", weights_only=False)
        pre = joblib.load(pre_path)
        model = MultiScaleChartNet(ckpt["in_ch"], ckpt["tab_dim"], ckpt["num_classes"])
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        return {"model": model, "ckpt": ckpt, "pre": pre}
    except Exception:
        return None


def scan_tickers(tickers: list[str], save_plot: bool = False) -> pd.DataFrame:
    short_clf = joblib.load(MODELS_DIR / "short_term_pattern_clf.joblib")
    chart_clf = joblib.load(MODELS_DIR / "chart_pattern_pattern_clf.joblib")
    short_meta = joblib.load(MODELS_DIR / "short_term_return_meta.joblib")
    chart_meta = joblib.load(MODELS_DIR / "chart_pattern_return_meta.joblib")
    cnn_bundle = _load_cnn_if_available()

    spy_df = fetch_ticker("SPY")
    results = []
    plot_items = []

    for t in tickers:
        try:
            raw = fetch_ticker(t.upper())
        except Exception as exc:
            print(f"[WARN] Could not fetch {t}: {exc}")
            continue

        feat_df = add_ma_columns(add_base_features(raw, spy_df=spy_df))
        short_df = detect_short_term_patterns(feat_df)
        latest = short_df.iloc[-1]
        latest_date = short_df.index[-1].strftime("%Y-%m-%d")
        latest_close = float(latest["Close"])

        # --- Short-Term ML Classification ---
        xs = np.array(
            [0.0 if pd.isna(latest[c]) or not np.isfinite(latest[c]) else float(latest[c]) for c in short_clf["feature_cols"]],
            dtype=float,
        ).reshape(1, -1)
        s_probs = short_clf["model"].predict_proba(xs)[0]
        s_top_idx = int(np.argmax(s_probs))
        s_pred = str(short_clf["label_encoder"].inverse_transform([s_top_idx])[0])
        s_conf = float(s_probs[s_top_idx])

        recent_short = short_df.iloc[-5:]
        recent_non_none = recent_short[recent_short["short_pattern"] != "none"]
        s_recent = (
            f"{recent_non_none.iloc[-1]['short_pattern']} ({recent_non_none.index[-1].strftime('%m-%d')})"
            if not recent_non_none.empty
            else "none"
        )

        s_win_prob = np.nan
        s_signal = "HOLD"
        if s_pred in SHORT_TERM_PATTERNS and SHORT_TERM_PATTERNS[s_pred]["bias"] != 0:
            bias = SHORT_TERM_PATTERNS[s_pred]["bias"]
            s_win_prob = _predict_meta_prob(short_meta, latest.to_dict(), s_pred, bias)
            if s_win_prob >= short_meta["threshold"]:
                s_signal = "LONG (5d)" if bias > 0 else "SHORT (5d)"
            else:
                s_signal = "FILTERED_OUT"

        # --- Chart Pattern Classification (CNN + LightGBM Ensemble when available) ---
        win = feat_df.iloc[-CHART_WINDOW:]
        c_feats, _ = extract_window_features_and_label(
            win["High"].to_numpy(dtype=float),
            win["Low"].to_numpy(dtype=float),
            win["Close"].to_numpy(dtype=float),
            win["Volume"].to_numpy(dtype=float),
        )
        xc = np.array(
            [0.0 if not np.isfinite(c_feats.get(c, 0.0)) else float(c_feats.get(c, 0.0)) for c in chart_clf["feature_cols"]],
            dtype=float,
        ).reshape(1, -1)
        c_probs = chart_clf["model"].predict_proba(xc)[0]

        if cnn_bundle is not None:
            import torch
            from train_chart_cnn import build_sequence_tensor_for_window

            seq = build_sequence_tensor_for_window(
                win["Open"].to_numpy(dtype=float),
                win["High"].to_numpy(dtype=float),
                win["Low"].to_numpy(dtype=float),
                win["Close"].to_numpy(dtype=float),
                win["Volume"].to_numpy(dtype=float),
            )
            tab_scaled = cnn_bundle["pre"]["scaler"].transform(xc)
            with torch.no_grad():
                logits = cnn_bundle["model"](
                    torch.from_numpy(seq).unsqueeze(0),
                    torch.from_numpy(tab_scaled.astype(np.float32)),
                )
                cnn_probs = torch.softmax(logits, dim=-1).numpy()[0]
            alpha = float(cnn_bundle["ckpt"].get("ensemble_alpha", 0.5))
            c_probs = alpha * cnn_probs + (1.0 - alpha) * c_probs

        c_top_idx = int(np.argmax(c_probs))
        c_pred = str(chart_clf["label_encoder"].inverse_transform([c_top_idx])[0])
        c_conf = float(c_probs[c_top_idx])

        classes = list(chart_clf["classes"])
        none_i = classes.index("none")
        non_none_probs = c_probs.copy()
        non_none_probs[none_i] = -1.0
        best_pat_i = int(np.argmax(non_none_probs))
        c_best_pat = classes[best_pat_i]
        c_best_prob = float(c_probs[best_pat_i])

        c_win_prob = np.nan
        c_signal = "HOLD"
        active_chart = c_pred if c_pred != "none" else (c_best_pat if c_best_prob >= 0.30 else "none")
        active_conf = c_conf if c_pred != "none" else c_best_prob
        if active_chart in CHART_PATTERNS and CHART_PATTERNS[active_chart]["bias"] != 0:
            bias = CHART_PATTERNS[active_chart]["bias"]
            merged = {**latest.to_dict(), **c_feats}
            c_win_prob = _predict_meta_prob(chart_meta, merged, active_chart, bias)
            if c_win_prob >= chart_meta["threshold"]:
                c_signal = "LONG (20d)" if bias > 0 else "SHORT (20d)"
            else:
                c_signal = "FILTERED_OUT"

        results.append({
            "Ticker": t.upper(),
            "Date": latest_date,
            "Close": round(latest_close, 2),
            "Short_ML": f"{s_pred} ({s_conf:.0%})",
            "Short_5d_Recent": s_recent,
            "Short_WinProb": f"{s_win_prob:.1%}" if pd.notna(s_win_prob) else "-",
            "Short_Action": s_signal,
            "Chart_Ensemble": f"{active_chart} ({active_conf:.0%})",
            "Chart_WinProb": f"{c_win_prob:.1%}" if pd.notna(c_win_prob) else "-",
            "Chart_Action": c_signal,
        })
        ext_win = feat_df.iloc[-(CHART_WINDOW + 40):]
        plot_items.append((t.upper(), latest_date, ext_win, win, active_chart, active_conf, c_win_prob, c_signal, s_recent))

    out_df = pd.DataFrame(results)
    mode = "PyTorch 1D-CNN + LightGBM Ensemble" if cnn_bundle is not None else "LightGBM Only"
    print(f"\n[Scanner Mode: {mode}]")
    print(out_df.to_string(index=False))

    if save_plot and plot_items:
        n = len(plot_items)
        ncols = min(3, n)
        nrows = int(np.ceil(n / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(6.5 * ncols, 4.3 * nrows))
        axes = np.array(axes).reshape(-1)
        for ax, (tk, dt, ext_df, win_df, pat, conf, wp, sig, s_rec) in zip(axes, plot_items):
            x_off = len(ext_df) - len(win_df)
            draw_candlesticks(ax, ext_df)
            if x_off > 0:
                ax.axvline(x_off, color="#9e9e9e", ls=":", lw=1.0, alpha=0.8, zorder=4)
            if pat != "none":
                _draw_chart_overlay(ax, pat, win_df, x_offset=x_off)
            wp_str = f" | WinP: {wp:.0%}" if pd.notna(wp) else ""
            ax.set_title(
                f"{tk} ({dt}) | Chart: {pat.replace('_', ' ')} ({conf:.0%}){wp_str}\nShort(5d): {s_rec} | Action: {sig}",
                fontsize=9,
                fontweight="bold",
            )
            _set_date_xticks(ax, ext_df.index, n_ticks=5, fmt="%y-%m")
        for ax in axes[n:]:
            ax.axis("off")
        add_ma_figure_legend(fig)
        plt.tight_layout(rect=[0, 0, 1, 0.955])
        out_img = PLOTS_DIR / "live_scan_charts.png"
        plt.savefig(out_img, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"\nSaved live scan visual chart -> {out_img}")

    return out_df


if __name__ == "__main__":
    args = sys.argv[1:]
    save_plot = "--plot" in args
    tickers = [a for a in args if not a.startswith("--")]
    if not tickers:
        tickers = ["SPY", "QQQ", "AAPL", "MSFT", "NVDA", "TSLA"]
    scan_tickers(tickers, save_plot=save_plot)
