"""Generate evaluation charts: confusion matrices, equity curves, and real K-line pattern examples."""

from __future__ import annotations

import json
import logging
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

from config import OUTPUTS_DIR, PLOTS_DIR, PROCESSED_DIR, RAW_DATA_DIR, CHART_WINDOW

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "#fafafa",
    "axes.edgecolor": "#cccccc",
    "axes.grid": True,
    "grid.alpha": 0.3,
    "font.size": 10,
})


def plot_confusion_matrices(clf_metrics: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(18, 7.5))
    for ax, key, title in [
        (axes[0], "short_term", "Short-Term 10 Candlestick Patterns (Test 2024-2026)"),
        (axes[1], "chart_pattern", "Medium/Long-Term 10 Chart Patterns (Test 2024-2026)"),
    ]:
        info = clf_metrics[key]
        cm = np.array(info["confusion_matrix"], dtype=float)
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_norm = np.divide(cm, row_sums, out=np.zeros_like(cm), where=row_sums > 0)
        classes = [c.replace("_", " ") for c in info["classes"]]

        sns.heatmap(
            cm_norm,
            annot=True,
            fmt=".2f",
            cmap="Blues",
            xticklabels=classes,
            yticklabels=classes,
            ax=ax,
            cbar=False,
            annot_kws={"size": 7.5},
        )
        ax.set_title(
            f"{title}\nBest: {info['best_model']} | Pattern-Only Macro-F1 = {info['best_test_pattern_only_macro_f1']:.3f}",
            fontsize=11,
            fontweight="bold",
        )
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.tick_params(axis="x", rotation=45, labelsize=8)
        ax.tick_params(axis="y", rotation=0, labelsize=8)

    plt.tight_layout()
    out = PLOTS_DIR / "confusion_matrices.png"
    plt.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved {out}")


def plot_equity_curves(bt_metrics: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(16, 5.8))
    for ax, key, title in [
        (axes[0], "short_term", "Short-Term Patterns (5-Day Hold, Out-of-Sample 2024-2026)"),
        (axes[1], "chart_pattern", "Chart Patterns (20-Day Hold, Out-of-Sample 2024-2026)"),
    ]:
        eq = pd.read_csv(OUTPUTS_DIR / f"equity_{key}.csv", index_col=0, parse_dates=True)
        info = bt_metrics[key]

        ax.plot(eq.index, eq["raw_patterns"], label=f"Raw Patterns (Sharpe {info['portfolio_raw']['sharpe']:.2f})", color="#888888", lw=1.6, ls="--")
        ax.plot(eq.index, eq["ml_filtered"], label=f"ML-Filtered L/S (Sharpe {info['portfolio_ml']['sharpe']:.2f})", color="#1f77b4", lw=2.2)
        ax.plot(eq.index, eq["ml_filtered_long_only"], label=f"ML-Filtered Long-Only (Sharpe {info['portfolio_ml_long']['sharpe']:.2f})", color="#2ca02c", lw=2.2)
        ax.plot(eq.index, eq["spy_buy_hold"], label=f"SPY Buy & Hold (Sharpe {bt_metrics['spy_benchmark']['sharpe']:.2f})", color="#d62728", lw=1.6, alpha=0.8)

        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_ylabel("Growth of $1.00")
        ax.legend(loc="upper left", fontsize=8.5, frameon=True)
        ax.tick_params(axis="x", rotation=25)

    plt.tight_layout()
    out = PLOTS_DIR / "backtest_equity_curves.png"
    plt.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved {out}")


def plot_winrate_comparison(bt_metrics: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5))
    for ax, key, title in [
        (axes[0], "short_term", "Short-Term Patterns: Raw vs ML-Filtered Win Rate (Test)"),
        (axes[1], "chart_pattern", "Chart Patterns: Raw vs ML-Filtered Win Rate (Test)"),
    ]:
        per_pat = bt_metrics[key]["per_pattern"]
        pats = sorted(per_pat.keys())
        raw_wr = [per_pat[p]["raw"]["win_rate"] for p in pats]
        ml_wr = [per_pat[p]["ml_filtered"]["win_rate"] for p in pats]
        labels = [p.replace("_", " ") for p in pats]

        y = np.arange(len(pats))
        h = 0.36
        ax.barh(y - h / 2, raw_wr, height=h, label="Raw Pattern", color="#b0bec5")
        ax.barh(y + h / 2, ml_wr, height=h, label="ML-Filtered", color="#1976d2")
        ax.axvline(50.0, color="#d32f2f", ls="--", lw=1.2, alpha=0.7)
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=9)
        ax.set_xlabel("Win Rate (%)")
        ax.set_xlim(0, 100)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.legend(loc="lower right", fontsize=9)

    plt.tight_layout()
    out = PLOTS_DIR / "winrate_comparison.png"
    plt.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved {out}")


def _draw_candles(ax, df_slice: pd.DataFrame, highlight_last: int = 0) -> None:
    x = np.arange(len(df_slice))
    o = df_slice["Open"].to_numpy()
    h = df_slice["High"].to_numpy()
    l = df_slice["Low"].to_numpy()
    c = df_slice["Close"].to_numpy()
    for i in range(len(df_slice)):
        color = "#26a69a" if c[i] >= o[i] else "#ef5350"
        ax.plot([x[i], x[i]], [l[i], h[i]], color=color, lw=1.0)
        body_bottom = min(o[i], c[i])
        body_height = max(abs(c[i] - o[i]), (h[i] - l[i]) * 0.03)
        rect = mpatches.Rectangle((x[i] - 0.32, body_bottom), 0.64, body_height, facecolor=color, edgecolor=color, lw=0.6)
        ax.add_patch(rect)
    if highlight_last > 0:
        ax.axvspan(len(df_slice) - highlight_last - 0.5, len(df_slice) - 0.5, color="#ffeb3b", alpha=0.28)


def plot_example_chart_patterns() -> None:
    chart_df = pd.read_pickle(PROCESSED_DIR / "chart_dataset.pkl")
    test_pos = chart_df[(chart_df["split"] == "test") & (chart_df["chart_pattern"] != "none")]
    patterns = sorted(test_pos["chart_pattern"].unique())[:8]
    if not patterns:
        return

    n_cols = 4
    n_rows = int(np.ceil(len(patterns) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, 4.2 * n_rows))
    axes = np.array(axes).reshape(-1)

    for ax, pat in zip(axes, patterns):
        row = test_pos[test_pos["chart_pattern"] == pat].iloc[-1]
        ticker = row["ticker"]
        dt = pd.Timestamp(row["date"])
        raw = pd.read_csv(RAW_DATA_DIR / f"{ticker}.csv", index_col=0, parse_dates=True)
        loc = raw.index.get_indexer([dt], method="nearest")[0]
        start = max(0, loc - CHART_WINDOW + 1)
        end = min(len(raw), loc + 10)  # show 10 bars after detection to see outcome
        sl = raw.iloc[start:end]
        _draw_candles(ax, sl)
        det_x = loc - start
        ax.axvline(det_x, color="#1565c0", ls="--", lw=1.3, label="Detected")
        fwd = row.get("fwd_ret_20d", np.nan)
        fwd_str = f" | 20d: {fwd * 100:+.1f}%" if pd.notna(fwd) else ""
        ax.set_title(f"{pat.replace('_', ' ').title()}\n{ticker} ({dt.strftime('%Y-%m-%d')}){fwd_str}", fontsize=9.5, fontweight="bold")
        ax.set_xticks([])

    for ax in axes[len(patterns):]:
        ax.axis("off")

    plt.tight_layout()
    out = PLOTS_DIR / "example_chart_patterns.png"
    plt.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved {out}")


if __name__ == "__main__":
    clf_metrics = json.loads((OUTPUTS_DIR / "pattern_classification_metrics.json").read_text(encoding="utf-8"))
    bt_metrics = json.loads((OUTPUTS_DIR / "return_backtest_metrics.json").read_text(encoding="utf-8"))
    plot_confusion_matrices(clf_metrics)
    plot_equity_curves(bt_metrics)
    plot_winrate_comparison(bt_metrics)
    plot_example_chart_patterns()
