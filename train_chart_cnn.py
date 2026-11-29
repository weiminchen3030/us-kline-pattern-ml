"""PyTorch Multi-Scale 1D-CNN + Structural Fusion Classifier for 10 Medium/Long-Term Chart Patterns."""

from __future__ import annotations

import json
import logging
import sys
import warnings
from pathlib import Path

_PT_PKG = Path(__file__).resolve().parent / "pt_pkg"
if _PT_PKG.exists() and str(_PT_PKG) not in sys.path:
    sys.path.insert(0, str(_PT_PKG))

import joblib
import numpy as np
import pandas as pd
from scipy.signal import argrelextrema
from sklearn.metrics import classification_report, f1_score, accuracy_score, confusion_matrix
from sklearn.preprocessing import LabelEncoder, StandardScaler

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from config import (
    CHART_PATTERNS,
    CHART_WINDOW,
    MODELS_DIR,
    OUTPUTS_DIR,
    PROCESSED_DIR,
    RANDOM_STATE,
    RAW_DATA_DIR,
)
from train_pattern_classifiers import get_chart_feature_cols

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

EPS = 1e-9


def set_seed(seed: int = RANDOM_STATE) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_sequence_tensor_for_window(o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Build a (7, W) strictly-causal normalized sequence tensor for a single 60-bar window."""
    lo_min = float(np.min(l))
    hi_max = float(np.max(h))
    span = max(hi_max - lo_min, EPS)

    no = (o - lo_min) / span
    nh = (h - lo_min) / span
    nl = (l - lo_min) / span
    nc = (c - lo_min) / span

    lv = np.log1p(np.maximum(v, 0.0))
    nv = np.clip(lv / (float(np.mean(lv)) + EPS), 0.0, 3.0) / 3.0

    # Explicit local pivot channels (help CNN localize shoulders, heads, double tops/bottoms)
    peak_ch = np.zeros_like(nh)
    trough_ch = np.zeros_like(nl)
    p_idx = argrelextrema(nh, np.greater_equal, order=4)[0]
    t_idx = argrelextrema(nl, np.less_equal, order=4)[0]
    peak_ch[p_idx] = nh[p_idx]
    trough_ch[t_idx] = 1.0 - nl[t_idx]

    return np.stack([no, nh, nl, nc, nv, peak_ch, trough_ch], axis=0).astype(np.float32)


def build_all_sequences(chart_df: pd.DataFrame, window: int = CHART_WINDOW) -> np.ndarray:
    """Extract (N, 7, 60) OHLCV+pivot tensors aligned row-for-row with chart_df."""
    raw_cache: dict[str, tuple[pd.DatetimeIndex, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for ticker in chart_df["ticker"].unique():
        raw = pd.read_csv(RAW_DATA_DIR / f"{ticker}.csv", index_col=0, parse_dates=True)
        raw_cache[ticker] = (
            raw.index,
            raw["Open"].to_numpy(dtype=float),
            raw["High"].to_numpy(dtype=float),
            raw["Low"].to_numpy(dtype=float),
            raw["Close"].to_numpy(dtype=float),
            raw["Volume"].to_numpy(dtype=float),
        )

    N = len(chart_df)
    seqs = np.zeros((N, 7, window), dtype=np.float32)
    tickers = chart_df["ticker"].to_numpy()
    dates = pd.to_datetime(chart_df["date"]).to_numpy()

    # Precompute date->pos map per ticker for O(1) lookup
    date_maps = {t: {d: i for i, d in enumerate(vals[0].to_numpy())} for t, vals in raw_cache.items()}

    for i in range(N):
        t = tickers[i]
        d = dates[i]
        pos = date_maps[t].get(d, None)
        if pos is None or pos < window - 1:
            continue
        _, o, h, l, c, v = raw_cache[t]
        sl = slice(pos - window + 1, pos + 1)
        seqs[i] = build_sequence_tensor_for_window(o[sl], h[sl], l[sl], c[sl], v[sl])

    return seqs


class ChartDataset(Dataset):
    def __init__(self, seqs: np.ndarray, tabs: np.ndarray, labels: np.ndarray):
        self.seqs = torch.from_numpy(seqs)
        self.tabs = torch.from_numpy(tabs.astype(np.float32))
        self.labels = torch.from_numpy(labels.astype(np.int64))

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        return self.seqs[idx], self.tabs[idx], self.labels[idx]


class MultiScaleBlock1D(nn.Module):
    """Inception-style multi-scale 1D conv capturing short pivots + broad chart geometry."""

    def __init__(self, in_ch: int, out_per_branch: int):
        super().__init__()
        self.b3 = nn.Conv1d(in_ch, out_per_branch, kernel_size=3, padding=1)
        self.b7 = nn.Conv1d(in_ch, out_per_branch, kernel_size=7, padding=3)
        self.b15 = nn.Conv1d(in_ch, out_per_branch, kernel_size=15, padding=7)
        self.bn = nn.BatchNorm1d(out_per_branch * 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.cat([self.b3(x), self.b7(x), self.b15(x)], dim=1)
        return F.gelu(self.bn(out))


class MultiScaleChartNet(nn.Module):
    """Hybrid 1D-CNN (raw 60-bar OHLCV+pivot sequence) + Structural Tabular Fusion Network."""

    def __init__(self, in_ch: int, tab_dim: int, num_classes: int):
        super().__init__()
        self.ms1 = MultiScaleBlock1D(in_ch, 24)  # -> 72 ch
        self.conv2 = nn.Sequential(
            nn.Conv1d(72, 96, kernel_size=5, padding=2),
            nn.BatchNorm1d(96),
            nn.GELU(),
            nn.MaxPool1d(2),  # L: 60 -> 30
            nn.Conv1d(96, 128, kernel_size=5, padding=2),
            nn.BatchNorm1d(128),
            nn.GELU(),
        )
        # Temporal attention pooling
        self.attn = nn.Sequential(
            nn.Conv1d(128, 32, kernel_size=1),
            nn.Tanh(),
            nn.Conv1d(32, 1, kernel_size=1),
        )
        # Positional segments: pool into 3 temporal thirds (left/mid/right shoulder awareness!)
        self.seg_pool = nn.AdaptiveAvgPool1d(3)

        cnn_out_dim = 128 + 128 + 128 * 3  # attn + max + 3-segment avg = 640

        self.tab_net = nn.Sequential(
            nn.Linear(tab_dim, 128),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(128, 96),
            nn.BatchNorm1d(96),
            nn.GELU(),
        )

        self.head = nn.Sequential(
            nn.Linear(cnn_out_dim + 96, 192),
            nn.BatchNorm1d(192),
            nn.GELU(),
            nn.Dropout(0.30),
            nn.Linear(192, num_classes),
        )

    def forward(self, seq: torch.Tensor, tab: torch.Tensor) -> torch.Tensor:
        x = self.ms1(seq)
        x = self.conv2(x)  # (B, 128, 30)

        w = torch.softmax(self.attn(x), dim=-1)  # (B, 1, 30)
        attn_feat = torch.sum(x * w, dim=-1)     # (B, 128)
        max_feat = torch.amax(x, dim=-1)         # (B, 128)
        seg_feat = self.seg_pool(x).flatten(1)   # (B, 384)

        cnn_feat = torch.cat([attn_feat, max_feat, seg_feat], dim=1)
        tab_feat = self.tab_net(tab)
        return self.head(torch.cat([cnn_feat, tab_feat], dim=1))


def predict_proba_torch(model: nn.Module, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    probs = []
    with torch.no_grad():
        for seq, tab, _ in loader:
            seq, tab = seq.to(device), tab.to(device)
            logits = model(seq, tab)
            probs.append(torch.softmax(logits, dim=-1).cpu().numpy())
    return np.vstack(probs)


def train_chart_cnn() -> dict:
    set_seed(RANDOM_STATE)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Training PyTorch MultiScaleChartNet on device: {device}")

    chart_df = pd.read_pickle(PROCESSED_DIR / "chart_dataset.pkl")
    feat_cols = get_chart_feature_cols(chart_df)
    all_classes = sorted(list(CHART_PATTERNS.keys()) + ["none"])
    le = LabelEncoder()
    le.fit(all_classes)

    logger.info("Extracting (N, 7, 60) OHLCV+pivot tensors for all 30,723 chart windows...")
    all_seqs = build_all_sequences(chart_df, CHART_WINDOW)
    all_tabs = chart_df[feat_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float32)
    all_y = le.transform(chart_df["chart_pattern"])

    train_idx = np.where(chart_df["split"] == "train")[0]
    val_idx = np.where(chart_df["split"] == "val")[0]
    test_idx = np.where(chart_df["split"] == "test")[0]

    # Subsample 'none' in training to 6500 so all 10 patterns receive rich gradient updates
    none_code = int(le.transform(["none"])[0])
    train_pos = train_idx[all_y[train_idx] != none_code]
    train_neg = train_idx[all_y[train_idx] == none_code]
    rng = np.random.default_rng(RANDOM_STATE)
    if len(train_neg) > 6500:
        train_neg = rng.choice(train_neg, size=6500, replace=False)
    train_sub_idx = np.concatenate([train_pos, train_neg])
    rng.shuffle(train_sub_idx)

    scaler = StandardScaler()
    X_tab_train = scaler.fit_transform(all_tabs[train_sub_idx])
    X_tab_val = scaler.transform(all_tabs[val_idx])
    X_tab_test = scaler.transform(all_tabs[test_idx])

    train_ds = ChartDataset(all_seqs[train_sub_idx], X_tab_train, all_y[train_sub_idx])
    val_ds = ChartDataset(all_seqs[val_idx], X_tab_val, all_y[val_idx])
    test_ds = ChartDataset(all_seqs[test_idx], X_tab_test, all_y[test_idx])

    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False)

    # Mildly dampened inverse-sqrt class weights (improves recall on H&S / triangles without crushing precision)
    counts = np.bincount(all_y[train_sub_idx], minlength=len(all_classes)).astype(np.float32)
    weights = (np.sum(counts) / (len(all_classes) * np.maximum(counts, 1.0))) ** 0.45
    weights = weights / np.mean(weights)
    class_weights = torch.tensor(weights, dtype=torch.float32, device=device)

    model = MultiScaleChartNet(in_ch=7, tab_dim=len(feat_cols), num_classes=len(all_classes)).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.03)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2e-4)
    epochs = 28
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_f1 = -1.0
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for seq, tab, y in train_loader:
            seq, tab, y = seq.to(device), tab.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(seq, tab)
            loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            total_loss += float(loss.item()) * len(y)
        scheduler.step()

        val_probs = predict_proba_torch(model, val_loader, device)
        val_pred = np.argmax(val_probs, axis=1)
        val_f1 = f1_score(all_y[val_idx], val_pred, average="macro", zero_division=0)
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        if epoch % 4 == 0 or epoch == 1 or epoch == epochs:
            logger.info(f"Epoch {epoch:02d}/{epochs} | Loss: {total_loss / len(train_ds):.4f} | Val Macro-F1: {val_f1:.4f} (best: {best_val_f1:.4f})")

    model.load_state_dict(best_state)
    val_probs_cnn = predict_proba_torch(model, val_loader, device)
    test_probs_cnn = predict_proba_torch(model, test_loader, device)

    cnn_val_f1 = f1_score(all_y[val_idx], np.argmax(val_probs_cnn, axis=1), average="macro", zero_division=0)
    cnn_test_pred = np.argmax(test_probs_cnn, axis=1)
    cnn_test_f1 = f1_score(all_y[test_idx], cnn_test_pred, average="macro", zero_division=0)
    cnn_test_acc = accuracy_score(all_y[test_idx], cnn_test_pred)

    # Compare & Ensemble with saved LightGBM chart classifier
    lgb_bundle = joblib.load(MODELS_DIR / "chart_pattern_pattern_clf.joblib")
    lgb_model = lgb_bundle["model"]
    val_probs_lgb = lgb_model.predict_proba(all_tabs[val_idx])
    test_probs_lgb = lgb_model.predict_proba(all_tabs[test_idx])

    lgb_test_pred = np.argmax(test_probs_lgb, axis=1)
    lgb_test_f1 = f1_score(all_y[test_idx], lgb_test_pred, average="macro", zero_division=0)
    lgb_test_acc = accuracy_score(all_y[test_idx], lgb_test_pred)

    # Tune ensemble blend weight strictly on Val (2023)
    best_alpha = 0.65
    best_ens_val_f1 = -1.0
    for alpha in np.linspace(0.0, 1.0, 21):
        p_val = alpha * val_probs_cnn + (1.0 - alpha) * val_probs_lgb
        f1_v = f1_score(all_y[val_idx], np.argmax(p_val, axis=1), average="macro", zero_division=0)
        if f1_v > best_ens_val_f1:
            best_ens_val_f1 = f1_v
            best_alpha = float(round(alpha, 2))

    test_probs_ens = best_alpha * test_probs_cnn + (1.0 - best_alpha) * test_probs_lgb
    ens_test_pred = np.argmax(test_probs_ens, axis=1)
    ens_test_f1 = f1_score(all_y[test_idx], ens_test_pred, average="macro", zero_division=0)
    ens_test_acc = accuracy_score(all_y[test_idx], ens_test_pred)

    pat_indices = [i for i in range(len(all_classes)) if i != none_code]
    lgb_pat_f1 = f1_score(all_y[test_idx], lgb_test_pred, labels=pat_indices, average="macro", zero_division=0)
    cnn_pat_f1 = f1_score(all_y[test_idx], cnn_test_pred, labels=pat_indices, average="macro", zero_division=0)
    ens_pat_f1 = f1_score(all_y[test_idx], ens_test_pred, labels=pat_indices, average="macro", zero_division=0)

    logger.info(f"[Test 2024-2026] LightGBM   -> Macro-F1: {lgb_test_f1:.4f} (Pat-Only: {lgb_pat_f1:.4f}) | Acc: {lgb_test_acc:.4f}")
    logger.info(f"[Test 2024-2026] PyTorchCNN -> Macro-F1: {cnn_test_f1:.4f} (Pat-Only: {cnn_pat_f1:.4f}) | Acc: {cnn_test_acc:.4f}")
    logger.info(f"[Test 2024-2026] Ensemble({best_alpha:.2f} CNN) -> Macro-F1: {ens_test_f1:.4f} (Pat-Only: {ens_pat_f1:.4f}) | Acc: {ens_test_acc:.4f}")

    # Save PyTorch checkpoint + scaler + metadata
    torch.save(
        {
            "state_dict": best_state,
            "in_ch": 7,
            "tab_dim": len(feat_cols),
            "num_classes": len(all_classes),
            "classes": all_classes,
            "feature_cols": feat_cols,
            "ensemble_alpha": best_alpha,
        },
        MODELS_DIR / "chart_pattern_cnn.pt",
    )
    joblib.dump({"scaler": scaler, "label_encoder": le}, MODELS_DIR / "chart_pattern_cnn_preproc.joblib")

    rep_lgb = classification_report(all_y[test_idx], lgb_test_pred, target_names=all_classes, output_dict=True, zero_division=0)
    rep_cnn = classification_report(all_y[test_idx], cnn_test_pred, target_names=all_classes, output_dict=True, zero_division=0)
    rep_ens = classification_report(all_y[test_idx], ens_test_pred, target_names=all_classes, output_dict=True, zero_division=0)
    cm_ens = confusion_matrix(all_y[test_idx], ens_test_pred, labels=list(range(len(all_classes))))

    summary = {
        "ensemble_alpha_cnn": best_alpha,
        "lightgbm": {"test_macro_f1": round(lgb_test_f1, 4), "test_pat_only_f1": round(lgb_pat_f1, 4), "test_acc": round(lgb_test_acc, 4), "report": rep_lgb},
        "pytorch_cnn": {"val_macro_f1": round(cnn_val_f1, 4), "test_macro_f1": round(cnn_test_f1, 4), "test_pat_only_f1": round(cnn_pat_f1, 4), "test_acc": round(cnn_test_acc, 4), "report": rep_cnn},
        "ensemble": {"val_macro_f1": round(best_ens_val_f1, 4), "test_macro_f1": round(ens_test_f1, 4), "test_pat_only_f1": round(ens_pat_f1, 4), "test_acc": round(ens_test_acc, 4), "report": rep_ens, "confusion_matrix": cm_ens.tolist()},
        "classes": all_classes,
    }
    out_path = OUTPUTS_DIR / "chart_cnn_comparison.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info(f"Saved CNN comparison metrics -> {out_path}")
    return summary


if __name__ == "__main__":
    train_chart_cnn()
