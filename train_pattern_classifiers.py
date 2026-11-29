"""Train and evaluate ML classifiers for 10 short-term & 10 medium/long-term K-line patterns."""

from __future__ import annotations

import json
import logging
import warnings
import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import classification_report, f1_score, accuracy_score, confusion_matrix
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

from config import (
    MODELS_DIR,
    OUTPUTS_DIR,
    PROCESSED_DIR,
    RANDOM_STATE,
    SHORT_TERM_PATTERNS,
    CHART_PATTERNS,
)
from features import SHORT_PATTERN_FEATURE_COLS

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def get_chart_feature_cols(df: pd.DataFrame) -> list[str]:
    base = [
        "up_slope", "up_r2", "lo_slope", "lo_r2",
        "up_slope_2h", "up_r2_2h", "lo_slope_2h", "lo_r2_2h",
        "quad_a", "quad_vx", "quad_r2",
        "start_range", "end_range", "conv_ratio", "channel_width_std", "vol_ratio_end",
        "raw_ret_full", "raw_ret_1st", "raw_ret_2nd", "raw_ret_last10",
        "end_close_norm", "n_peaks", "n_troughs", "span_pct",
    ]
    shape = [c for c in df.columns if c.startswith(("c_shape_", "h_shape_", "l_shape_"))]
    return [c for c in base if c in df.columns] + sorted(shape)


def _subsample_none(df: pd.DataFrame, target_col: str, max_none: int = 8000) -> pd.DataFrame:
    pos = df[df[target_col] != "none"]
    neg = df[df[target_col] == "none"]
    if len(neg) > max_none:
        neg = neg.sample(n=max_none, random_state=RANDOM_STATE)
    return pd.concat([pos, neg], ignore_index=True).sample(frac=1.0, random_state=RANDOM_STATE)


def train_and_eval_classifier(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    task_name: str,
    pattern_names: list[str],
) -> dict:
    logger.info(f"=== Training Pattern Classifier: {task_name} ===")
    clean = df.dropna(subset=feature_cols + [target_col]).copy()
    train_df = _subsample_none(clean[clean["split"] == "train"], target_col, max_none=8000)
    val_df = clean[clean["split"] == "val"]
    test_df = clean[clean["split"] == "test"]

    le = LabelEncoder()
    all_classes = sorted(pattern_names + ["none"])
    le.fit(all_classes)

    X_train = train_df[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=float)
    y_train = le.transform(train_df[target_col])

    X_val = val_df[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=float)
    y_val = le.transform(val_df[target_col])

    X_test = test_df[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=float)
    y_test = le.transform(test_df[target_col])

    # Model 1: LightGBM
    lgbm = LGBMClassifier(
        objective="multiclass",
        num_class=len(all_classes),
        n_estimators=350,
        learning_rate=0.05,
        num_leaves=31,
        subsample_for_bin=50000,
        colsample_bytree=0.85,
        subsample=0.85,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=-1,
    )
    lgbm.fit(X_train, y_train)
    val_pred_lgb = lgbm.predict(X_val)
    test_pred_lgb = lgbm.predict(X_test)
    lgb_val_f1 = f1_score(y_val, val_pred_lgb, average="macro", zero_division=0)
    lgb_test_f1 = f1_score(y_test, test_pred_lgb, average="macro", zero_division=0)
    lgb_test_acc = accuracy_score(y_test, test_pred_lgb)

    # Model 2: MLP Neural Network (on standardized features)
    mlp = Pipeline([
        ("scaler", StandardScaler()),
        ("mlp", MLPClassifier(
            hidden_layer_sizes=(128, 64),
            activation="relu",
            max_iter=80,
            early_stopping=True,
            validation_fraction=0.1,
            random_state=RANDOM_STATE,
        )),
    ])
    mlp.fit(X_train, y_train)
    val_pred_mlp = mlp.predict(X_val)
    test_pred_mlp = mlp.predict(X_test)
    mlp_val_f1 = f1_score(y_val, val_pred_mlp, average="macro", zero_division=0)
    mlp_test_f1 = f1_score(y_test, test_pred_mlp, average="macro", zero_division=0)
    mlp_test_acc = accuracy_score(y_test, test_pred_mlp)

    logger.info(
        f"[{task_name}] LightGBM -> Val Macro-F1: {lgb_val_f1:.4f} | Test Macro-F1: {lgb_test_f1:.4f} | Test Acc: {lgb_test_acc:.4f}"
    )
    logger.info(
        f"[{task_name}] MLP-NN   -> Val Macro-F1: {mlp_val_f1:.4f} | Test Macro-F1: {mlp_test_f1:.4f} | Test Acc: {mlp_test_acc:.4f}"
    )

    best_name, best_model, best_pred = (
        ("LightGBM", lgbm, test_pred_lgb) if lgb_val_f1 >= mlp_val_f1 else ("MLP", mlp, test_pred_mlp)
    )

    # Pattern-only Macro-F1 (excluding 'none')
    none_idx = int(le.transform(["none"])[0])
    pat_indices = [i for i in range(len(all_classes)) if i != none_idx]
    pat_only_f1 = f1_score(y_test, best_pred, labels=pat_indices, average="macro", zero_division=0)

    report = classification_report(
        y_test,
        best_pred,
        labels=list(range(len(all_classes))),
        target_names=all_classes,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_test, best_pred, labels=list(range(len(all_classes))))

    # Save model bundle
    bundle = {
        "model": best_model,
        "model_name": best_name,
        "label_encoder": le,
        "feature_cols": feature_cols,
        "classes": all_classes,
    }
    joblib.dump(bundle, MODELS_DIR / f"{task_name}_pattern_clf.joblib")

    # Feature importance if LightGBM
    top_features = []
    if hasattr(lgbm, "feature_importances_"):
        imp = pd.Series(lgbm.feature_importances_, index=feature_cols).sort_values(ascending=False)
        top_features = [{"feature": k, "importance": int(v)} for k, v in imp.head(15).items()]

    return {
        "task": task_name,
        "best_model": best_name,
        "n_train": int(len(train_df)),
        "n_val": int(len(val_df)),
        "n_test": int(len(test_df)),
        "lgbm": {"val_macro_f1": round(lgb_val_f1, 4), "test_macro_f1": round(lgb_test_f1, 4), "test_acc": round(lgb_test_acc, 4)},
        "mlp": {"val_macro_f1": round(mlp_val_f1, 4), "test_macro_f1": round(mlp_test_f1, 4), "test_acc": round(mlp_test_acc, 4)},
        "best_test_pattern_only_macro_f1": round(pat_only_f1, 4),
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
        "classes": all_classes,
        "top_features": top_features,
    }


if __name__ == "__main__":
    short_df = pd.read_pickle(PROCESSED_DIR / "short_dataset.pkl")
    chart_df = pd.read_pickle(PROCESSED_DIR / "chart_dataset.pkl")

    res_short = train_and_eval_classifier(
        short_df,
        SHORT_PATTERN_FEATURE_COLS,
        "short_pattern",
        "short_term",
        list(SHORT_TERM_PATTERNS.keys()),
    )
    chart_feat_cols = get_chart_feature_cols(chart_df)
    res_chart = train_and_eval_classifier(
        chart_df,
        chart_feat_cols,
        "chart_pattern",
        "chart_pattern",
        list(CHART_PATTERNS.keys()),
    )

    summary = {"short_term": res_short, "chart_pattern": res_chart}
    out_path = OUTPUTS_DIR / "pattern_classification_metrics.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info(f"Saved classification metrics -> {out_path}")
