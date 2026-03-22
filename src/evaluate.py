"""
evaluate.py — Evaluation Utilities
====================================
Metrics, plots, and comparison tools for NIDS model evaluation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    f1_score,
    recall_score,
    precision_score,
)
from typing import List, Tuple, Dict, Any

PALETTE = {"benign": "#059669", "attack": "#DC2626", "neutral": "#0891B2"}

# SOC production targets
TARGETS = {
    "Recall":    0.95,   # ≥ 95% detection rate
    "FPR":       0.01,   # < 1% false positive rate
    "AUC-ROC":   0.98,   # ≥ 0.98 class separation
    "F1":        0.90,   # ≥ 0.90 F1 on attack class
}


# ── Core metrics ──────────────────────────────────────────────────────────────

def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
    name: str = "Model",
) -> Dict[str, Any]:
    """
    Compute all key metrics for a binary classifier on security data.

    Args:
        y_true:  Ground truth binary labels (0 = BENIGN, 1 = ATTACK).
        y_pred:  Predicted binary labels.
        y_proba: Predicted probabilities for the attack class.
        name:    Model name for reporting.

    Returns:
        Dictionary with all metrics.
    """
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    metrics = {
        "Model":          name,
        "Recall":         recall_score(y_true, y_pred, zero_division=0),
        "Precision":      precision_score(y_true, y_pred, zero_division=0),
        "F1":             f1_score(y_true, y_pred, zero_division=0),
        "AUC-ROC":        roc_auc_score(y_true, y_proba),
        "FPR":            fp / (fp + tn + 1e-10),
        "Attacks Caught": int(tp),
        "Attacks Missed": int(fn),
        "False Alarms":   int(fp),
        "TN":             int(tn),
    }

    return metrics


def full_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
    name: str = "Model",
) -> Dict[str, Any]:
    """Print classification report and return metrics dict."""
    m = compute_metrics(y_true, y_pred, y_proba, name)
    print(f"\n{'─'*55}")
    print(f"{name} — Classification Report")
    print("─" * 55)
    print(classification_report(y_true, y_pred, target_names=["BENIGN", "ATTACK"]))
    print(f"AUC-ROC : {m['AUC-ROC']:.4f}  |  FPR: {m['FPR']:.4f}")
    _check_targets(m)
    return m


def _check_targets(m: Dict[str, Any]) -> None:
    """Print whether each metric meets the SOC production target."""
    print("\nSOC Targets:")
    for metric, target in TARGETS.items():
        if metric in m:
            val = m[metric]
            op = ">=" if metric != "FPR" else "<"
            ok = (val >= target) if metric != "FPR" else (val < target)
            symbol = "✅" if ok else "❌"
            print(f"  {symbol}  {metric}: {val:.4f}  (target {op} {target})")


def compare_models(results: List[Dict[str, Any]]) -> pd.DataFrame:
    """Return a formatted comparison DataFrame."""
    df = pd.DataFrame(results).set_index("Model")
    print("\n📊 Model Comparison")
    print("─" * 70)
    fmt = {col: "{:.4f}".format for col in df.select_dtypes("float").columns}
    print(df.to_string(formatters=fmt))
    return df


# ── Plots ─────────────────────────────────────────────────────────────────────

def plot_confusion(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    title: str = "Confusion Matrix",
    ax=None,
):
    """Styled confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred)
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="RdYlGn",
        xticklabels=["BENIGN", "ATTACK"],
        yticklabels=["BENIGN", "ATTACK"],
        ax=ax, linewidths=2,
    )
    ax.set_title(title, fontsize=12)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    return ax


def plot_roc(
    models: List[Tuple[str, np.ndarray]],
    y_true: np.ndarray,
    ax=None,
    title: str = "ROC Curves",
):
    """
    Overlay ROC curves for multiple models.

    Args:
        models: List of (name, y_proba) tuples.
        y_true: Ground truth labels.
    """
    colors = [PALETTE["attack"], PALETTE["neutral"], "#7C3AED", "#D97706"]
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 5))
    for i, (name, y_proba) in enumerate(models):
        fpr, tpr, _ = roc_curve(y_true, y_proba)
        auc = roc_auc_score(y_true, y_proba)
        ax.plot(fpr, tpr, lw=2, color=colors[i % len(colors)],
                label=f"{name}  AUC={auc:.4f}")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random")
    ax.axhline(0.95, color="gray", linestyle=":", lw=1, alpha=0.5, label="Recall target")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title, fontsize=12)
    ax.legend(fontsize=9)
    return ax


def plot_score_distribution(
    scores: np.ndarray,
    y_true: np.ndarray,
    threshold: float,
    title: str = "Anomaly Score Distribution",
    ax=None,
):
    """Score distribution plot for anomaly detectors."""
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 4))
    ax.hist(scores[y_true == 0], bins=80, alpha=0.7,
            color=PALETTE["benign"], label="BENIGN", density=True)
    ax.hist(scores[y_true == 1], bins=80, alpha=0.7,
            color=PALETTE["attack"], label="ATTACK", density=True)
    ax.axvline(threshold, color="black", linestyle="--", lw=2,
               label=f"Threshold = {threshold:.4f}")
    ax.set_title(title, fontsize=12)
    ax.set_xlabel("Reconstruction Error (MSE)")
    ax.set_ylabel("Density")
    ax.legend()
    return ax


def threshold_sweep(
    benign_errors: np.ndarray,
    all_errors: np.ndarray,
    y_true: np.ndarray,
    percentiles: Tuple[int, ...] = (85, 90, 95, 97, 99),
) -> pd.DataFrame:
    """
    Sweep over threshold percentiles and report metrics.

    Args:
        benign_errors: Reconstruction errors on BENIGN validation flows.
        all_errors:    Reconstruction errors on the full test set.
        y_true:        Ground truth labels for the test set.
        percentiles:   Percentiles to evaluate.

    Returns:
        DataFrame with recall, FPR, and F1 at each percentile.
    """
    rows = []
    print(f"\n{'Percentile':>12} {'Threshold':>12} {'Recall':>10} {'FPR':>10} {'F1':>10}")
    print("─" * 58)
    for pct in percentiles:
        t = np.percentile(benign_errors, pct)
        pred = (all_errors > t).astype(int)
        if pred.sum() == 0:
            continue
        tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
        rec = tp / (tp + fn + 1e-10)
        fpr = fp / (fp + tn + 1e-10)
        f1  = f1_score(y_true, pred, zero_division=0)
        rows.append({"Percentile": pct, "Threshold": t,
                     "Recall": rec, "FPR": fpr, "F1": f1})
        print(f"{pct:>12}  {t:>12.6f} {rec:>10.4f} {fpr:>10.4f} {f1:>10.4f}")
    return pd.DataFrame(rows)
