"""
Evaluation suite for binary delay classification models.

Provides:
  - Full metric report (accuracy, F1, AUC-ROC, AP)
  - Confusion matrix
  - Calibration check
  - Model comparison table
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)

from src.utils.logging import get_logger

logger = get_logger(__name__)


def evaluate_model(
    model_name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """
    Compute a full evaluation report for a binary classifier.

    Args:
        model_name: Human-readable model identifier.
        y_true: Ground truth labels (0/1).
        y_pred: Predicted labels (0/1).
        y_prob: Predicted probabilities for class 1.
        threshold: Decision threshold used for y_pred.

    Returns:
        Dictionary of metric names → values.
    """
    metrics = {
        "model": model_name,
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "f1_delayed": round(f1_score(y_true, y_pred, pos_label=1), 4),
        "f1_macro": round(f1_score(y_true, y_pred, average="macro"), 4),
        "roc_auc": round(roc_auc_score(y_true, y_prob), 4),
        "average_precision": round(average_precision_score(y_true, y_prob), 4),
        "threshold": threshold,
        "n_test": int(len(y_true)),
        "pos_rate_actual": round(float(y_true.mean()), 4),
        "pos_rate_predicted": round(float(y_pred.mean()), 4),
    }

    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    metrics.update({
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
        "precision": round(tp / (tp + fp + 1e-9), 4),
        "recall": round(tp / (tp + fn + 1e-9), 4),
    })

    logger.info(
        f"[{model_name}] "
        f"Accuracy={metrics['accuracy']:.3f} | "
        f"F1={metrics['f1_delayed']:.3f} | "
        f"AUC-ROC={metrics['roc_auc']:.3f} | "
        f"AP={metrics['average_precision']:.3f}"
    )
    return metrics


def compare_models(results: list[dict]) -> pd.DataFrame:
    """
    Build a sorted comparison table from a list of evaluate_model outputs.

    Args:
        results: List of metric dicts from evaluate_model().

    Returns:
        DataFrame sorted by AUC-ROC descending.
    """
    cols = ["model", "accuracy", "f1_delayed", "roc_auc", "average_precision",
            "precision", "recall"]
    df = pd.DataFrame(results)[cols]
    df = df.sort_values("roc_auc", ascending=False).reset_index(drop=True)
    df.index += 1  # 1-based ranking
    return df


def plot_roc_curves(
    results_with_curves: list[dict],
    save_path: str | Path | None = None,
) -> plt.Figure:
    """
    Plot ROC curves for multiple models on a single axes.

    Args:
        results_with_curves: List of dicts, each with keys:
            'name', 'y_true', 'y_prob'
        save_path: Optional path to save the figure.

    Returns:
        Matplotlib Figure.
    """
    fig, ax = plt.subplots(figsize=(7, 6))

    colors = ["#185FA5", "#1D9E75", "#D85A30", "#7F77DD"]
    for i, r in enumerate(results_with_curves):
        fpr, tpr, _ = roc_curve(r["y_true"], r["y_prob"])
        auc = roc_auc_score(r["y_true"], r["y_prob"])
        ax.plot(fpr, tpr, lw=2, color=colors[i % len(colors)],
                label=f"{r['name']} (AUC = {auc:.3f})")

    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5, label="Random baseline")
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("ROC Curves — Model Comparison", fontsize=13, pad=12)
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(alpha=0.3)
    fig.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"ROC curve saved → {save_path}")

    return fig


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """
    Plot a clean, annotated confusion matrix.
    """
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))

    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["On time", "Delayed"])
    ax.set_yticklabels(["On time", "Delayed"])
    ax.set_xlabel("Predicted", fontsize=11)
    ax.set_ylabel("Actual", fontsize=11)
    ax.set_title(f"Confusion Matrix — {model_name}", fontsize=12, pad=10)

    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                    fontsize=14, color="white" if cm[i, j] > cm.max() / 2 else "black")

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def save_metrics(metrics: dict, path: str | Path) -> None:
    """Persist evaluation metrics to JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(metrics, f, indent=2)
    logger.info(f"Metrics saved → {path}")
