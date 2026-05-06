"""Evaluation metrics and reporting utilities for OncoVision."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize

from src.utils.logger import get_logger


LOGGER = get_logger(__name__)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_probabilities: np.ndarray,
    class_names: list[str],
) -> dict[str, Any]:
    """Compute classification metrics from labels and predicted probabilities.

    Args:
        y_true: Integer ground-truth labels.
        y_probabilities: Predicted class probabilities with shape ``(n, classes)``.
        class_names: Ordered class names.

    Returns:
        JSON-serializable metrics dictionary.
    """
    y_pred = np.argmax(y_probabilities, axis=1)
    y_true_binary = _binarize_for_roc(y_true, len(class_names))
    roc_auc_macro = _macro_roc_auc(y_true_binary, y_probabilities)

    report = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_weighted": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "roc_auc_macro": float(roc_auc_macro),
        "classification_report": _json_safe(report),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "normalized_confusion_matrix": confusion_matrix(y_true, y_pred, normalize="true").tolist(),
    }
    LOGGER.info("Computed evaluation metrics: accuracy=%.4f f1=%.4f auc=%.4f", metrics["accuracy"], metrics["f1_weighted"], metrics["roc_auc_macro"])
    return metrics


def save_metrics_report(metrics: dict[str, Any], output_path: str | Path) -> Path:
    """Save metrics as formatted JSON.

    Args:
        metrics: Metrics dictionary.
        output_path: Destination JSON path.

    Returns:
        Written path.
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("w", encoding="utf-8") as file:
            json.dump(metrics, file, indent=2, sort_keys=True)
    except OSError:
        LOGGER.exception("Failed to write metrics report: %s", path)
        raise
    return path


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_probabilities: np.ndarray,
    class_names: list[str],
    output_path: str | Path,
    normalize: bool = True,
) -> Path:
    """Generate and save a confusion-matrix heatmap.

    Args:
        y_true: Integer ground-truth labels.
        y_probabilities: Predicted class probabilities.
        class_names: Ordered class names.
        output_path: Destination image path.
        normalize: Whether to normalize rows.

    Returns:
        Written path.
    """
    y_pred = np.argmax(y_probabilities, axis=1)
    matrix = confusion_matrix(y_true, y_pred, normalize="true" if normalize else None)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 6))
    sns.heatmap(
        matrix,
        annot=True,
        fmt=".2f" if normalize else "d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
    )
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()
    LOGGER.info("Saved confusion matrix: %s", path)
    return path


def plot_roc_curves(
    y_true: np.ndarray,
    y_probabilities: np.ndarray,
    class_names: list[str],
    output_path: str | Path,
) -> Path:
    """Generate and save one-vs-rest ROC curves.

    Args:
        y_true: Integer ground-truth labels.
        y_probabilities: Predicted class probabilities.
        class_names: Ordered class names.
        output_path: Destination image path.

    Returns:
        Written path.
    """
    y_true_binary = _binarize_for_roc(y_true, len(class_names))
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 6))
    for class_index, class_name in enumerate(class_names):
        false_positive_rate, true_positive_rate, _ = roc_curve(y_true_binary[:, class_index], y_probabilities[:, class_index])
        class_auc = auc(false_positive_rate, true_positive_rate)
        plt.plot(false_positive_rate, true_positive_rate, label=f"{class_name} AUC={class_auc:.3f}")

    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()
    LOGGER.info("Saved ROC curves: %s", path)
    return path


def plot_precision_recall_curves(
    y_true: np.ndarray,
    y_probabilities: np.ndarray,
    class_names: list[str],
    output_path: str | Path,
) -> Path:
    """Generate and save one-vs-rest precision-recall curves.

    Args:
        y_true: Integer ground-truth labels.
        y_probabilities: Predicted class probabilities.
        class_names: Ordered class names.
        output_path: Destination image path.

    Returns:
        Written path.
    """
    y_true_binary = _binarize_for_roc(y_true, len(class_names))
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 6))
    for class_index, class_name in enumerate(class_names):
        precision, recall, _ = precision_recall_curve(y_true_binary[:, class_index], y_probabilities[:, class_index])
        pr_auc = auc(recall, precision)
        plt.plot(recall, precision, label=f"{class_name} AUC={pr_auc:.3f}")

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.legend(loc="lower left")
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()
    LOGGER.info("Saved precision-recall curves: %s", path)
    return path


def save_evaluation_artifacts(
    y_true: np.ndarray,
    y_probabilities: np.ndarray,
    class_names: list[str],
    plots_dir: str | Path,
    reports_dir: str | Path,
) -> dict[str, Path]:
    """Save all evaluation reports and plots.

    Args:
        y_true: Integer ground-truth labels.
        y_probabilities: Predicted class probabilities.
        class_names: Ordered class names.
        plots_dir: Plot output directory.
        reports_dir: Report output directory.

    Returns:
        Mapping of artifact names to paths.
    """
    metrics = compute_classification_metrics(y_true, y_probabilities, class_names)
    return {
        "metrics_report": save_metrics_report(metrics, Path(reports_dir) / "classification_report.json"),
        "confusion_matrix": plot_confusion_matrix(y_true, y_probabilities, class_names, Path(plots_dir) / "confusion_matrix.png"),
        "roc_curves": plot_roc_curves(y_true, y_probabilities, class_names, Path(plots_dir) / "roc_curves.png"),
        "precision_recall_curves": plot_precision_recall_curves(y_true, y_probabilities, class_names, Path(plots_dir) / "precision_recall_curves.png"),
    }


def _json_safe(value: Any) -> Any:
    """Recursively convert NumPy values into JSON-safe Python objects.

    Args:
        value: Value to convert.

    Returns:
        JSON-safe value.
    """
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _binarize_for_roc(y_true: np.ndarray, class_count: int) -> np.ndarray:
    """Return one-vs-rest labels with one column per class."""
    y_true_binary = label_binarize(y_true, classes=np.arange(class_count))
    if class_count == 2 and y_true_binary.shape[1] == 1:
        return np.column_stack([1 - y_true_binary[:, 0], y_true_binary[:, 0]])
    return y_true_binary


def _macro_roc_auc(y_true_binary: np.ndarray, y_probabilities: np.ndarray) -> float:
    """Compute macro ROC AUC for binary and multiclass probability outputs."""
    auc_values = [
        roc_auc_score(y_true_binary[:, class_index], y_probabilities[:, class_index])
        for class_index in range(y_probabilities.shape[1])
    ]
    return float(np.mean(auc_values))
