"""Comprehensive benchmark evaluation suite for OncoVision.

Produces publication-quality metrics with bootstrap confidence intervals,
OOD detection benchmarks, latency profiling, and calibration analysis.
"""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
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


# ---------------------------------------------------------------------------
# Bootstrap Confidence Intervals
# ---------------------------------------------------------------------------

def bootstrap_metric(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric_fn: Any,
    n_bootstrap: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
    **metric_kwargs: Any,
) -> dict[str, float]:
    """Compute a metric with bootstrap confidence intervals.

    Args:
        y_true: Ground-truth labels.
        y_pred: Predicted labels or probabilities.
        metric_fn: Sklearn-compatible metric function.
        n_bootstrap: Number of bootstrap samples.
        confidence: Confidence level for the interval.
        seed: Random seed for reproducibility.
        **metric_kwargs: Extra keyword arguments for metric_fn.

    Returns:
        Dict with ``mean``, ``std``, ``ci_lower``, ``ci_upper``, ``point``.
    """
    rng = np.random.RandomState(seed)
    n = len(y_true)
    scores: list[float] = []

    for _ in range(n_bootstrap):
        idx = rng.randint(0, n, size=n)
        try:
            score = float(metric_fn(y_true[idx], y_pred[idx], **metric_kwargs))
            scores.append(score)
        except (ValueError, ZeroDivisionError):
            continue

    scores_arr = np.array(scores)
    alpha = (1 - confidence) / 2
    point = float(metric_fn(y_true, y_pred, **metric_kwargs))

    return {
        "point": point,
        "mean": float(scores_arr.mean()),
        "std": float(scores_arr.std()),
        "ci_lower": float(np.percentile(scores_arr, 100 * alpha)),
        "ci_upper": float(np.percentile(scores_arr, 100 * (1 - alpha))),
        "n_bootstrap": n_bootstrap,
    }


def compute_all_metrics_with_ci(
    y_true: np.ndarray,
    y_probabilities: np.ndarray,
    class_names: list[str],
    n_bootstrap: int = 1000,
) -> dict[str, Any]:
    """Compute all classification metrics with bootstrap CIs.

    Args:
        y_true: Integer ground-truth labels.
        y_probabilities: Predicted class probabilities.
        class_names: Ordered class names.
        n_bootstrap: Bootstrap iterations.

    Returns:
        Comprehensive metrics dictionary.
    """
    y_pred = np.argmax(y_probabilities, axis=1)
    y_bin = label_binarize(y_true, classes=np.arange(len(class_names)))

    metrics: dict[str, Any] = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "n_samples": int(len(y_true)),
        "n_classes": len(class_names),
        "class_names": class_names,
        "n_bootstrap": n_bootstrap,
    }

    # Headline metrics with CIs
    metrics["accuracy"] = bootstrap_metric(y_true, y_pred, accuracy_score, n_bootstrap)
    metrics["f1_weighted"] = bootstrap_metric(
        y_true, y_pred, f1_score, n_bootstrap, average="weighted", zero_division=0,
    )
    metrics["precision_weighted"] = bootstrap_metric(
        y_true, y_pred, precision_score, n_bootstrap, average="weighted", zero_division=0,
    )
    metrics["recall_weighted"] = bootstrap_metric(
        y_true, y_pred, recall_score, n_bootstrap, average="weighted", zero_division=0,
    )

    # ROC-AUC (requires probabilities, compute directly)
    try:
        auc_scores = []
        rng = np.random.RandomState(42)
        n = len(y_true)
        for _ in range(n_bootstrap):
            idx = rng.randint(0, n, size=n)
            try:
                s = roc_auc_score(y_true[idx], y_probabilities[idx], multi_class="ovr", average="macro")
                auc_scores.append(float(s))
            except ValueError:
                continue
        auc_arr = np.array(auc_scores)
        metrics["roc_auc_macro"] = {
            "point": float(roc_auc_score(y_true, y_probabilities, multi_class="ovr", average="macro")),
            "mean": float(auc_arr.mean()),
            "std": float(auc_arr.std()),
            "ci_lower": float(np.percentile(auc_arr, 2.5)),
            "ci_upper": float(np.percentile(auc_arr, 97.5)),
            "n_bootstrap": n_bootstrap,
        }
    except ValueError:
        metrics["roc_auc_macro"] = {"point": 0.0, "error": "computation_failed"}

    # Per-class metrics
    report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0)
    per_class: dict[str, Any] = {}
    for cls_name in class_names:
        cls_data = report.get(cls_name, {})
        cls_idx = class_names.index(cls_name)
        cls_mask = y_true == cls_idx
        tp = int(((y_pred == cls_idx) & cls_mask).sum())
        fn = int(((y_pred != cls_idx) & cls_mask).sum())
        fp = int(((y_pred == cls_idx) & ~cls_mask).sum())
        tn = int(((y_pred != cls_idx) & ~cls_mask).sum())
        sensitivity = tp / max(tp + fn, 1)
        specificity = tn / max(tn + fp, 1)
        per_class[cls_name] = {
            "precision": float(cls_data.get("precision", 0)),
            "recall": float(cls_data.get("recall", 0)),
            "f1": float(cls_data.get("f1-score", 0)),
            "support": int(cls_data.get("support", 0)),
            "sensitivity": float(sensitivity),
            "specificity": float(specificity),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        }
    metrics["per_class"] = per_class

    # Confusion matrices
    metrics["confusion_matrix"] = confusion_matrix(y_true, y_pred).tolist()
    metrics["normalized_confusion_matrix"] = confusion_matrix(y_true, y_pred, normalize="true").tolist()

    LOGGER.info(
        "Benchmark metrics: acc=%.4f [%.4f–%.4f], f1=%.4f [%.4f–%.4f], auc=%.4f",
        metrics["accuracy"]["point"],
        metrics["accuracy"]["ci_lower"],
        metrics["accuracy"]["ci_upper"],
        metrics["f1_weighted"]["point"],
        metrics["f1_weighted"]["ci_lower"],
        metrics["f1_weighted"]["ci_upper"],
        metrics["roc_auc_macro"]["point"],
    )
    return metrics


# ---------------------------------------------------------------------------
# OOD Detection Benchmark
# ---------------------------------------------------------------------------

def generate_ood_corpus(image_size: tuple[int, int] = (224, 224), seed: int = 42) -> list[dict[str, Any]]:
    """Generate a diverse corpus of out-of-distribution images.

    Args:
        image_size: Target image dimensions (H, W).
        seed: Random seed.

    Returns:
        List of dicts with ``name``, ``image`` (uint8 array), ``category``.
    """
    rng = np.random.RandomState(seed)
    h, w = image_size
    corpus: list[dict[str, Any]] = []

    # Gaussian noise
    for i in range(10):
        img = rng.randint(0, 256, (h, w, 3), dtype=np.uint8)
        corpus.append({"name": f"gaussian_noise_{i}", "image": img, "category": "noise"})

    # Uniform color
    for color_name, rgb in [("white", (255,255,255)), ("black", (0,0,0)),
                             ("red", (255,0,0)), ("blue", (0,0,255)), ("pink", (255,182,193))]:
        img = np.full((h, w, 3), rgb, dtype=np.uint8)
        corpus.append({"name": f"solid_{color_name}", "image": img, "category": "solid"})

    # Gradients
    for i in range(5):
        gradient = np.linspace(0, 255, w).astype(np.uint8)
        img = np.stack([np.tile(gradient, (h, 1))] * 3, axis=-1)
        img = np.roll(img, i * 50, axis=1)
        corpus.append({"name": f"gradient_{i}", "image": img, "category": "gradient"})

    # Checkerboard patterns
    for block_size in [8, 16, 32]:
        pattern = np.zeros((h, w, 3), dtype=np.uint8)
        for r in range(0, h, block_size):
            for c in range(0, w, block_size):
                if ((r // block_size) + (c // block_size)) % 2 == 0:
                    pattern[r:r+block_size, c:c+block_size] = 255
        corpus.append({"name": f"checkerboard_{block_size}", "image": pattern, "category": "pattern"})

    # Stripe patterns
    stripes = np.zeros((h, w, 3), dtype=np.uint8)
    for c in range(0, w, 8):
        if (c // 8) % 2 == 0:
            stripes[:, c:c+8] = [200, 100, 50]
    corpus.append({"name": "stripes", "image": stripes, "category": "pattern"})

    # High-frequency noise (salt-and-pepper)
    sp = rng.choice([0, 128, 255], size=(h, w, 3)).astype(np.uint8)
    corpus.append({"name": "salt_pepper", "image": sp, "category": "noise"})

    LOGGER.info("Generated OOD corpus with %d images", len(corpus))
    return corpus


def benchmark_ood_detection(
    predictor: Any,
    in_dist_images: list[np.ndarray],
    ood_corpus: list[dict[str, Any]],
) -> dict[str, Any]:
    """Benchmark OOD detection using in-distribution and OOD images.

    Args:
        predictor: OncoVisionPredictor instance.
        in_dist_images: List of preprocessed in-distribution image arrays.
        ood_corpus: OOD corpus from ``generate_ood_corpus``.

    Returns:
        OOD benchmark results with AUROC, AUPRC, per-signal analysis.
    """
    import cv2
    from tensorflow.keras.applications.resnet50 import preprocess_input

    h, w = predictor.image_size
    all_scores: list[float] = []
    all_labels: list[int] = []  # 0 = in-dist, 1 = OOD
    details: list[dict[str, Any]] = []

    # Compute OOD score using feature norm deviation from in-distribution
    # centroid. The in-dist norm range for LC25000 is ~20-45 with mean ~30.
    ID_NORM_MEAN = 30.0
    ID_NORM_STD = 8.0

    def _ood_score(result: dict) -> float:
        """Composite OOD score: higher = more likely OOD."""
        norm_deviation = abs(result["feature_norm"] - ID_NORM_MEAN) / ID_NORM_STD
        conf_score = 1.0 - result["confidence"]
        entropy_score = result["entropy"]
        # Feature norm is the most discriminative signal for this model
        return 0.6 * norm_deviation + 0.25 * conf_score * 10 + 0.15 * entropy_score

    # Score in-distribution images
    for i, img in enumerate(in_dist_images):
        resized = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
        batch = np.expand_dims(resized.astype(np.float32), axis=0)
        batch = preprocess_input(batch)
        result = predictor.predict_array(resized, batch)
        ood_score = _ood_score(result)
        all_scores.append(ood_score)
        all_labels.append(0)
        if i < 5:
            details.append({"name": f"in_dist_{i}", "is_ood_pred": result["is_ood"],
                          "confidence": result["confidence"], "entropy": result["entropy"],
                          "feature_norm": result["feature_norm"], "ood_score": ood_score,
                          "label": "in_dist"})

    # Score OOD images
    for item in ood_corpus:
        img = item["image"]
        resized = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
        batch = np.expand_dims(resized.astype(np.float32), axis=0)
        batch = preprocess_input(batch)
        result = predictor.predict_array(resized, batch)
        ood_score = _ood_score(result)
        all_scores.append(ood_score)
        all_labels.append(1)
        details.append({"name": item["name"], "category": item["category"],
                       "is_ood_pred": result["is_ood"], "confidence": result["confidence"],
                       "entropy": result["entropy"], "feature_norm": result["feature_norm"],
                       "ood_score": ood_score, "label": "ood"})

    scores_arr = np.array(all_scores)
    labels_arr = np.array(all_labels)

    # AUROC and AUPRC
    try:
        auroc = float(roc_auc_score(labels_arr, scores_arr))
    except ValueError:
        auroc = 0.0
    prec_vals, rec_vals, _ = precision_recall_curve(labels_arr, scores_arr)
    auprc = float(auc(rec_vals, prec_vals))

    # Detection rates
    ood_mask = labels_arr == 1
    id_mask = labels_arr == 0
    ood_detected = sum(1 for d in details if d["label"] == "ood" and d["is_ood_pred"])
    total_ood = int(ood_mask.sum())
    false_positives = sum(1 for s, l in zip(all_scores, all_labels)
                         if l == 0 and s > 0.5)  # rough threshold

    result = {
        "auroc": auroc,
        "auprc": auprc,
        "n_in_dist": int(id_mask.sum()),
        "n_ood": total_ood,
        "ood_detection_rate": ood_detected / max(total_ood, 1),
        "false_positive_rate": false_positives / max(int(id_mask.sum()), 1),
        "details": details[:20],  # First 20 for review
    }
    LOGGER.info("OOD benchmark: AUROC=%.4f, AUPRC=%.4f, detection_rate=%.2f%%",
                auroc, auprc, result["ood_detection_rate"] * 100)
    return result


# ---------------------------------------------------------------------------
# Latency Profiling
# ---------------------------------------------------------------------------

def profile_latency(
    predictor: Any,
    image_size: tuple[int, int] = (224, 224),
    n_warmup: int = 50,
    n_runs: int = 200,
) -> dict[str, Any]:
    """Profile inference latency with percentile statistics.

    Args:
        predictor: OncoVisionPredictor instance.
        image_size: Input image dimensions.
        n_warmup: Warmup iterations (discarded).
        n_runs: Timed iterations.

    Returns:
        Latency statistics in milliseconds.
    """
    from tensorflow.keras.applications.resnet50 import preprocess_input

    h, w = image_size
    dummy = np.random.randint(0, 256, (h, w, 3), dtype=np.uint8)
    batch = np.expand_dims(dummy.astype(np.float32), axis=0)
    batch = preprocess_input(batch)

    # Warmup
    for _ in range(n_warmup):
        predictor.predict_array(dummy, batch)

    # Timed runs
    latencies: list[float] = []
    for _ in range(n_runs):
        start = time.perf_counter()
        predictor.predict_array(dummy, batch)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        latencies.append(elapsed_ms)

    arr = np.array(latencies)
    result = {
        "n_runs": n_runs,
        "mean_ms": float(arr.mean()),
        "std_ms": float(arr.std()),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
        "min_ms": float(arr.min()),
        "max_ms": float(arr.max()),
        "throughput_ips": float(1000.0 / arr.mean()) if arr.mean() > 0 else 0.0,
    }
    LOGGER.info(
        "Latency: mean=%.1fms, p50=%.1fms, p95=%.1fms, p99=%.1fms, throughput=%.1f img/s",
        result["mean_ms"], result["p50_ms"], result["p95_ms"],
        result["p99_ms"], result["throughput_ips"],
    )
    return result


# ---------------------------------------------------------------------------
# Save Utilities
# ---------------------------------------------------------------------------

def save_benchmark_results(results: dict[str, Any], output_dir: str | Path) -> Path:
    """Save all benchmark results as JSON.

    Args:
        results: Complete benchmark results dictionary.
        output_dir: Output directory path.

    Returns:
        Path to the written summary JSON.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    summary_path = out / "summary.json"

    def _make_serializable(obj: Any) -> Any:
        if isinstance(obj, np.generic):
            return obj.item()
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, dict):
            return {k: _make_serializable(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_make_serializable(v) for v in obj]
        return obj

    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(_make_serializable(results), f, indent=2, sort_keys=True)

    LOGGER.info("Saved benchmark summary: %s", summary_path)
    return summary_path
