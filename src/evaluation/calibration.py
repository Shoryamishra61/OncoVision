"""Post-hoc calibration and calibration diagnostics for OncoVision.

Implements temperature scaling (Guo et al., 2017) and standard calibration
metrics used in the medical-imaging literature.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax

from src.utils.logger import get_logger


LOGGER = get_logger(__name__)


# ---------------------------------------------------------------------------
# Expected Calibration Error
# ---------------------------------------------------------------------------


def compute_ece(
    y_true: np.ndarray,
    y_probabilities: np.ndarray,
    n_bins: int = 15,
) -> dict[str, Any]:
    """Compute Expected and Maximum Calibration Error.

    Uses equal-width binning on the predicted confidence (max probability).

    Args:
        y_true: Integer ground-truth labels of shape ``(n,)``.
        y_probabilities: Predicted probabilities of shape ``(n, classes)``.
        n_bins: Number of confidence bins.

    Returns:
        Dictionary with ``ece``, ``mce``, and per-bin details.
    """
    y_pred = np.argmax(y_probabilities, axis=1)
    confidences = np.max(y_probabilities, axis=1)
    accuracies = (y_pred == y_true).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins: list[dict[str, Any]] = []
    ece = 0.0
    mce = 0.0
    total = len(y_true)

    for bin_lower, bin_upper in zip(bin_edges[:-1], bin_edges[1:]):
        mask = (confidences > bin_lower) & (confidences <= bin_upper)
        count = int(mask.sum())
        if count == 0:
            bins.append({
                "lower": float(bin_lower),
                "upper": float(bin_upper),
                "count": 0,
                "avg_confidence": 0.0,
                "avg_accuracy": 0.0,
                "gap": 0.0,
            })
            continue

        avg_conf = float(confidences[mask].mean())
        avg_acc = float(accuracies[mask].mean())
        gap = abs(avg_acc - avg_conf)
        ece += (count / total) * gap
        mce = max(mce, gap)

        bins.append({
            "lower": float(bin_lower),
            "upper": float(bin_upper),
            "count": count,
            "avg_confidence": avg_conf,
            "avg_accuracy": avg_acc,
            "gap": gap,
        })

    return {
        "ece": float(ece),
        "mce": float(mce),
        "n_bins": n_bins,
        "bins": bins,
    }


# ---------------------------------------------------------------------------
# Temperature Scaling
# ---------------------------------------------------------------------------


class TemperatureScaler:
    """Learn an optimal temperature for post-hoc calibration.

    Temperature scaling divides logits by a scalar *T* before softmax.
    *T* is optimized to minimize negative log-likelihood on a validation set.

    Reference:
        Guo, C. et al. "On Calibration of Modern Neural Networks." ICML 2017.
    """

    def __init__(self) -> None:
        self.temperature: float = 1.0
        self._fitted: bool = False

    def fit(
        self,
        logits: np.ndarray,
        y_true: np.ndarray,
        bounds: tuple[float, float] = (0.1, 10.0),
    ) -> float:
        """Find the temperature that minimizes NLL on a calibration set.

        Args:
            logits: Pre-softmax model outputs of shape ``(n, classes)``.
            y_true: Integer ground-truth labels of shape ``(n,)``.
            bounds: Search bounds for the temperature parameter.

        Returns:
            Optimal temperature value.
        """

        def _nll(temperature: float) -> float:
            scaled = softmax(logits / temperature, axis=1)
            # Clip to avoid log(0)
            scaled = np.clip(scaled, 1e-12, 1.0)
            log_probs = np.log(scaled[np.arange(len(y_true)), y_true])
            return float(-log_probs.mean())

        result = minimize_scalar(_nll, bounds=bounds, method="bounded")
        self.temperature = float(result.x)
        self._fitted = True
        LOGGER.info(
            "Temperature scaling: T=%.4f (NLL %.4f → %.4f)",
            self.temperature,
            _nll(1.0),
            _nll(self.temperature),
        )
        return self.temperature

    def calibrate(self, logits: np.ndarray) -> np.ndarray:
        """Apply learned temperature to logits.

        Args:
            logits: Pre-softmax model outputs.

        Returns:
            Calibrated probability distribution.
        """
        if not self._fitted:
            LOGGER.warning("TemperatureScaler has not been fitted; using T=1.0")
        return softmax(logits / self.temperature, axis=1)


def extract_logits(model: Any, preprocessed_batch: np.ndarray) -> np.ndarray:
    """Extract pre-softmax logits from an OncoVision model.

    Builds a sub-model that terminates before the final softmax activation,
    so we get raw logits suitable for temperature scaling.

    Args:
        model: Trained Keras model with a ``predictions`` layer.
        preprocessed_batch: Batched model input.

    Returns:
        Logit array of shape ``(batch, num_classes)``.
    """
    import tensorflow as tf

    # Find the predictions dense layer and get its pre-activation output
    pred_layer = model.get_layer("predictions")
    # Dense layer's kernel and bias give us logits
    weights, bias = pred_layer.get_weights()
    # Get the input to the predictions layer (output of last dropout)
    prev_output = pred_layer.input
    logit_model = tf.keras.Model(inputs=model.inputs, outputs=prev_output)
    features = logit_model.predict(preprocessed_batch, verbose=0)
    logits = features @ weights + bias
    return logits


# ---------------------------------------------------------------------------
# Reliability Diagram
# ---------------------------------------------------------------------------


def plot_reliability_diagram(
    y_true: np.ndarray,
    y_probabilities: np.ndarray,
    output_path: str | Path,
    n_bins: int = 15,
    calibrated_probabilities: np.ndarray | None = None,
) -> Path:
    """Generate a publication-quality reliability diagram.

    Args:
        y_true: Integer ground-truth labels.
        y_probabilities: Uncalibrated predicted probabilities.
        output_path: Destination image path.
        n_bins: Number of confidence bins.
        calibrated_probabilities: Optional calibrated probabilities for overlay.

    Returns:
        Written path.
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Reliability Diagram — Calibration Analysis", fontsize=14, fontweight="bold")

    for ax_idx, (probs, label, color) in enumerate([
        (y_probabilities, "Uncalibrated", "#e74c3c"),
        (calibrated_probabilities, "Temperature-Scaled", "#2ecc71"),
    ]):
        ax = axes[ax_idx]
        if probs is None:
            ax.set_visible(False)
            continue

        cal = compute_ece(y_true, probs, n_bins=n_bins)

        bin_centers = []
        bin_accs = []
        bin_counts = []
        for b in cal["bins"]:
            if b["count"] > 0:
                bin_centers.append(b["avg_confidence"])
                bin_accs.append(b["avg_accuracy"])
                bin_counts.append(b["count"])

        ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Perfect calibration")
        ax.bar(
            bin_centers, bin_accs,
            width=1.0 / n_bins * 0.8,
            alpha=0.7,
            color=color,
            edgecolor="white",
            label=f"{label} (ECE={cal['ece']:.4f})",
        )
        ax.set_xlabel("Mean Predicted Confidence", fontsize=11)
        ax.set_ylabel("Fraction of Positives", fontsize=11)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.legend(loc="upper left", fontsize=9)
        ax.set_title(f"{label}", fontsize=12)
        ax.set_aspect("equal")

    plt.tight_layout()
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()
    LOGGER.info("Saved reliability diagram: %s", path)
    return path
