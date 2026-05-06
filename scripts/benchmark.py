"""CLI entrypoint for the OncoVision benchmark evaluation suite.

Usage:
    python scripts/benchmark.py --model models/checkpoints/best_model.keras
    python scripts/benchmark.py --model models/checkpoints/best_model.keras --quick
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
os.environ["KERAS_HOME"] = str(PROJECT_ROOT / ".keras")
os.environ["HOME"] = str(PROJECT_ROOT)
os.environ["USERPROFILE"] = str(PROJECT_ROOT)

from src.utils.config import DEFAULT_CONFIG_PATH, load_config
from src.utils.logger import get_logger

LOGGER = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse benchmark CLI arguments."""
    parser = argparse.ArgumentParser(description="Run the OncoVision benchmark evaluation suite.")
    parser.add_argument("--model", type=Path, required=True, help="Path to trained Keras model.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="Training config path.")
    parser.add_argument("--output", type=Path, default=None, help="Output directory. Defaults to results/benchmark_<timestamp>.")
    parser.add_argument("--quick", action="store_true", help="Quick mode: fewer bootstrap samples and latency runs.")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"], help="Data split to evaluate.")
    return parser.parse_args()


def main() -> None:
    """Run the full benchmark suite."""
    args = parse_args()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = args.output or Path(f"results/benchmark_{timestamp}")
    output_dir.mkdir(parents=True, exist_ok=True)

    n_bootstrap = 100 if args.quick else 1000
    n_latency_runs = 50 if args.quick else 200

    import numpy as np
    import tensorflow as tf

    from src.evaluation.benchmark import (
        benchmark_ood_detection,
        compute_all_metrics_with_ci,
        generate_ood_corpus,
        profile_latency,
        save_benchmark_results,
    )
    from src.evaluation.calibration import (
        TemperatureScaler,
        compute_ece,
        extract_logits,
        plot_reliability_diagram,
    )
    from src.evaluation.metrics import (
        plot_confusion_matrix,
        plot_precision_recall_curves,
        plot_roc_curves,
    )
    from src.inference.predictor import OncoVisionPredictor
    from src.training.trainer import OncoVisionTrainer

    config = load_config(args.config)
    class_names = [str(c) for c in config["model"]["class_names"]]

    LOGGER.info("=" * 70)
    LOGGER.info("OncoVision Benchmark Suite — %s", timestamp)
    LOGGER.info("Model: %s | Split: %s | Bootstrap: %d", args.model, args.split, n_bootstrap)
    LOGGER.info("=" * 70)

    # --- Load data ---
    trainer = OncoVisionTrainer(config_path=args.config)
    batch_size = int(config["phase2"]["batch_size"])
    image_paths, labels = trainer._collect_split(args.split, Path(config["data"]["processed_dir"]))
    dataset = trainer._build_dataset(image_paths, labels, batch_size=batch_size, shuffle=False)

    model = tf.keras.models.load_model(args.model)
    LOGGER.info("Loaded model with %d parameters", model.count_params())

    # --- 1. Predictions ---
    LOGGER.info("[1/6] Computing predictions on %d images...", len(labels))
    probabilities = model.predict(dataset, verbose=1)
    y_true = np.asarray(labels, dtype=np.int32)

    # --- 2. Metrics with CIs ---
    LOGGER.info("[2/6] Computing metrics with %d-sample bootstrap CIs...", n_bootstrap)
    metrics = compute_all_metrics_with_ci(y_true, probabilities, class_names, n_bootstrap)
    (output_dir / "metrics").mkdir(exist_ok=True)

    # --- 3. Calibration ---
    LOGGER.info("[3/6] Calibration analysis...")
    (output_dir / "calibration").mkdir(exist_ok=True)
    ece_before = compute_ece(y_true, probabilities)

    # Temperature scaling
    try:
        logits = extract_logits(model, dataset)
        scaler = TemperatureScaler()
        temperature = scaler.fit(logits, y_true)
        calibrated_probs = scaler.calibrate(logits)
        ece_after = compute_ece(y_true, calibrated_probs)
        calibration_result = {
            "temperature": temperature,
            "ece_before": ece_before["ece"],
            "ece_after": ece_after["ece"],
            "mce_before": ece_before["mce"],
            "mce_after": ece_after["mce"],
            "improvement": ece_before["ece"] - ece_after["ece"],
        }
        plot_reliability_diagram(
            y_true, probabilities,
            output_dir / "calibration" / "reliability_diagram.png",
            calibrated_probabilities=calibrated_probs,
        )
    except Exception as e:
        LOGGER.warning("Temperature scaling failed: %s. Using uncalibrated ECE.", e)
        calibration_result = {"ece": ece_before["ece"], "mce": ece_before["mce"], "error": str(e)}
        calibrated_probs = None
        plot_reliability_diagram(y_true, probabilities, output_dir / "calibration" / "reliability_diagram.png")

    # --- 4. Plots ---
    LOGGER.info("[4/6] Generating publication plots...")
    (output_dir / "plots").mkdir(exist_ok=True)
    plot_confusion_matrix(y_true, probabilities, class_names, output_dir / "plots" / "confusion_matrix.png")
    plot_confusion_matrix(y_true, probabilities, class_names, output_dir / "plots" / "confusion_matrix_abs.png", normalize=False)
    plot_roc_curves(y_true, probabilities, class_names, output_dir / "plots" / "roc_curves.png")
    plot_precision_recall_curves(y_true, probabilities, class_names, output_dir / "plots" / "pr_curves.png")

    # --- 5. OOD benchmark ---
    LOGGER.info("[5/6] OOD detection benchmark...")
    (output_dir / "ood").mkdir(exist_ok=True)
    predictor = OncoVisionPredictor(model_path=args.model, config_path=args.config)
    ood_corpus = generate_ood_corpus()

    # Load a sample of real in-distribution images
    import cv2
    sample_ids = np.random.RandomState(42).choice(len(image_paths), size=min(50, len(image_paths)), replace=False)
    in_dist_imgs = []
    for idx in sample_ids:
        img = cv2.imread(str(image_paths[idx]))
        if img is not None:
            in_dist_imgs.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    ood_results = benchmark_ood_detection(predictor, in_dist_imgs, ood_corpus)

    # --- 6. Latency ---
    LOGGER.info("[6/6] Latency profiling (%d runs)...", n_latency_runs)
    (output_dir / "latency").mkdir(exist_ok=True)
    latency = profile_latency(predictor, n_runs=n_latency_runs)

    # --- Assemble & save ---
    full_results = {
        "timestamp": timestamp,
        "model_path": str(args.model),
        "split": args.split,
        "n_samples": len(labels),
        "metrics": metrics,
        "calibration": calibration_result,
        "ood": ood_results,
        "latency": latency,
        "headline": {
            "accuracy": f"{metrics['accuracy']['point']:.4f} [{metrics['accuracy']['ci_lower']:.4f}–{metrics['accuracy']['ci_upper']:.4f}]",
            "f1_weighted": f"{metrics['f1_weighted']['point']:.4f} [{metrics['f1_weighted']['ci_lower']:.4f}–{metrics['f1_weighted']['ci_upper']:.4f}]",
            "roc_auc": f"{metrics['roc_auc_macro']['point']:.4f}",
            "ece": f"{calibration_result.get('ece_before', calibration_result.get('ece', 'N/A'))}",
            "ood_auroc": f"{ood_results['auroc']:.4f}",
            "latency_p50": f"{latency['p50_ms']:.1f}ms",
            "throughput": f"{latency['throughput_ips']:.1f} img/s",
        },
    }
    save_benchmark_results(full_results, output_dir)

    # Print summary
    print("\n" + "=" * 70)
    print("BENCHMARK COMPLETE")
    print("=" * 70)
    for k, v in full_results["headline"].items():
        print(f"  {k:20s}: {v}")
    print(f"\n  Results saved to: {output_dir}")
    print("=" * 70)


if __name__ == "__main__":
    main()
