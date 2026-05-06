"""Command-line entrypoint for OncoVision evaluation."""

from __future__ import annotations

import argparse
import os
import sys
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
    """Parse evaluation CLI arguments.

    Returns:
        Parsed command-line arguments.
    """
    parser = argparse.ArgumentParser(description="Evaluate a trained OncoVision model.")
    parser.add_argument("--model", type=Path, required=True, help="Path to a trained Keras model checkpoint.")
    parser.add_argument("--data", type=Path, default=None, help="Processed data directory. Defaults to config data.processed_dir.")
    parser.add_argument("--results", type=Path, default=Path("results"), help="Directory where evaluation artifacts will be written.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="Path to the training YAML configuration.")
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"], help="Data split to evaluate.")
    return parser.parse_args()


def main() -> None:
    """Run model evaluation and write metrics artifacts."""
    args = parse_args()

    import numpy as np
    import tensorflow as tf

    from src.evaluation.metrics import save_evaluation_artifacts
    from src.training.trainer import OncoVisionTrainer

    config = load_config(args.config)
    data_dir = args.data or Path(config["data"]["processed_dir"])
    class_names = [str(class_name) for class_name in config["model"]["class_names"]]
    trainer = OncoVisionTrainer(config_path=args.config, seed=int(config["data"]["random_seed"]))
    image_paths, labels = trainer._collect_split(args.split, Path(data_dir))
    dataset = trainer._build_dataset(image_paths, labels, batch_size=int(config["phase2"]["batch_size"]), shuffle=False)

    model = tf.keras.models.load_model(args.model)
    probabilities = model.predict(dataset, verbose=1)
    artifacts = save_evaluation_artifacts(
        y_true=np.asarray(labels, dtype=np.int32),
        y_probabilities=probabilities,
        class_names=class_names,
        plots_dir=args.results / "plots",
        reports_dir=args.results / "reports",
    )
    LOGGER.info("Evaluation artifacts written: %s", artifacts)


if __name__ == "__main__":
    main()
