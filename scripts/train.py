"""Command-line entrypoint for OncoVision training."""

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

from src.utils.config import DEFAULT_CONFIG_PATH
from src.utils.logger import get_logger


LOGGER = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse training CLI arguments.

    Returns:
        Parsed command-line arguments.
    """
    parser = argparse.ArgumentParser(description="Train the OncoVision ResNet-50 classifier.")
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to the training YAML configuration.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible training.",
    )
    parser.add_argument(
        "--resume-from",
        type=Path,
        default=None,
        help="Path to a saved Keras checkpoint to resume from.",
    )
    parser.add_argument(
        "--resume-phase",
        choices=("phase1", "phase2"),
        default="phase2",
        help="Training phase to resume when --resume-from is provided.",
    )
    parser.add_argument(
        "--initial-epoch",
        type=int,
        default=0,
        help="Zero-based epoch index already completed when resuming.",
    )
    return parser.parse_args()


def main() -> None:
    """Run the OncoVision training pipeline."""
    args = parse_args()
    from src.training.trainer import OncoVisionTrainer

    trainer = OncoVisionTrainer(config_path=args.config, seed=args.seed)
    if args.resume_from is not None:
        trainer.resume_from_checkpoint(
            checkpoint_path=args.resume_from,
            phase_name=args.resume_phase,
            initial_epoch=args.initial_epoch,
        )
    else:
        trainer.train()
    LOGGER.info("Training complete")


if __name__ == "__main__":
    main()
