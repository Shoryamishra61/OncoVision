"""Command-line entrypoint for CT data cleaning and split regeneration."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.download_ct import CT_CONFIG_PATH, preprocess_ct_dataset
from src.utils.logger import get_logger


LOGGER = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse CT cleaning CLI arguments."""
    parser = argparse.ArgumentParser(description="Regenerate cleaned CT processed splits.")
    parser.add_argument(
        "--config",
        type=Path,
        default=CT_CONFIG_PATH,
        help="Path to the CT YAML configuration.",
    )
    return parser.parse_args()


def main() -> None:
    """Run CT auto-crop preprocessing from data/ct_raw to data/ct_processed."""
    args = parse_args()
    counts = preprocess_ct_dataset(config_path=args.config)
    LOGGER.info("CT cleaning complete: %s", counts)


if __name__ == "__main__":
    main()
