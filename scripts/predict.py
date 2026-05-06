"""Command-line prediction entrypoint for OncoVision."""

from __future__ import annotations

import argparse
import json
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
    """Parse prediction CLI arguments.

    Returns:
        Parsed command-line arguments.
    """
    parser = argparse.ArgumentParser(description="Run OncoVision prediction on a single image.")
    parser.add_argument("--image", type=Path, required=True, help="JPEG or PNG image path.")
    parser.add_argument("--model", type=Path, default=None, help="Model checkpoint path. Defaults to config api.model_path.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="Path to the training YAML configuration.")
    parser.add_argument("--explain", action="store_true", help="Include a Grad-CAM base64 overlay in the output.")
    return parser.parse_args()


def main() -> None:
    """Run prediction and write JSON to stdout."""
    args = parse_args()

    from src.inference.predictor import OncoVisionPredictor

    config = load_config(args.config)
    model_path = args.model or Path(config["api"]["model_path"])
    image_bytes = args.image.read_bytes()
    predictor = OncoVisionPredictor(model_path=model_path, config_path=args.config)
    result = (
        predictor.predict_with_explanation_bytes(image_bytes)
        if args.explain
        else predictor.predict_bytes(image_bytes)
    )
    LOGGER.info("Prediction complete for %s", args.image)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
