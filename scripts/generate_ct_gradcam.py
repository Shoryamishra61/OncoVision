"""Generate CT Grad-CAM overlays for held-out test samples."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ["KERAS_HOME"] = str(PROJECT_ROOT / ".keras")
os.environ["HOME"] = str(PROJECT_ROOT)
os.environ["USERPROFILE"] = str(PROJECT_ROOT)

CUDA_BIN_DIRS = (
    Path(r"C:\Python310\Lib\site-packages\nvidia\cublas\bin"),
    Path(r"C:\Python310\Lib\site-packages\nvidia\cuda_nvrtc\bin"),
    Path(r"C:\Python310\Lib\site-packages\nvidia\cuda_runtime\bin"),
    Path(r"C:\Python310\Lib\site-packages\nvidia\cudnn\bin"),
    Path(r"C:\Python310\Lib\site-packages\nvidia\cufft\bin"),
    Path(r"C:\Python310\Lib\site-packages\nvidia\curand\bin"),
    Path(r"C:\Python310\Lib\site-packages\nvidia\cusolver\bin"),
    Path(r"C:\Python310\Lib\site-packages\nvidia\cusparse\bin"),
)

for cuda_bin_dir in CUDA_BIN_DIRS:
    if cuda_bin_dir.exists():
        os.environ["PATH"] = f"{cuda_bin_dir};{os.environ['PATH']}"
        if hasattr(os, "add_dll_directory"):
            os.add_dll_directory(str(cuda_bin_dir))

import cv2
import numpy as np
import tensorflow as tf
from PIL import Image, ImageDraw
from tensorflow.keras.applications.resnet50 import preprocess_input

from src.evaluation.gradcam import GradCAMExplainer
from src.utils.config import load_config
from src.utils.logger import get_logger


LOGGER = get_logger(__name__)
DEFAULT_CONFIG_PATH = Path("configs/ct_config.yaml")
DEFAULT_MODEL_PATH = Path("models/ct_checkpoints/best_ct_model.keras")
DEFAULT_OUTPUT_DIR = Path("results/ct_explainability/gradcam_samples")


def parse_args() -> argparse.Namespace:
    """Parse Grad-CAM generation arguments."""
    parser = argparse.ArgumentParser(description="Generate Grad-CAM overlays for CT test samples.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--samples-per-class", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    """Generate CT Grad-CAM sample overlays."""
    args = parse_args()
    config = load_config(args.config)
    image_size = tuple(int(value) for value in config["data"]["image_size"])
    class_names = [str(name) for name in config["model"]["class_names"]]
    test_dir = Path(config["data"]["processed_dir"]) / "test"

    model = tf.keras.models.load_model(args.model)
    LOGGER.info("Loaded CT checkpoint: %s", args.model)
    LOGGER.info("TensorFlow GPU devices: %s", [device.name for device in tf.config.list_physical_devices("GPU")] or "none")
    explainer = GradCAMExplainer(
        model=model,
        target_layer=str(config["model"].get("gradcam_target_layer", "conv5_block3_out")),
        opacity=0.45,
    )

    selected_paths = select_samples(test_dir, class_names, args.samples_per_class, args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records = []
    contact_tiles = []

    for label, image_path in selected_paths:
        original_image, preprocessed_image = load_ct_image(image_path, image_size)
        probabilities = model.predict(preprocessed_image, verbose=0)[0]
        predicted_index = int(np.argmax(probabilities))
        heatmap, overlay = explainer.explain(
            original_image=original_image,
            preprocessed_image=preprocessed_image,
            class_index=predicted_index,
        )

        stem = safe_stem(f"{label}_{image_path.stem}")
        overlay_path = args.output_dir / f"{stem}_gradcam.png"
        original_path = args.output_dir / f"{stem}_original.png"
        heatmap_path = args.output_dir / f"{stem}_heatmap.png"
        Image.fromarray(overlay).save(overlay_path)
        Image.fromarray(original_image).save(original_path)
        Image.fromarray(np.uint8(255 * cv2.resize(heatmap, image_size[::-1]))).save(heatmap_path)

        record = {
            "label": label,
            "image_path": str(image_path),
            "prediction": class_names[predicted_index],
            "confidence": float(probabilities[predicted_index]),
            "probabilities": {
                class_name: float(probabilities[index])
                for index, class_name in enumerate(class_names)
            },
            "overlay_path": str(overlay_path),
            "original_path": str(original_path),
            "heatmap_path": str(heatmap_path),
        }
        records.append(record)
        contact_tiles.append((record, original_image, overlay))
        LOGGER.info(
            "Generated Grad-CAM for %s: true=%s predicted=%s confidence=%.6f",
            image_path.name,
            label,
            class_names[predicted_index],
            float(probabilities[predicted_index]),
        )

    manifest_path = args.output_dir / "manifest.json"
    with manifest_path.open("w", encoding="utf-8") as file:
        json.dump(records, file, indent=2, sort_keys=True)
    build_contact_sheet(contact_tiles, args.output_dir / "contact_sheet.png")
    LOGGER.info("Wrote Grad-CAM manifest: %s", manifest_path)


def select_samples(test_dir: Path, class_names: list[str], samples_per_class: int, seed: int) -> list[tuple[str, Path]]:
    """Select deterministic random samples from each test class."""
    rng = random.Random(seed)
    selected: list[tuple[str, Path]] = []
    for class_name in class_names:
        class_dir = test_dir / class_name
        paths = sorted(path for path in class_dir.glob("*") if path.is_file())
        if len(paths) < samples_per_class:
            raise ValueError(f"Not enough samples in {class_dir}: {len(paths)}")
        for image_path in rng.sample(paths, samples_per_class):
            selected.append((class_name, image_path))
    return selected


def load_ct_image(image_path: Path, image_size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Load a processed CT image as display RGB and ResNet input."""
    bgr_image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if bgr_image is None:
        raise ValueError(f"Unable to read image: {image_path}")
    rgb_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
    height, width = image_size
    resized = cv2.resize(rgb_image, (width, height), interpolation=cv2.INTER_AREA)
    batch = np.expand_dims(resized.astype(np.float32), axis=0)
    batch = preprocess_input(batch)
    return resized, batch


def build_contact_sheet(tiles: list[tuple[dict[str, object], np.ndarray, np.ndarray]], output_path: Path) -> Path:
    """Write a side-by-side original/Grad-CAM contact sheet."""
    tile_width = 448
    tile_height = 252
    label_height = 34
    sheet = Image.new("RGB", (tile_width * 2, (tile_height + label_height) * len(tiles)), "white")
    draw = ImageDraw.Draw(sheet)

    for row, (record, original, overlay) in enumerate(tiles):
        y = row * (tile_height + label_height)
        original_pil = Image.fromarray(original).resize((tile_width, tile_height))
        overlay_pil = Image.fromarray(overlay).resize((tile_width, tile_height))
        sheet.paste(original_pil, (0, y + label_height))
        sheet.paste(overlay_pil, (tile_width, y + label_height))
        text = (
            f"{record['label']} | pred={record['prediction']} | "
            f"conf={float(record['confidence']):.4f} | {Path(str(record['image_path'])).name}"
        )
        draw.text((8, y + 8), text, fill=(0, 0, 0))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path)
    return output_path


def safe_stem(value: str) -> str:
    """Make a filename-safe stem."""
    return "".join(character if character.isalnum() or character in ("-", "_") else "_" for character in value)


if __name__ == "__main__":
    main()
