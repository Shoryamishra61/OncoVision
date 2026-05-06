"""Grad-CAM explainability for OncoVision."""

from __future__ import annotations

import base64
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf
from PIL import Image
from tensorflow.keras import Model

from src.utils.logger import get_logger


LOGGER = get_logger(__name__)


class GradCAMExplainer:
    """Generate Grad-CAM heatmaps and overlays for a Keras classifier."""

    def __init__(self, model: Model, target_layer: str = "conv5_block3_out", opacity: float = 0.45) -> None:
        """Initialize the explainer.

        Args:
            model: Trained Keras model.
            target_layer: Convolutional layer used for Grad-CAM.
            opacity: Heatmap opacity in overlay output.
        """
        self.model = model
        self.target_layer = target_layer
        self.opacity = opacity
        self.grad_model = Model(
            inputs=model.inputs,
            outputs=[model.get_layer(target_layer).output, model.output],
        )

    def generate_heatmap(self, preprocessed_image: np.ndarray, class_index: int | None = None) -> np.ndarray:
        """Generate a normalized Grad-CAM heatmap.

        Args:
            preprocessed_image: Preprocessed model input with shape ``(1, h, w, 3)``.
            class_index: Optional class index. Uses predicted class when omitted.

        Returns:
            Heatmap array normalized to ``[0, 1]``.
        """
        image_tensor = tf.convert_to_tensor(preprocessed_image)
        with tf.GradientTape() as tape:
            conv_outputs, predictions = self.grad_model(image_tensor)
            target_index = class_index if class_index is not None else tf.argmax(predictions[0])
            target_score = predictions[:, target_index]

        gradients = tape.gradient(target_score, conv_outputs)
        pooled_gradients = tf.reduce_mean(gradients, axis=(0, 1, 2))
        conv_outputs = conv_outputs[0]
        heatmap = tf.reduce_sum(conv_outputs * pooled_gradients, axis=-1)
        heatmap = tf.maximum(heatmap, 0)
        heatmap_max = tf.reduce_max(heatmap)
        if float(heatmap_max) == 0.0:
            return np.zeros(heatmap.shape, dtype=np.float32)
        return (heatmap / heatmap_max).numpy().astype(np.float32)

    def overlay_heatmap(self, original_image: np.ndarray, heatmap: np.ndarray) -> np.ndarray:
        """Overlay a Grad-CAM heatmap on an RGB image.

        Args:
            original_image: RGB source image.
            heatmap: Normalized heatmap array.

        Returns:
            RGB overlay image.
        """
        height, width = original_image.shape[:2]
        resized_heatmap = cv2.resize(heatmap, (width, height), interpolation=cv2.INTER_LINEAR)
        heatmap_uint8 = np.uint8(255 * resized_heatmap)
        colored_heatmap = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
        colored_heatmap = cv2.cvtColor(colored_heatmap, cv2.COLOR_BGR2RGB)
        overlay = cv2.addWeighted(original_image.astype(np.uint8), 1.0 - self.opacity, colored_heatmap, self.opacity, 0)
        return overlay.astype(np.uint8)

    def explain(
        self,
        original_image: np.ndarray,
        preprocessed_image: np.ndarray,
        class_index: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Generate both heatmap and RGB overlay.

        Args:
            original_image: RGB source image.
            preprocessed_image: Preprocessed model input.
            class_index: Optional target class index.

        Returns:
            Tuple of normalized heatmap and RGB overlay image.
        """
        heatmap = self.generate_heatmap(preprocessed_image, class_index)
        overlay = self.overlay_heatmap(original_image, heatmap)
        return heatmap, overlay

    def explain_base64(
        self,
        original_image: np.ndarray,
        preprocessed_image: np.ndarray,
        class_index: int | None = None,
    ) -> str:
        """Generate a base64-encoded PNG Grad-CAM overlay.

        Args:
            original_image: RGB source image.
            preprocessed_image: Preprocessed model input.
            class_index: Optional target class index.

        Returns:
            Data URI containing a PNG overlay.
        """
        _, overlay = self.explain(original_image, preprocessed_image, class_index)
        return image_to_base64_png(overlay)

    def save_overlay(
        self,
        original_image: np.ndarray,
        preprocessed_image: np.ndarray,
        output_path: str | Path,
        class_index: int | None = None,
    ) -> Path:
        """Save a Grad-CAM overlay to disk.

        Args:
            original_image: RGB source image.
            preprocessed_image: Preprocessed model input.
            output_path: Destination PNG path.
            class_index: Optional target class index.

        Returns:
            Written path.
        """
        _, overlay = self.explain(original_image, preprocessed_image, class_index)
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(overlay).save(path, format="PNG")
        LOGGER.info("Saved Grad-CAM overlay: %s", path)
        return path


def image_to_base64_png(image: np.ndarray) -> str:
    """Encode an RGB image as a PNG data URI.

    Args:
        image: RGB image array.

    Returns:
        PNG data URI.
    """
    buffer = BytesIO()
    Image.fromarray(image.astype(np.uint8)).save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"
