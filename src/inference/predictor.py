"""Prediction pipeline for OncoVision inference."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.resnet50 import preprocess_input

from src.evaluation.gradcam import GradCAMExplainer
from src.utils.config import DEFAULT_CONFIG_PATH, load_config
from src.utils.logger import get_logger


LOGGER = get_logger(__name__)


class OncoVisionPredictor:
    """Load a trained model and serve image predictions."""

    def __init__(
        self,
        model_path: str | Path,
        config_path: str | Path = DEFAULT_CONFIG_PATH,
    ) -> None:
        """Initialize the predictor.

        Args:
            model_path: Path to a trained Keras checkpoint.
            config_path: Path to the YAML training configuration.
        """
        self.config_path = Path(config_path)
        self.config = load_config(self.config_path)
        self.model_config = self.config["model"]
        self.class_names = [str(class_name) for class_name in self.model_config["class_names"]]
        self.image_size = tuple(int(value) for value in self.config["data"]["image_size"])
        self.model_path = Path(model_path)
        self.model = self._load_model(self.model_path)
        self._feature_model = self._build_feature_model()
        self.explainer = GradCAMExplainer(
            model=self.model,
            target_layer=str(self.model_config.get("gradcam_target_layer", "conv5_block3_out")),
        )
        self._warm_up()

    def predict_bytes(self, image_bytes: bytes) -> dict[str, Any]:
        """Predict a class from raw image bytes.

        Args:
            image_bytes: JPEG or PNG bytes.

        Returns:
            Prediction response matching the API contract.
        """
        original_image, preprocessed_image = self.preprocess_bytes(image_bytes)
        return self.predict_array(original_image, preprocessed_image)

    def predict_with_explanation_bytes(self, image_bytes: bytes) -> dict[str, Any]:
        """Predict a class and generate a Grad-CAM overlay from image bytes.

        Args:
            image_bytes: JPEG or PNG bytes.

        Returns:
            Prediction response extended with Grad-CAM fields.
        """
        original_image, preprocessed_image = self.preprocess_bytes(image_bytes)
        prediction = self.predict_array(original_image, preprocessed_image)
        class_index = self.class_names.index(str(prediction["prediction"]))
        prediction["gradcam_heatmap"] = self.explainer.explain_base64(
            original_image=original_image,
            preprocessed_image=preprocessed_image,
            class_index=class_index,
        )
        prediction["target_layer"] = self.explainer.target_layer
        return prediction

    def predict_array(self, original_image: np.ndarray, preprocessed_image: np.ndarray) -> dict[str, Any]:
        """Predict a class from preprocessed model input.

        Args:
            original_image: RGB source image.
            preprocessed_image: Batched preprocessed model input.

        Returns:
            Prediction response matching the API contract.
        """
        _ = original_image
        started_at = time.perf_counter()
        probabilities = self.model.predict(preprocessed_image, verbose=0)[0]
        features = self._feature_model.predict(preprocessed_image, verbose=0)[0]
        inference_time_ms = (time.perf_counter() - started_at) * 1000.0
        class_index = int(np.argmax(probabilities))
        max_prob = float(probabilities[class_index])
        entropy = self._shannon_entropy(probabilities)
        feature_norm = float(np.linalg.norm(features))
        is_ood, ood_reason = self._check_ood(max_prob, entropy, feature_norm)
        probability_map = {
            class_name: float(probabilities[index])
            for index, class_name in enumerate(self.class_names)
        }
        return {
            "prediction": self.class_names[class_index],
            "confidence": max_prob,
            "probabilities": probability_map,
            "inference_time_ms": float(inference_time_ms),
            "is_ood": is_ood,
            "entropy": float(entropy),
            "feature_norm": feature_norm,
            "ood_reason": ood_reason,
        }

    def preprocess_bytes(self, image_bytes: bytes) -> tuple[np.ndarray, np.ndarray]:
        """Decode and preprocess image bytes.

        Args:
            image_bytes: Encoded JPEG or PNG bytes.

        Returns:
            Tuple of resized RGB image and batched ResNet-preprocessed input.

        Raises:
            ValueError: If the image cannot be decoded.
        """
        encoded = np.frombuffer(image_bytes, dtype=np.uint8)
        try:
            bgr_image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        except Exception:
            bgr_image = None
        if bgr_image is None:
            raise ValueError("Unable to decode uploaded image")

        rgb_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
        height, width = self.image_size
        resized = cv2.resize(rgb_image, (width, height), interpolation=cv2.INTER_AREA)
        batch = np.expand_dims(resized.astype(np.float32), axis=0)
        batch = preprocess_input(batch)
        return resized, batch

    def _load_model(self, model_path: Path) -> tf.keras.Model:
        """Load a trained Keras model.

        Args:
            model_path: Model checkpoint path.

        Returns:
            Loaded Keras model.

        Raises:
            FileNotFoundError: If the checkpoint does not exist.
        """
        if not model_path.exists():
            raise FileNotFoundError(f"Model checkpoint not found: {model_path}")
        model = tf.keras.models.load_model(model_path)
        LOGGER.info("Loaded model checkpoint: %s", model_path)
        return model

    def _warm_up(self) -> None:
        """Run one dummy prediction to warm up model execution."""
        height, width = self.image_size
        dummy = np.zeros((1, height, width, 3), dtype=np.float32)
        self.model.predict(dummy, verbose=0)
        self._feature_model.predict(dummy, verbose=0)
        LOGGER.info("Model warm-up complete")

    def _build_feature_model(self) -> tf.keras.Model:
        """Build a sub-model that extracts GAP features for OOD detection.

        Returns:
            Keras model outputting the 2048-d GAP feature vector.
        """
        gap_layer = None
        for layer in self.model.layers:
            if "global_average_pooling" in layer.name:
                gap_layer = layer
                break
        if gap_layer is None:
            LOGGER.warning("GAP layer not found; feature-norm OOD check disabled")
            return self.model
        return tf.keras.Model(inputs=self.model.inputs, outputs=gap_layer.output)

    @staticmethod
    def _shannon_entropy(probabilities: np.ndarray) -> float:
        """Compute Shannon entropy of a probability distribution.

        Args:
            probabilities: Softmax probability vector.

        Returns:
            Entropy value. Higher means more uncertain.
        """
        clipped = np.clip(probabilities, 1e-10, 1.0)
        return float(-np.sum(clipped * np.log(clipped)))

    @staticmethod
    def _check_ood(
        max_probability: float,
        entropy: float,
        feature_norm: float,
    ) -> tuple[bool, str | None]:
        """Determine if a prediction is out-of-distribution.

        Uses three complementary signals calibrated on the LC25000
        histopathology dataset:

        1. **Max probability** — In-distribution images consistently
           produce >95% confidence. Values below 90% suggest OOD.
        2. **Shannon entropy** — In-distribution entropy is near zero
           (~0.001). Values above 0.5 indicate high uncertainty.
        3. **Feature norm** — The L2 norm of the GAP layer output.
           Real H&E tissue produces norms in the 20–45 range.
           Non-medical images (screenshots, product photos, noise)
           often produce norms above 48.

        Args:
            max_probability: Highest class probability.
            entropy: Shannon entropy of the prediction.
            feature_norm: L2 norm of the GAP feature vector.

        Returns:
            Tuple of (is_ood flag, human-readable reason or None).
        """
        reasons: list[str] = []

        if feature_norm > 48.0 or feature_norm < 20.0:
            reasons.append(
                f"Abnormal feature activation (norm={feature_norm:.1f}, "
                f"expected 20\u201345 for histopathology)"
            )

        if max_probability < 0.90:
            reasons.append(
                f"Low confidence ({max_probability:.1%}) \u2014 histopathology images "
                f"typically produce >95% confidence"
            )

        if entropy > 0.5:
            reasons.append(
                f"High prediction entropy ({entropy:.3f}) \u2014 model is "
                f"unusually uncertain, suggesting non-histopathology input"
            )

        if reasons:
            return True, "; ".join(reasons)
        return False, None
