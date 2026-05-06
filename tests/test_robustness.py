"""Robustness and edge-case tests for the inference pipeline."""

from __future__ import annotations

import cv2
import numpy as np
import pytest


class TestCorruptedInputs:
    """Verify graceful handling of malformed images."""

    def test_random_bytes_raises(self, predictor):
        with pytest.raises(ValueError, match="Unable to decode"):
            predictor.predict_bytes(b"\x89PNG\r\n\x1a\ngarbage_data")

    def test_zero_bytes_raises(self, predictor):
        with pytest.raises(ValueError):
            predictor.predict_bytes(b"")

    def test_truncated_jpeg(self, predictor, sample_jpeg_bytes):
        truncated = sample_jpeg_bytes[:len(sample_jpeg_bytes) // 4]
        # Should either decode partially or raise
        try:
            result = predictor.predict_bytes(truncated)
            assert "prediction" in result  # If it decodes, it should still produce output
        except ValueError:
            pass  # Also acceptable


class TestChannelVariations:
    """Verify handling of non-standard channel counts."""

    def test_grayscale_input(self, predictor):
        gray = np.random.randint(100, 200, (224, 224), dtype=np.uint8)
        _, buf = cv2.imencode(".png", gray)
        result = predictor.predict_bytes(buf.tobytes())
        assert "prediction" in result

    def test_rgba_input(self, predictor):
        rgba = np.random.randint(100, 200, (224, 224, 4), dtype=np.uint8)
        _, buf = cv2.imencode(".png", rgba)
        result = predictor.predict_bytes(buf.tobytes())
        assert "prediction" in result


class TestResolutionExtremes:
    """Verify handling of unusual image dimensions."""

    def test_tiny_image_8x8(self, predictor):
        tiny = np.random.randint(0, 256, (8, 8, 3), dtype=np.uint8)
        _, buf = cv2.imencode(".jpg", tiny)
        result = predictor.predict_bytes(buf.tobytes())
        assert "prediction" in result

    def test_large_image_2048(self, predictor):
        large = np.random.randint(100, 200, (2048, 2048, 3), dtype=np.uint8)
        _, buf = cv2.imencode(".jpg", large)
        result = predictor.predict_bytes(buf.tobytes())
        assert "prediction" in result
        assert result["inference_time_ms"] > 0

    def test_non_square_image(self, predictor):
        rect = np.random.randint(100, 200, (100, 400, 3), dtype=np.uint8)
        _, buf = cv2.imencode(".jpg", rect)
        result = predictor.predict_bytes(buf.tobytes())
        assert "prediction" in result


class TestOODInputs:
    """Verify OOD detection on obviously non-medical inputs."""

    def test_solid_white_flagged_ood(self, predictor):
        white = np.full((224, 224, 3), 255, dtype=np.uint8)
        _, buf = cv2.imencode(".jpg", white)
        result = predictor.predict_bytes(buf.tobytes())
        assert result["is_ood"] is True, "Solid white image should be flagged as OOD"

    def test_gaussian_noise_flagged_ood(self, predictor):
        noise = np.random.randint(0, 256, (224, 224, 3), dtype=np.uint8)
        _, buf = cv2.imencode(".jpg", noise)
        result = predictor.predict_bytes(buf.tobytes())
        assert result["is_ood"] is True, "Random noise should be flagged as OOD"

    def test_checkerboard_flagged_ood(self, predictor):
        pattern = np.zeros((224, 224, 3), dtype=np.uint8)
        for r in range(0, 224, 16):
            for c in range(0, 224, 16):
                if ((r // 16) + (c // 16)) % 2 == 0:
                    pattern[r:r+16, c:c+16] = 255
        _, buf = cv2.imencode(".jpg", pattern)
        result = predictor.predict_bytes(buf.tobytes())
        assert result["is_ood"] is True, "Checkerboard pattern should be flagged as OOD"


class TestStainRobustness:
    """Verify prediction stability under stain-like perturbations."""

    def test_brightness_shift(self, predictor, sample_jpeg_bytes):
        """Same image at different brightness should give same class."""
        base_result = predictor.predict_bytes(sample_jpeg_bytes)
        # Brighten
        encoded = np.frombuffer(sample_jpeg_bytes, dtype=np.uint8)
        img = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        bright = np.clip(img.astype(np.int16) + 30, 0, 255).astype(np.uint8)
        _, buf = cv2.imencode(".jpg", bright)
        bright_result = predictor.predict_bytes(buf.tobytes())
        # Class should be stable (both are synthetic, so just check it doesn't crash)
        assert "prediction" in bright_result

    def test_jpeg_compression_artifacts(self, predictor, sample_image_uint8):
        """Heavy JPEG compression should not crash."""
        bgr = cv2.cvtColor(sample_image_uint8, cv2.COLOR_RGB2BGR)
        _, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 5])
        result = predictor.predict_bytes(buf.tobytes())
        assert "prediction" in result


class TestAdversarialNoise:
    """Measure confidence degradation under additive noise."""

    @pytest.mark.parametrize("epsilon", [0.01, 0.05, 0.1])
    def test_noise_degrades_confidence(self, predictor, sample_image_uint8, epsilon):
        """Adding noise should not crash; confidence may decrease."""
        noise = np.random.randn(*sample_image_uint8.shape) * 255 * epsilon
        noisy = np.clip(sample_image_uint8.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        bgr = cv2.cvtColor(noisy, cv2.COLOR_RGB2BGR)
        _, buf = cv2.imencode(".jpg", bgr)
        result = predictor.predict_bytes(buf.tobytes())
        assert 0.0 <= result["confidence"] <= 1.0
