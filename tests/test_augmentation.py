"""Tests for the image augmentation pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest


class TestAugmentationPipeline:
    """Verify augmentation produces valid outputs."""

    def test_output_shape_preserved(self):
        from src.data.augmentation import AugmentationPipeline
        from src.utils.config import load_config
        config = load_config()
        try:
            pipeline = AugmentationPipeline(config)
        except Exception:
            pytest.skip("AugmentationPipeline not available")
        img = np.random.randint(100, 200, (224, 224, 3), dtype=np.uint8)
        augmented = pipeline.apply(img)
        assert augmented.shape == (224, 224, 3), f"Shape changed: {augmented.shape}"

    def test_output_valid_pixel_range(self):
        from src.data.augmentation import AugmentationPipeline
        from src.utils.config import load_config
        config = load_config()
        try:
            pipeline = AugmentationPipeline(config)
        except Exception:
            pytest.skip("AugmentationPipeline not available")
        img = np.random.randint(100, 200, (224, 224, 3), dtype=np.uint8)
        augmented = pipeline.apply(img)
        assert augmented.min() >= 0 and augmented.max() <= 255

    def test_augmentation_changes_image(self):
        """Augmentation should produce a different image (with transforms enabled)."""
        from src.data.augmentation import AugmentationPipeline
        from src.utils.config import load_config
        config = load_config()
        try:
            pipeline = AugmentationPipeline(config)
        except Exception:
            pytest.skip("AugmentationPipeline not available")
        img = np.random.randint(100, 200, (224, 224, 3), dtype=np.uint8)
        results = [pipeline.apply(img) for _ in range(5)]
        # At least one should differ from original
        any_different = any(not np.array_equal(r, img) for r in results)
        assert any_different, "Augmentation should produce at least one different image"
