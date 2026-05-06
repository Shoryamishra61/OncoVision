"""Tests for the image preprocessing pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest


class TestPreprocessBytes:
    """Verify the predictor's preprocessing pipeline."""

    def test_output_shape(self, predictor, sample_jpeg_bytes):
        original, preprocessed = predictor.preprocess_bytes(sample_jpeg_bytes)
        assert original.shape == (224, 224, 3)
        assert preprocessed.shape == (1, 224, 224, 3)

    def test_preprocessed_dtype(self, predictor, sample_jpeg_bytes):
        _, preprocessed = predictor.preprocess_bytes(sample_jpeg_bytes)
        assert preprocessed.dtype == np.float32

    def test_original_is_uint8_range(self, predictor, sample_jpeg_bytes):
        original, _ = predictor.preprocess_bytes(sample_jpeg_bytes)
        assert original.dtype == np.uint8 or (original.min() >= 0 and original.max() <= 255)


class TestDataSplitIntegrity:
    """Verify no data leakage between train/val/test splits."""

    def test_no_file_overlap(self, config):
        from src.training.trainer import OncoVisionTrainer
        trainer = OncoVisionTrainer()
        processed_dir = Path(config["data"]["processed_dir"])
        try:
            train_paths, _ = trainer._collect_split("train", processed_dir)
            val_paths, _ = trainer._collect_split("val", processed_dir)
            test_paths, _ = trainer._collect_split("test", processed_dir)
        except FileNotFoundError:
            pytest.skip("Processed data not available")

        train_set = {str(p) for p in train_paths}
        val_set = {str(p) for p in val_paths}
        test_set = {str(p) for p in test_paths}

        assert len(train_set & val_set) == 0, "Train/val overlap detected!"
        assert len(train_set & test_set) == 0, "Train/test overlap detected!"
        assert len(val_set & test_set) == 0, "Val/test overlap detected!"

    def test_all_classes_represented(self, config, class_names):
        from src.training.trainer import OncoVisionTrainer
        trainer = OncoVisionTrainer()
        processed_dir = Path(config["data"]["processed_dir"])
        try:
            _, labels = trainer._collect_split("test", processed_dir)
        except FileNotFoundError:
            pytest.skip("Processed data not available")

        unique = set(labels)
        assert len(unique) == len(class_names), f"Expected {len(class_names)} classes, found {len(unique)}"
