"""Tests for ResNet-50 model architecture and compilation."""

from __future__ import annotations

import numpy as np
import pytest
import tensorflow as tf

from src.models.resnet_classifier import (
    build_resnet50_classifier,
    compile_model,
    unfreeze_last_n_backbone_layers,
)


class TestModelArchitecture:
    """Verify model structure, shapes, and parameter counts."""

    def test_output_shape(self, config_path):
        model = build_resnet50_classifier(config_path, phase="phase1")
        dummy = np.zeros((2, 224, 224, 3), dtype=np.float32)
        out = model.predict(dummy, verbose=0)
        assert out.shape == (2, 3), f"Expected (2, 3), got {out.shape}"

    def test_output_sums_to_one(self, config_path):
        model = build_resnet50_classifier(config_path, phase="phase1")
        dummy = np.random.randn(1, 224, 224, 3).astype(np.float32)
        out = model.predict(dummy, verbose=0)[0]
        assert abs(out.sum() - 1.0) < 1e-5, f"Softmax should sum to 1.0, got {out.sum()}"

    def test_phase1_backbone_frozen(self, config_path):
        model = build_resnet50_classifier(config_path, phase="phase1")
        backbone_layers = [l for l in model.layers if l.name.startswith(("conv", "bn", "res", "pool"))]
        trainable = [l for l in backbone_layers if l.trainable]
        assert len(trainable) == 0, f"Phase1 should freeze all backbone layers, {len(trainable)} are trainable"

    def test_phase2_partial_unfreeze(self, config_path):
        model = build_resnet50_classifier(config_path, phase="phase2")
        backbone_layers = [l for l in model.layers if l.name.startswith(("conv", "bn", "res", "pool"))]
        trainable = [l for l in backbone_layers if l.trainable]
        assert len(trainable) > 0, "Phase2 should have some unfrozen backbone layers"

    def test_parameter_count_range(self, config_path):
        model = build_resnet50_classifier(config_path, phase="phase1")
        params = model.count_params()
        assert 24_000_000 < params < 26_000_000, f"Expected ~24.6M params, got {params:,}"

    def test_has_gap_layer(self, config_path):
        model = build_resnet50_classifier(config_path, phase="phase1")
        gap_layers = [l for l in model.layers if "global_average_pooling" in l.name]
        assert len(gap_layers) == 1, "Model must have exactly one GAP layer"

    def test_has_predictions_layer(self, config_path):
        model = build_resnet50_classifier(config_path, phase="phase1")
        pred = model.get_layer("predictions")
        assert pred.output_shape[-1] == 3, "Predictions layer must output 3 classes"


class TestModelCompilation:
    """Verify compilation with correct loss and metrics."""

    def test_compile_registers_metrics(self, config_path):
        model = build_resnet50_classifier(config_path, phase="phase1")
        compile_model(model, learning_rate=1e-3)
        # In TF2.10, model.metrics is populated after first call; check compiled_metrics
        compiled = model.compiled_metrics
        assert compiled is not None, "Model should have compiled metrics after compilation"

    def test_compile_uses_categorical_crossentropy(self, config_path):
        model = build_resnet50_classifier(config_path, phase="phase1")
        compile_model(model, learning_rate=1e-3)
        assert "categorical_crossentropy" in model.loss or "CategoricalCrossentropy" in str(type(model.loss))

    def test_unsupported_optimizer_raises(self, config_path):
        model = build_resnet50_classifier(config_path, phase="phase1")
        with pytest.raises(ValueError, match="Only the Adam optimizer"):
            compile_model(model, learning_rate=1e-3, optimizer_name="sgd")


class TestUnfreeze:
    """Verify layer unfreezing logic."""

    def test_unfreeze_preserves_bn_frozen(self, config_path):
        model = build_resnet50_classifier(config_path, phase="phase1")
        model = unfreeze_last_n_backbone_layers(model, 30)
        bn_layers = [l for l in model.layers if isinstance(l, tf.keras.layers.BatchNormalization)
                     and l.name.startswith(("bn", "conv", "res"))]
        trainable_bn = [l for l in bn_layers if l.trainable]
        assert len(trainable_bn) == 0, "BatchNorm layers should remain frozen during fine-tuning"
