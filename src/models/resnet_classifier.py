"""ResNet-50 classifier architecture for OncoVision."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import tensorflow as tf
from tensorflow.keras import Model, layers
from tensorflow.keras.applications import ResNet50

from src.utils.config import DEFAULT_CONFIG_PATH, load_config
from src.utils.logger import get_logger


LOGGER = get_logger(__name__)
MIXED_PRECISION_GPUS = ("T4", "V100", "A100")


def configure_mixed_precision() -> bool:
    """Enable mixed precision when supported accelerator hardware is detected.

    Returns:
        ``True`` when mixed precision was enabled, otherwise ``False``.
    """
    physical_gpus = tf.config.list_physical_devices("GPU")
    gpu_descriptions = [gpu.name.upper() for gpu in physical_gpus]

    try:
        logical_details = [
            str(tf.config.experimental.get_device_details(gpu)).upper()
            for gpu in physical_gpus
        ]
    except RuntimeError:
        logical_details = []

    detected_text = " ".join(gpu_descriptions + logical_details)
    if any(gpu_name in detected_text for gpu_name in MIXED_PRECISION_GPUS):
        tf.keras.mixed_precision.set_global_policy("mixed_float16")
        LOGGER.info("Enabled mixed precision for detected GPU: %s", detected_text)
        return True

    LOGGER.info("Mixed precision not enabled. Detected GPUs: %s", detected_text or "none")
    return False


def build_resnet50_classifier(
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    phase: str = "phase1",
) -> Model:
    """Build the configured ResNet-50 classifier.

    Args:
        config_path: Path to the YAML training configuration.
        phase: Training phase controlling backbone trainability. Supported values
            are ``"phase1"`` and ``"phase2"``.

    Returns:
        Uncompiled Keras model.

    Raises:
        ValueError: If the configured backbone or phase is unsupported.
    """
    config = load_config(config_path)
    model_config = _get_section(config, "model")
    phase_config = _get_section(config, phase)

    if str(model_config["backbone"]).lower() != "resnet50":
        raise ValueError("Only the resnet50 backbone is supported in v1")

    configure_mixed_precision()

    input_shape = tuple(int(value) for value in model_config["input_shape"])
    if len(input_shape) != 3:
        raise ValueError("model.input_shape must contain [height, width, channels]")

    inputs = layers.Input(shape=input_shape, name="image")
    backbone = ResNet50(
        include_top=False,
        weights=model_config["weights"],
        input_tensor=inputs,
    )
    _apply_phase_trainability(backbone, phase, phase_config)

    x = layers.GlobalAveragePooling2D(name="global_average_pooling")(backbone.output)
    dense_units = [int(value) for value in model_config["dense_units"]]
    dropout_rates = [float(value) for value in model_config["dropout_rates"]]

    if len(dense_units) != len(dropout_rates):
        raise ValueError("model.dense_units and model.dropout_rates must have the same length")

    for index, (units, dropout_rate) in enumerate(zip(dense_units, dropout_rates, strict=True), start=1):
        x = layers.Dense(units, activation="relu", name=f"classifier_dense_{index}")(x)
        x = layers.BatchNormalization(name=f"classifier_batch_norm_{index}")(x)
        x = layers.Dropout(dropout_rate, name=f"classifier_dropout_{index}")(x)

    output_dtype = "float32" if tf.keras.mixed_precision.global_policy().name == "mixed_float16" else None
    outputs = layers.Dense(
        int(model_config["num_classes"]),
        activation="softmax",
        dtype=output_dtype,
        name="predictions",
    )(x)

    model = Model(inputs=inputs, outputs=outputs, name="oncovision_resnet50")
    LOGGER.info("Built ResNet-50 classifier for %s with %d parameters", phase, model.count_params())
    return model


def compile_model(
    model: Model,
    learning_rate: float | tf.keras.optimizers.schedules.LearningRateSchedule,
    optimizer_name: str = "adam",
) -> Model:
    """Compile a model for multiclass classification.

    Args:
        model: Keras model to compile.
        learning_rate: Optimizer learning rate or schedule.
        optimizer_name: Optimizer name from configuration.

    Returns:
        Compiled Keras model.

    Raises:
        ValueError: If the optimizer is unsupported.
    """
    if optimizer_name.lower() != "adam":
        raise ValueError("Only the Adam optimizer is currently supported")

    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(
        optimizer=optimizer,
        loss="categorical_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
            tf.keras.metrics.AUC(name="auc", multi_label=True),
        ],
    )
    return model


def unfreeze_last_n_backbone_layers(model: Model, layer_count: int) -> Model:
    """Unfreeze the last ``layer_count`` layers of the ResNet backbone.

    Args:
        model: Keras model containing the ResNet backbone.
        layer_count: Number of tail backbone layers to unfreeze.

    Returns:
        Model with updated trainability settings.

    Raises:
        ValueError: If the ResNet backbone cannot be found.
    """
    backbone_layers = [layer for layer in model.layers if layer.name.startswith(("conv", "bn", "res", "pool"))]
    if not backbone_layers:
        raise ValueError("Could not identify ResNet backbone layers")

    for layer in backbone_layers:
        layer.trainable = False
    for layer in backbone_layers[-layer_count:]:
        if not isinstance(layer, layers.BatchNormalization):
            layer.trainable = True

    LOGGER.info("Unfroze last %d non-BatchNorm backbone layers", layer_count)
    return model


def _apply_phase_trainability(backbone: Model, phase: str, phase_config: dict[str, Any]) -> None:
    """Apply phase-specific trainability to the ResNet backbone.

    Args:
        backbone: ResNet-50 backbone model.
        phase: Current training phase.
        phase_config: Parsed phase configuration.

    Raises:
        ValueError: If the phase is unsupported.
    """
    if phase == "phase1":
        for layer in backbone.layers:
            layer.trainable = False
        LOGGER.info("Frozen all ResNet backbone layers for phase1")
        return

    if phase == "phase2":
        for layer in backbone.layers:
            layer.trainable = False
        unfrozen_layers = str(phase_config["unfrozen_layers"])
        layer_count = int(unfrozen_layers.replace("last_", ""))
        for layer in backbone.layers[-layer_count:]:
            if not isinstance(layer, layers.BatchNormalization):
                layer.trainable = True
        LOGGER.info("Unfroze last %d non-BatchNorm ResNet layers for phase2", layer_count)
        return

    raise ValueError(f"Unsupported training phase: {phase}")


def _get_section(config: dict[str, Any], section_name: str) -> dict[str, Any]:
    """Return a required configuration section.

    Args:
        config: Parsed YAML configuration.
        section_name: Section name to retrieve.

    Returns:
        Configuration section dictionary.

    Raises:
        KeyError: If the section is missing.
    """
    section = config.get(section_name)
    if not isinstance(section, dict):
        raise KeyError(f"Missing required config section: {section_name}")
    return section
