"""Training callback utilities for OncoVision."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import tensorflow as tf

from src.utils.config import DEFAULT_CONFIG_PATH, load_config
from src.utils.logger import get_logger


LOGGER = get_logger(__name__)


class MetricsLogger(tf.keras.callbacks.Callback):
    """Persist detailed epoch metrics as newline-delimited JSON."""

    def __init__(self, log_path: str | Path, phase_name: str) -> None:
        """Initialize the metrics logger.

        Args:
            log_path: Destination JSONL path.
            phase_name: Training phase label.
        """
        super().__init__()
        self.log_path = Path(log_path)
        self.phase_name = phase_name
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def on_epoch_end(self, epoch: int, logs: dict[str, Any] | None = None) -> None:
        """Write epoch metrics when an epoch completes.

        Args:
            epoch: Zero-based epoch index.
            logs: Metrics emitted by Keras.
        """
        metrics = logs or {}
        record = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "phase": self.phase_name,
            "epoch": epoch + 1,
            "metrics": {key: _json_safe(value) for key, value in metrics.items()},
        }

        try:
            with self.log_path.open("a", encoding="utf-8") as file:
                file.write(json.dumps(record, sort_keys=True) + "\n")
        except OSError:
            LOGGER.exception("Failed to write epoch metrics to %s", self.log_path)
            raise


class OverfittingGuard(tf.keras.callbacks.Callback):
    """Stop training when validation loss diverges from training loss."""

    def __init__(self, margin: float = 0.1, patience: int = 3) -> None:
        """Initialize the guard.

        Args:
            margin: Required ``val_loss - loss`` margin before counting an epoch.
            patience: Consecutive violating epochs before stopping.
        """
        super().__init__()
        self.margin = margin
        self.patience = patience
        self.violation_count = 0

    def on_epoch_end(self, epoch: int, logs: dict[str, Any] | None = None) -> None:
        """Check loss divergence at epoch end.

        Args:
            epoch: Zero-based epoch index.
            logs: Metrics emitted by Keras.
        """
        metrics = logs or {}
        train_loss = metrics.get("loss")
        val_loss = metrics.get("val_loss")
        if train_loss is None or val_loss is None:
            return

        if float(val_loss) - float(train_loss) > self.margin:
            self.violation_count += 1
        else:
            self.violation_count = 0

        if self.violation_count >= self.patience:
            LOGGER.warning(
                "Stopping early: val_loss exceeded loss by %.3f for %d consecutive epochs. "
                "Consider increased dropout or L2 regularization.",
                self.margin,
                self.patience,
            )
            self.model.stop_training = True


def create_training_callbacks(
    phase_name: str,
    config_path: str | Path = DEFAULT_CONFIG_PATH,
) -> list[tf.keras.callbacks.Callback]:
    """Create the configured callback suite for a training phase.

    Args:
        phase_name: Training phase label, for example ``"phase1"``.
        config_path: Path to the YAML training configuration.

    Returns:
        List of Keras callbacks.
    """
    config = load_config(config_path)
    training_config = _get_section(config, "training")
    early_config = _get_section(training_config, "early_stopping")
    reduce_lr_config = _get_section(training_config, "reduce_lr")
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")

    checkpoint_dir = Path(training_config["checkpoint_dir"]) / phase_name
    tensorboard_dir = Path(training_config["tensorboard_dir"]) / phase_name / run_id
    history_dir = Path(training_config["history_dir"])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    tensorboard_dir.mkdir(parents=True, exist_ok=True)
    history_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = checkpoint_dir / f"oncovision_{phase_name}_{run_id}_epoch_{{epoch:02d}}.keras"
    metrics_path = history_dir / f"metrics_{phase_name}_{run_id}.jsonl"

    callbacks: list[tf.keras.callbacks.Callback] = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(checkpoint_path),
            monitor=str(early_config["monitor"]),
            save_best_only=True,
            save_weights_only=False,
            mode="min",
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor=str(early_config["monitor"]),
            patience=int(early_config["patience"]),
            restore_best_weights=bool(early_config["restore_best_weights"]),
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor=str(reduce_lr_config["monitor"]),
            factor=float(reduce_lr_config["factor"]),
            patience=int(reduce_lr_config["patience"]),
            min_lr=float(reduce_lr_config["min_lr"]),
            verbose=1,
        ),
        tf.keras.callbacks.TensorBoard(
            log_dir=str(tensorboard_dir),
            histogram_freq=1,
            write_graph=True,
        ),
        MetricsLogger(log_path=metrics_path, phase_name=phase_name),
        OverfittingGuard(),
    ]

    LOGGER.info("Created callback suite for %s", phase_name)
    return callbacks


def _get_section(config: dict[str, Any], section_name: str) -> dict[str, Any]:
    """Return a required configuration section.

    Args:
        config: Parsed configuration dictionary.
        section_name: Section to retrieve.

    Returns:
        Configuration section dictionary.

    Raises:
        KeyError: If the section is missing.
    """
    section = config.get(section_name)
    if not isinstance(section, dict):
        raise KeyError(f"Missing required config section: {section_name}")
    return section


def _json_safe(value: Any) -> int | float | str | None:
    """Convert Keras metric values into JSON-safe scalars.

    Args:
        value: Metric value to convert.

    Returns:
        JSON-safe value.
    """
    if value is None:
        return None
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, (int, float, str)):
        return value
    return str(value)
