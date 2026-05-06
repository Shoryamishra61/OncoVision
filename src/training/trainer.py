"""Two-phase training orchestration for OncoVision."""

from __future__ import annotations

import json
import platform
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras import Model
from tensorflow.keras.applications.resnet50 import preprocess_input

from src.models.callbacks import create_training_callbacks
from src.models.resnet_classifier import build_resnet50_classifier, compile_model, unfreeze_last_n_backbone_layers
from src.training.lr_scheduler import build_warmup_cosine_decay
from src.utils.config import DEFAULT_CONFIG_PATH, load_config
from src.utils.logger import get_logger


LOGGER = get_logger(__name__)


@dataclass(frozen=True)
class DatasetBundle:
    """Container for TensorFlow datasets and class-weight metadata.

    Attributes:
        train: Training dataset.
        validation: Validation dataset.
        test: Test dataset.
        class_weights: Class weights keyed by integer class index.
        steps_per_epoch: Number of training batches.
        validation_steps: Number of validation batches.
    """

    train: tf.data.Dataset
    validation: tf.data.Dataset
    test: tf.data.Dataset
    class_weights: dict[int, float]
    steps_per_epoch: int
    validation_steps: int


class OncoVisionTrainer:
    """Orchestrate OncoVision two-phase transfer learning."""

    def __init__(self, config_path: str | Path = DEFAULT_CONFIG_PATH, seed: int | None = None) -> None:
        """Initialize the trainer.

        Args:
            config_path: Path to the YAML training configuration.
            seed: Optional seed override. Defaults to ``data.random_seed``.
        """
        self.config_path = Path(config_path)
        self.config = load_config(self.config_path)
        self.data_config = _get_section(self.config, "data")
        self.model_config = _get_section(self.config, "model")
        self.training_config = _get_section(self.config, "training")
        self.seed = int(seed if seed is not None else self.data_config["random_seed"])
        self.class_names = [str(class_name) for class_name in self.model_config["class_names"]]
        self.image_size = tuple(int(value) for value in self.data_config["image_size"])
        self._set_reproducibility()
        self._log_environment()

    def train(self) -> Model:
        """Run Phase 1 feature extraction followed by Phase 2 fine-tuning.

        Returns:
            Trained Keras model.
        """
        model = build_resnet50_classifier(self.config_path, phase="phase1")
        phase1_history = self._train_phase(model=model, phase_name="phase1")

        phase2_config = _get_section(self.config, "phase2")
        layer_count = int(str(phase2_config["unfrozen_layers"]).replace("last_", ""))
        model = unfreeze_last_n_backbone_layers(model, layer_count)
        phase2_history = self._train_phase(model=model, phase_name="phase2")

        best_model_path = Path(self.training_config["checkpoint_dir"]) / "best_model.keras"
        model.save(str(best_model_path))
        LOGGER.info("Saved final combined best model to %s", best_model_path)

        self._save_combined_history(
            {
                "phase1": phase1_history.history,
                "phase2": phase2_history.history,
            }
        )
        LOGGER.info("Completed two-phase OncoVision training")
        return model

    def resume_from_checkpoint(
        self,
        checkpoint_path: str | Path,
        phase_name: str = "phase2",
        initial_epoch: int = 0,
    ) -> Model:
        """Resume one training phase from a saved Keras checkpoint.

        Args:
            checkpoint_path: Saved full-model Keras checkpoint.
            phase_name: Phase key from config to continue.
            initial_epoch: Zero-based epoch index already completed.

        Returns:
            Resumed Keras model.
        """
        checkpoint = Path(checkpoint_path)
        if not checkpoint.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

        model = tf.keras.models.load_model(checkpoint)
        LOGGER.info(
            "Resuming %s from checkpoint %s at initial_epoch=%d",
            phase_name,
            checkpoint,
            initial_epoch,
        )
        self._train_phase(model=model, phase_name=phase_name, initial_epoch=initial_epoch)
        LOGGER.info("Completed resumed %s training", phase_name)
        return model

    def load_datasets(self, batch_size: int) -> DatasetBundle:
        """Load processed train/val/test splits as ``tf.data`` datasets.

        Args:
            batch_size: Batch size for all splits in the current training phase.

        Returns:
            Dataset bundle with class weights and step counts.
        """
        processed_dir = Path(self.data_config["processed_dir"])
        augmented_train_dir = Path(self.data_config["augmented_dir"]) / "train"

        train_paths, train_labels = self._collect_split("train", processed_dir)
        if augmented_train_dir.exists():
            augmented_paths, augmented_labels = self._collect_class_files(augmented_train_dir, allow_empty=True)
            if augmented_paths:
                train_paths.extend(augmented_paths)
                train_labels.extend(augmented_labels)
                LOGGER.info("Included %d augmented training images", len(augmented_paths))

        val_paths, val_labels = self._collect_split("val", processed_dir)
        test_paths, test_labels = self._collect_split("test", processed_dir)

        class_weights = self._compute_class_weights(train_labels)
        train_dataset = self._build_dataset(train_paths, train_labels, batch_size, shuffle=True)
        val_dataset = self._build_dataset(val_paths, val_labels, batch_size, shuffle=False)
        test_dataset = self._build_dataset(test_paths, test_labels, batch_size, shuffle=False)

        return DatasetBundle(
            train=train_dataset,
            validation=val_dataset,
            test=test_dataset,
            class_weights=class_weights,
            steps_per_epoch=int(np.ceil(len(train_paths) / batch_size)),
            validation_steps=int(np.ceil(len(val_paths) / batch_size)),
        )

    def _train_phase(
        self,
        model: Model,
        phase_name: str,
        initial_epoch: int = 0,
    ) -> tf.keras.callbacks.History:
        """Compile and train a single phase.

        Args:
            model: Keras model to train.
            phase_name: Phase key from config.
            initial_epoch: Zero-based epoch index already completed.

        Returns:
            Keras history object for the phase.
        """
        phase_config = _get_section(self.config, phase_name)
        batch_size = int(phase_config["batch_size"])
        datasets = self.load_datasets(batch_size=batch_size)
        learning_rate = self._build_learning_rate(phase_config, datasets.steps_per_epoch)
        compile_model(
            model,
            learning_rate=learning_rate,
            optimizer_name=str(phase_config["optimizer"]),
        )

        LOGGER.info("Starting %s for %d epochs", phase_name, int(phase_config["epochs"]))
        return model.fit(
            datasets.train,
            validation_data=datasets.validation,
            epochs=int(phase_config["epochs"]),
            initial_epoch=initial_epoch,
            class_weight=datasets.class_weights,
            callbacks=create_training_callbacks(phase_name=phase_name, config_path=self.config_path),
            steps_per_epoch=datasets.steps_per_epoch,
            validation_steps=datasets.validation_steps,
            verbose=int(self.training_config["verbose"]),
        )

    def _build_learning_rate(
        self,
        phase_config: dict[str, Any],
        steps_per_epoch: int,
    ) -> float | tf.keras.optimizers.schedules.LearningRateSchedule:
        """Build a static or scheduled learning rate for a phase.

        Args:
            phase_config: Parsed phase configuration.
            steps_per_epoch: Number of batches per epoch.

        Returns:
            Static learning rate or Keras learning-rate schedule.
        """
        schedule_config = _get_section(self.training_config, "learning_schedule")
        base_learning_rate = float(phase_config["learning_rate"])
        if not bool(schedule_config["enabled"]):
            return base_learning_rate

        return build_warmup_cosine_decay(
            base_learning_rate=base_learning_rate,
            epochs=int(phase_config["epochs"]),
            steps_per_epoch=steps_per_epoch,
            warmup_epochs=int(schedule_config["warmup_epochs"]),
            min_learning_rate=float(schedule_config["min_learning_rate"]),
        )

    def _build_dataset(
        self,
        image_paths: list[Path],
        labels: list[int],
        batch_size: int,
        shuffle: bool,
    ) -> tf.data.Dataset:
        """Build a deterministic TensorFlow dataset from image paths.

        Args:
            image_paths: Image file paths.
            labels: Integer class labels.
            batch_size: Batch size.
            shuffle: Whether to shuffle the dataset.

        Returns:
            Batched and prefetched dataset.
        """
        path_tensor = tf.constant([str(path) for path in image_paths])
        label_tensor = tf.constant(labels, dtype=tf.int32)
        dataset = tf.data.Dataset.from_tensor_slices((path_tensor, label_tensor))

        if shuffle:
            dataset = dataset.shuffle(
                buffer_size=len(image_paths),
                seed=self.seed,
                reshuffle_each_iteration=True,
            )

        dataset = dataset.map(self._load_and_preprocess_image, num_parallel_calls=tf.data.AUTOTUNE)
        if bool(self.training_config["cache_datasets"]):
            dataset = dataset.cache()
        dataset = dataset.batch(batch_size)
        dataset = dataset.prefetch(tf.data.AUTOTUNE)
        return dataset

    def _load_and_preprocess_image(self, image_path: tf.Tensor, label: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        """Read, resize, ResNet-preprocess, and one-hot encode a sample.

        Args:
            image_path: Image path tensor.
            label: Integer label tensor.

        Returns:
            Tuple of image tensor and one-hot label tensor.
        """
        image_bytes = tf.io.read_file(image_path)
        image = tf.io.decode_image(image_bytes, channels=3, expand_animations=False)
        image.set_shape([None, None, 3])
        image = tf.image.resize(image, self.image_size, method="area")
        image = preprocess_input(image)
        one_hot_label = tf.one_hot(label, depth=len(self.class_names))
        return image, one_hot_label

    def _collect_split(self, split_name: str, processed_dir: Path) -> tuple[list[Path], list[int]]:
        """Collect image paths for a processed split.

        Args:
            split_name: Split name, such as ``train``.
            processed_dir: Root processed-data directory.

        Returns:
            Tuple of image paths and integer labels.
        """
        split_dir = processed_dir / split_name
        if not split_dir.exists():
            raise FileNotFoundError(f"Processed split directory not found: {split_dir}")
        return self._collect_class_files(split_dir)

    def _collect_class_files(self, root_dir: Path, allow_empty: bool = False) -> tuple[list[Path], list[int]]:
        """Collect class-indexed image paths from a directory.

        Args:
            root_dir: Directory containing class subdirectories.
            allow_empty: Whether to return empty lists when no images are found.

        Returns:
            Tuple of image paths and integer labels.

        Raises:
            ValueError: If no images are found.
        """
        extensions = {str(extension).lower() for extension in self.data_config["image_extensions"]}
        paths: list[Path] = []
        labels: list[int] = []

        for class_index, class_name in enumerate(self.class_names):
            class_dir = root_dir / class_name
            if not class_dir.exists():
                continue
            for image_path in sorted(class_dir.rglob("*")):
                if image_path.is_file() and image_path.suffix.lower() in extensions:
                    paths.append(image_path)
                    labels.append(class_index)

        if not paths and not allow_empty:
            raise ValueError(f"No images found under {root_dir}")

        return paths, labels

    def _compute_class_weights(self, labels: list[int]) -> dict[int, float]:
        """Compute balanced class weights from observed training labels.

        Args:
            labels: Integer class labels from the training split.

        Returns:
            Class-weight mapping suitable for ``model.fit``.
        """
        classes = np.arange(len(self.class_names))
        class_weights = compute_class_weight(
            class_weight="balanced",
            classes=classes,
            y=np.asarray(labels, dtype=np.int32),
        )
        weights = {int(class_index): float(weight) for class_index, weight in zip(classes, class_weights, strict=True)}
        LOGGER.info("Computed class weights: %s", weights)
        return weights

    def _save_combined_history(self, history: dict[str, dict[str, list[float]]]) -> Path:
        """Save combined phase histories as JSON.

        Args:
            history: Mapping of phase to Keras history dictionary.

        Returns:
            Path to the written history file.
        """
        history_dir = Path(self.training_config["history_dir"])
        history_dir.mkdir(parents=True, exist_ok=True)
        history_path = history_dir / f"training_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        payload = {
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "seed": self.seed,
            "class_names": self.class_names,
            "history": _history_to_json_safe(history),
        }

        try:
            with history_path.open("w", encoding="utf-8") as file:
                json.dump(payload, file, indent=2, sort_keys=True)
        except OSError:
            LOGGER.exception("Failed to write training history: %s", history_path)
            raise

        LOGGER.info("Saved combined training history: %s", history_path)
        return history_path

    def _set_reproducibility(self) -> None:
        """Set framework-level random seeds for reproducibility."""
        np.random.seed(self.seed)
        tf.random.set_seed(self.seed)

    def _log_environment(self) -> None:
        """Log TensorFlow and accelerator environment details."""
        gpu_devices = tf.config.list_physical_devices("GPU")
        cuda_version = getattr(tf.sysconfig, "get_build_info", lambda: {})().get("cuda_version", "unknown")
        LOGGER.info("Python version: %s", platform.python_version())
        LOGGER.info("TensorFlow version: %s", tf.__version__)
        LOGGER.info("CUDA version: %s", cuda_version)
        LOGGER.info("GPU devices: %s", [device.name for device in gpu_devices] or "none")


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


def _history_to_json_safe(history: dict[str, dict[str, list[float]]]) -> dict[str, dict[str, list[float]]]:
    """Convert Keras history values to JSON-safe floats.

    Args:
        history: Raw Keras history dictionary.

    Returns:
        JSON-safe history dictionary.
    """
    converted: dict[str, dict[str, list[float]]] = {}
    for phase_name, metrics in history.items():
        converted[phase_name] = {}
        for metric_name, values in metrics.items():
            converted[phase_name][metric_name] = [float(value) for value in values]
    return converted
