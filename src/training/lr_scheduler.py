"""Learning-rate schedules for OncoVision training."""

from __future__ import annotations

import math

import tensorflow as tf


class WarmUpCosineDecay(tf.keras.optimizers.schedules.LearningRateSchedule):
    """Warmup followed by cosine decay."""

    def __init__(
        self,
        base_learning_rate: float,
        total_steps: int,
        warmup_steps: int,
        min_learning_rate: float,
    ) -> None:
        """Initialize the schedule.

        Args:
            base_learning_rate: Peak learning rate after warmup.
            total_steps: Total optimizer steps for the phase.
            warmup_steps: Number of linear warmup steps.
            min_learning_rate: Final minimum learning rate.
        """
        super().__init__()
        self.base_learning_rate = float(base_learning_rate)
        self.total_steps = int(total_steps)
        self.warmup_steps = int(warmup_steps)
        self.min_learning_rate = float(min_learning_rate)

    def __call__(self, step: tf.Tensor) -> tf.Tensor:
        """Return the learning rate for a given optimizer step.

        Args:
            step: Current optimizer step.

        Returns:
            Learning-rate tensor.
        """
        step_float = tf.cast(step, tf.float32)
        warmup_steps = tf.cast(max(self.warmup_steps, 1), tf.float32)
        total_steps = tf.cast(max(self.total_steps, self.warmup_steps + 1), tf.float32)

        warmup_lr = self.base_learning_rate * (step_float / warmup_steps)
        decay_progress = (step_float - warmup_steps) / tf.maximum(total_steps - warmup_steps, 1.0)
        cosine_decay = 0.5 * (1.0 + tf.cos(math.pi * tf.clip_by_value(decay_progress, 0.0, 1.0)))
        decayed_lr = self.min_learning_rate + (self.base_learning_rate - self.min_learning_rate) * cosine_decay
        return tf.where(step_float < warmup_steps, warmup_lr, decayed_lr)

    def get_config(self) -> dict[str, float | int]:
        """Return a serializable schedule configuration.

        Returns:
            Schedule configuration dictionary.
        """
        return {
            "base_learning_rate": self.base_learning_rate,
            "total_steps": self.total_steps,
            "warmup_steps": self.warmup_steps,
            "min_learning_rate": self.min_learning_rate,
        }


def build_warmup_cosine_decay(
    base_learning_rate: float,
    epochs: int,
    steps_per_epoch: int,
    warmup_epochs: int,
    min_learning_rate: float,
) -> WarmUpCosineDecay:
    """Build a warmup-plus-cosine learning-rate schedule.

    Args:
        base_learning_rate: Peak phase learning rate.
        epochs: Number of phase epochs.
        steps_per_epoch: Training steps per epoch.
        warmup_epochs: Number of warmup epochs.
        min_learning_rate: Final minimum learning rate.

    Returns:
        Configured learning-rate schedule.
    """
    return WarmUpCosineDecay(
        base_learning_rate=base_learning_rate,
        total_steps=epochs * steps_per_epoch,
        warmup_steps=warmup_epochs * steps_per_epoch,
        min_learning_rate=min_learning_rate,
    )
