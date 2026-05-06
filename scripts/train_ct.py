"""Command-line entrypoint for OncoVision CT ResNet-50 training."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ["KERAS_HOME"] = str(PROJECT_ROOT / ".keras")
os.environ["HOME"] = str(PROJECT_ROOT)
os.environ["USERPROFILE"] = str(PROJECT_ROOT)

CUDA_BIN_DIRS = (
    Path(r"C:\Python310\Lib\site-packages\nvidia\cublas\bin"),
    Path(r"C:\Python310\Lib\site-packages\nvidia\cuda_nvrtc\bin"),
    Path(r"C:\Python310\Lib\site-packages\nvidia\cuda_runtime\bin"),
    Path(r"C:\Python310\Lib\site-packages\nvidia\cudnn\bin"),
    Path(r"C:\Python310\Lib\site-packages\nvidia\cufft\bin"),
    Path(r"C:\Python310\Lib\site-packages\nvidia\curand\bin"),
    Path(r"C:\Python310\Lib\site-packages\nvidia\cusolver\bin"),
    Path(r"C:\Python310\Lib\site-packages\nvidia\cusparse\bin"),
)

for cuda_bin_dir in CUDA_BIN_DIRS:
    if cuda_bin_dir.exists():
        os.environ["PATH"] = f"{cuda_bin_dir};{os.environ['PATH']}"
        if hasattr(os, "add_dll_directory"):
            os.add_dll_directory(str(cuda_bin_dir))

from src.data.download_ct import CT_CONFIG_PATH
from src.utils.logger import get_logger


LOGGER = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse CT training CLI arguments."""
    parser = argparse.ArgumentParser(description="Train the OncoVision CT ResNet-50 classifier.")
    parser.add_argument(
        "--config",
        type=Path,
        default=CT_CONFIG_PATH,
        help="Path to the CT training YAML configuration.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible CT training.",
    )
    parser.add_argument(
        "--resume-from",
        type=Path,
        default=None,
        help="Path to a saved CT Keras checkpoint to resume from.",
    )
    parser.add_argument(
        "--resume-phase",
        choices=("phase1", "phase2"),
        default="phase2",
        help="Training phase to resume when --resume-from is provided.",
    )
    parser.add_argument(
        "--initial-epoch",
        type=int,
        default=0,
        help="Zero-based epoch index already completed when resuming.",
    )
    return parser.parse_args()


def log_gpu_status() -> None:
    """Log nvidia-smi and TensorFlow GPU visibility before training."""
    try:
        result = subprocess.run(
            [
                r"C:\Windows\System32\nvidia-smi.exe",
                "--query-gpu=name,driver_version,memory.total",
                "--format=csv,noheader",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        LOGGER.info("nvidia-smi GPU: %s", result.stdout.strip())
    except (FileNotFoundError, subprocess.CalledProcessError) as error:
        LOGGER.warning("nvidia-smi GPU check failed: %s", error)

    import tensorflow as tf

    gpu_devices = tf.config.list_physical_devices("GPU")
    LOGGER.info("TensorFlow GPU devices before training: %s", [device.name for device in gpu_devices] or "none")


def main() -> None:
    """Run the OncoVision CT training pipeline."""
    args = parse_args()
    log_gpu_status()

    from src.training.trainer import OncoVisionTrainer

    trainer = OncoVisionTrainer(config_path=args.config, seed=args.seed)
    if args.resume_from is not None:
        trainer.resume_from_checkpoint(
            checkpoint_path=args.resume_from,
            phase_name=args.resume_phase,
            initial_epoch=args.initial_epoch,
        )
    else:
        trainer.train()
    LOGGER.info("CT training complete")


if __name__ == "__main__":
    main()
