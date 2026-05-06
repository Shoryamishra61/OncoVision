"""Shared pytest fixtures for OncoVision test suite."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
os.environ["KERAS_HOME"] = str(PROJECT_ROOT / ".keras")
os.environ["HOME"] = str(PROJECT_ROOT)
os.environ["USERPROFILE"] = str(PROJECT_ROOT)


@pytest.fixture(scope="session")
def project_root() -> Path:
    return PROJECT_ROOT


@pytest.fixture(scope="session")
def config_path() -> Path:
    return PROJECT_ROOT / "configs" / "train_config.yaml"


@pytest.fixture(scope="session")
def config(config_path: Path) -> dict:
    from src.utils.config import load_config
    return load_config(config_path)


@pytest.fixture(scope="session")
def class_names(config: dict) -> list[str]:
    return [str(c) for c in config["model"]["class_names"]]


@pytest.fixture
def sample_image_uint8() -> np.ndarray:
    """Synthetic 224x224x3 H&E-like image (pink/purple tones)."""
    rng = np.random.RandomState(42)
    img = rng.randint(120, 220, (224, 224, 3), dtype=np.uint8)
    img[:, :, 0] = np.clip(img[:, :, 0] + 40, 0, 255)  # pinkish
    img[:, :, 2] = np.clip(img[:, :, 2] + 20, 0, 255)  # purplish
    return img


@pytest.fixture
def sample_jpeg_bytes(sample_image_uint8: np.ndarray) -> bytes:
    """JPEG-encoded bytes from sample image."""
    import cv2
    success, buf = cv2.imencode(".jpg", cv2.cvtColor(sample_image_uint8, cv2.COLOR_RGB2BGR))
    assert success
    return buf.tobytes()


@pytest.fixture
def sample_png_bytes(sample_image_uint8: np.ndarray) -> bytes:
    """PNG-encoded bytes from sample image."""
    import cv2
    success, buf = cv2.imencode(".png", cv2.cvtColor(sample_image_uint8, cv2.COLOR_RGB2BGR))
    assert success
    return buf.tobytes()


@pytest.fixture(scope="session")
def model_path(project_root: Path) -> Path:
    p = project_root / "models" / "checkpoints" / "best_model.keras"
    if not p.exists():
        pytest.skip(f"Model checkpoint not found: {p}")
    return p


@pytest.fixture(scope="session")
def trained_model(model_path: Path):
    """Session-scoped trained Keras model."""
    import tensorflow as tf
    return tf.keras.models.load_model(model_path)


@pytest.fixture(scope="session")
def predictor(model_path: Path, config_path: Path):
    """Session-scoped OncoVisionPredictor."""
    from src.inference.predictor import OncoVisionPredictor
    return OncoVisionPredictor(model_path=model_path, config_path=config_path)


@pytest.fixture(scope="session")
def api_client(model_path: Path, config_path: Path):
    """FastAPI TestClient with loaded model."""
    os.environ["ONCOVISION_MODEL_PATH"] = str(model_path)
    os.environ["ONCOVISION_CONFIG"] = str(config_path)
    # Force re-import to pick up env vars
    import importlib
    import src.inference.api as api_module
    importlib.reload(api_module)
    api_module.load_predictor()
    from fastapi.testclient import TestClient
    return TestClient(api_module.app)

