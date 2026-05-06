"""FastAPI server for OncoVision inference."""

from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

import tensorflow as tf
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.inference.predictor import OncoVisionPredictor
from src.utils.config import DEFAULT_CONFIG_PATH, load_config
from src.utils.logger import get_logger


LOGGER = get_logger(__name__)
CONFIG_PATH = Path(os.getenv("ONCOVISION_CONFIG", str(DEFAULT_CONFIG_PATH)))
CONFIG = load_config(CONFIG_PATH)
API_CONFIG = CONFIG["api"]
MODEL_CONFIG = CONFIG["model"]
START_TIME = time.monotonic()
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

predictor: OncoVisionPredictor | None = None
model_load_error: str | None = None


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    """Manage API startup and shutdown lifecycle.

    Args:
        _: FastAPI application instance.

    Yields:
        Nothing after startup initialization completes.
    """
    load_predictor()
    yield


from fastapi.staticfiles import StaticFiles

app = FastAPI(title="OncoVision API", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)




def load_predictor() -> None:
    """Load the configured model checkpoint on API startup."""
    global predictor, model_load_error
    model_path = Path(os.getenv("ONCOVISION_MODEL_PATH", str(API_CONFIG["model_path"])))
    try:
        predictor = OncoVisionPredictor(model_path=model_path, config_path=CONFIG_PATH)
        model_load_error = None
    except (FileNotFoundError, OSError, ValueError) as error:
        predictor = None
        model_load_error = str(error)
        LOGGER.warning("API started without a loaded model: %s", model_load_error)


@app.get("/health")
def health() -> dict[str, Any]:
    """Return API health and runtime status.

    Returns:
        Health response matching the API contract.
    """
    return {
        "status": "healthy",
        "model_loaded": predictor is not None,
        "uptime_seconds": int(time.monotonic() - START_TIME),
        "gpu_available": bool(tf.config.list_physical_devices("GPU")),
    }


@app.get("/model/info")
def model_info() -> dict[str, Any]:
    """Return model metadata.

    Returns:
        Model metadata response.
    """
    total_params = predictor.model.count_params() if predictor is not None else 0
    return {
        "model_name": str(API_CONFIG["model_name"]),
        "backbone": "ResNet-50",
        "num_classes": int(MODEL_CONFIG["num_classes"]),
        "class_names": [str(class_name) for class_name in MODEL_CONFIG["class_names"]],
        "input_shape": [int(value) for value in MODEL_CONFIG["input_shape"]],
        "test_accuracy": None,
        "total_params": int(total_params),
        "model_loaded": predictor is not None,
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)) -> dict[str, Any]:
    """Run prediction on an uploaded image.

    Args:
        file: Uploaded JPEG or PNG image.

    Returns:
        Prediction response matching the API contract.
    """
    active_predictor = _require_predictor()
    image_bytes = await _read_validated_upload(file)
    try:
        return active_predictor.predict_bytes(image_bytes)
    except ValueError as error:
        raise _error(status_code=422, error_code="invalid_image", message=str(error)) from error


@app.post("/predict/explain")
async def predict_explain(file: UploadFile = File(...)) -> dict[str, Any]:
    """Run prediction and return a Grad-CAM overlay.

    Args:
        file: Uploaded JPEG or PNG image.

    Returns:
        Prediction response extended with Grad-CAM fields.
    """
    active_predictor = _require_predictor()
    image_bytes = await _read_validated_upload(file)
    try:
        return active_predictor.predict_with_explanation_bytes(image_bytes)
    except ValueError as error:
        raise _error(status_code=422, error_code="invalid_image", message=str(error)) from error


@app.exception_handler(HTTPException)
async def http_exception_handler(_: Any, exc: HTTPException) -> JSONResponse:
    """Return structured HTTP errors.

    Args:
        _: Request object, unused.
        exc: Raised HTTP exception.

    Returns:
        JSON error response.
    """
    if isinstance(exc.detail, dict):
        return JSONResponse(status_code=exc.status_code, content=exc.detail)
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": "http_error", "message": str(exc.detail), "status_code": exc.status_code},
    )


def _require_predictor() -> OncoVisionPredictor:
    """Return the active predictor or raise a structured service error.

    Returns:
        Loaded predictor.
    """
    if predictor is None:
        raise _error(
            status_code=503,
            error_code="model_not_loaded",
            message=model_load_error or "Model checkpoint is not loaded",
        )
    return predictor


async def _read_validated_upload(file: UploadFile) -> bytes:
    """Validate upload type and size, then return bytes.

    Args:
        file: Uploaded file.

    Returns:
        Uploaded bytes.
    """
    allowed_content_types = {str(item) for item in API_CONFIG["allowed_content_types"]}
    if file.content_type not in allowed_content_types:
        raise _error(
            status_code=422,
            error_code="invalid_file_type",
            message="Only JPEG and PNG files are accepted",
        )

    image_bytes = await file.read()
    max_bytes = int(API_CONFIG["max_upload_size_mb"]) * 1024 * 1024
    if len(image_bytes) > max_bytes:
        raise _error(
            status_code=422,
            error_code="file_too_large",
            message=f"Uploaded file exceeds {API_CONFIG['max_upload_size_mb']}MB",
        )
    return image_bytes


def _error(status_code: int, error_code: str, message: str) -> HTTPException:
    """Build a structured HTTP exception.

    Args:
        status_code: HTTP status code.
        error_code: Machine-readable error code.
        message: Human-readable message.

    Returns:
        HTTP exception.
    """
    return HTTPException(
        status_code=status_code,
        detail={"error": error_code, "message": message, "status_code": status_code},
    )

# Mount the static web UI (MUST BE LAST to avoid overriding API routes)
WEB_DIR = PROJECT_ROOT / "web"
if WEB_DIR.exists():
    app.mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="web")
