"""Integration tests for the FastAPI inference server."""

from __future__ import annotations

import io

import numpy as np
import pytest


class TestHealthEndpoint:
    """GET /health endpoint tests."""

    def test_returns_200(self, api_client):
        r = api_client.get("/health")
        assert r.status_code == 200

    def test_required_fields(self, api_client):
        data = api_client.get("/health").json()
        assert "status" in data
        assert "model_loaded" in data
        assert "gpu_available" in data
        assert "uptime_seconds" in data

    def test_model_is_loaded(self, api_client):
        data = api_client.get("/health").json()
        assert data["model_loaded"] is True


class TestModelInfoEndpoint:
    """GET /model/info endpoint tests."""

    def test_returns_200(self, api_client):
        r = api_client.get("/model/info")
        assert r.status_code == 200

    def test_correct_metadata(self, api_client):
        data = api_client.get("/model/info").json()
        assert data["backbone"] == "ResNet-50"
        assert data["num_classes"] == 3
        assert len(data["class_names"]) == 3
        assert data["input_shape"] == [224, 224, 3]
        assert data["total_params"] > 24_000_000


class TestPredictEndpoint:
    """POST /predict endpoint tests."""

    def test_valid_jpeg(self, api_client, sample_jpeg_bytes):
        r = api_client.post("/predict", files={"file": ("test.jpg", sample_jpeg_bytes, "image/jpeg")})
        assert r.status_code == 200
        data = r.json()
        assert "prediction" in data
        assert "confidence" in data
        assert "probabilities" in data
        assert "is_ood" in data
        assert "entropy" in data
        assert "feature_norm" in data

    def test_valid_png(self, api_client, sample_png_bytes):
        r = api_client.post("/predict", files={"file": ("test.png", sample_png_bytes, "image/png")})
        assert r.status_code == 200

    def test_confidence_range(self, api_client, sample_jpeg_bytes):
        data = api_client.post("/predict", files={"file": ("t.jpg", sample_jpeg_bytes, "image/jpeg")}).json()
        assert 0.0 <= data["confidence"] <= 1.0

    def test_probabilities_sum_to_one(self, api_client, sample_jpeg_bytes):
        data = api_client.post("/predict", files={"file": ("t.jpg", sample_jpeg_bytes, "image/jpeg")}).json()
        total = sum(data["probabilities"].values())
        assert abs(total - 1.0) < 0.01

    def test_invalid_file_type_rejected(self, api_client):
        r = api_client.post("/predict", files={"file": ("test.txt", b"hello world", "text/plain")})
        assert r.status_code == 422
        assert r.json()["error"] == "invalid_file_type"

    def test_oversized_file_rejected(self, api_client):
        big = b"\x00" * (11 * 1024 * 1024)  # 11MB
        r = api_client.post("/predict", files={"file": ("big.jpg", big, "image/jpeg")})
        assert r.status_code == 422
        assert r.json()["error"] == "file_too_large"

    def test_error_json_schema(self, api_client):
        r = api_client.post("/predict", files={"file": ("test.txt", b"x", "text/plain")})
        data = r.json()
        assert "error" in data
        assert "message" in data
        assert "status_code" in data


class TestPredictExplainEndpoint:
    """POST /predict/explain endpoint tests."""

    def test_returns_gradcam(self, api_client, sample_jpeg_bytes):
        r = api_client.post("/predict/explain", files={"file": ("t.jpg", sample_jpeg_bytes, "image/jpeg")})
        assert r.status_code == 200
        data = r.json()
        assert "gradcam_heatmap" in data
        assert data["gradcam_heatmap"].startswith("data:image/png;base64,")
        assert "target_layer" in data
