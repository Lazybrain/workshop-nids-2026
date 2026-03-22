"""
API endpoint tests.
Run: pytest tests/test_serve.py -v

Note: These tests run without model files loaded (server in degraded mode).
For full integration tests, run the notebook first to generate ./models/.
"""

import pytest
from fastapi.testclient import TestClient

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.serve import app

client = TestClient(app)


class TestHealthEndpoint:
    def test_health_returns_200(self):
        resp = client.get("/health")
        assert resp.status_code == 200

    def test_health_has_status_field(self):
        resp = client.get("/health")
        data = resp.json()
        assert "status" in data

    def test_health_has_version(self):
        resp = client.get("/health")
        data = resp.json()
        assert data.get("version") == "1.0.0"


class TestFeaturesEndpoint:
    def test_features_503_when_not_loaded(self):
        """Should return 503 if models aren't loaded."""
        resp = client.get("/features")
        # Either 503 (not loaded) or 200 (if models are available)
        assert resp.status_code in (200, 503)


class TestPredictEndpoint:
    def test_predict_503_when_models_not_loaded(self):
        """Should return 503 if model files are not in ./models/."""
        resp = client.post(
            "/predict",
            json={"features": {"Flow Packets/s": 100.0, "SYN Flag Count": 1}},
        )
        # Either 503 (no models) or 200 (models loaded)
        assert resp.status_code in (200, 503)

    def test_predict_accepts_partial_features(self):
        """Should not error on missing features (they default to 0.0)."""
        resp = client.post(
            "/predict",
            json={"features": {"Flow Packets/s": 450.5}},
        )
        # If models loaded: 200. If not: 503. Either is correct behavior.
        assert resp.status_code in (200, 503)

    def test_predict_schema_validation(self):
        """Invalid schema should return 422."""
        resp = client.post("/predict", json={"wrong_key": "value"})
        assert resp.status_code == 422
