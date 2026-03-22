"""
serve.py — Production Inference Server
========================================
FastAPI microservice for real-time network intrusion detection.

Run:
    uvicorn src.serve:app --host 0.0.0.0 --port 8000 --reload

Endpoints:
    POST /predict       Classify a single network flow
    POST /predict/batch Classify multiple flows at once
    GET  /health        Server health and model status
    GET  /features      List expected feature names in order
    GET  /metrics       Current model performance metrics

SIEM Integration:
    Splunk:  HTTP Event Collector → POST to /predict, forward JSON to HEC
    Elastic: Logstash pipeline → HTTP input → /predict → Elasticsearch index
    Sentinel: Logic App → HTTP action → /predict → Sentinel incident
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# Import from local package
from src.models import AnomalyAutoencoder
from src.preprocess import load_scaler, load_feature_cols

logger = logging.getLogger("nids")

# ── App ────────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="NIDS Inference API",
    description=(
        "AI-powered Network Intrusion Detection System.\n\n"
        "Ensemble: XGBoost (supervised) + Autoencoder (unsupervised).\n\n"
        "Workshop: AI for Cybersecurity · Dr. Zineb Hidila · EMSI/LPRI"
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Config ─────────────────────────────────────────────────────────────────────
MODEL_DIR = Path("models")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ── Global model state ─────────────────────────────────────────────────────────
_state: Dict[str, Any] = {
    "xgb_model":    None,
    "ae_model":     None,
    "scaler":       None,
    "feature_cols": None,
    "loaded_at":    None,
    "n_predictions": 0,
}


@app.on_event("startup")
async def load_models() -> None:
    """Load all model artifacts at server startup."""
    try:
        _state["xgb_model"]    = joblib.load(MODEL_DIR / "xgb_nids.pkl")
        _state["scaler"]       = load_scaler(MODEL_DIR / "scaler.pkl")
        _state["feature_cols"] = load_feature_cols(MODEL_DIR / "feature_cols.pkl")

        # Autoencoder
        input_dim = len(_state["feature_cols"])
        ae = AnomalyAutoencoder(input_dim=input_dim, encoding_dim=16)
        ae.load_state_dict(
            torch.load(MODEL_DIR / "autoencoder.pt", map_location=DEVICE)
        )
        ae.eval()
        ae._threshold = float(
            np.load(MODEL_DIR / "ae_threshold.npy")[0]
        )
        _state["ae_model"] = ae

        _state["loaded_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        logger.info("✅  All models loaded | device=%s", DEVICE)

    except FileNotFoundError as e:
        logger.warning(
            "⚠️  Model files not found: %s\n"
            "Run the notebook first to generate models, then restart the server.",
            e,
        )


# ── Schemas ────────────────────────────────────────────────────────────────────

class FlowFeatures(BaseModel):
    """A single network flow described by its 78 CICFlowMeter features."""
    features: Dict[str, float] = Field(
        ...,
        description=(
            "Dictionary of feature name → value. "
            "Missing features default to 0.0. "
            "Use GET /features for the full ordered list."
        ),
        example={
            "Flow Packets/s": 450.5,
            "SYN Flag Count": 12,
            "Flow Duration": 0.002,
            "Fwd Packet Length Mean": 48.0,
        },
    )
    use_ensemble: bool = Field(
        False,
        description=(
            "If True, also runs the Autoencoder and returns its score. "
            "Flags as SUSPICIOUS if XGB says BENIGN but AE score exceeds threshold "
            "(possible zero-day)."
        ),
    )


class BatchFlowFeatures(BaseModel):
    """Multiple network flows for batch classification."""
    flows: List[FlowFeatures]


class PredictionResponse(BaseModel):
    label: str = Field(..., description="ATTACK | BENIGN | SUSPICIOUS")
    confidence: float = Field(..., description="XGBoost attack probability [0, 1]")
    ae_score: Optional[float] = Field(None, description="Autoencoder anomaly score")
    ae_anomaly: Optional[bool] = Field(None, description="AE score > threshold")
    model: str = Field(..., description="Model(s) used for this prediction")
    latency_ms: Optional[float] = None


# ── Utilities ──────────────────────────────────────────────────────────────────

def _check_models_loaded() -> None:
    if _state["xgb_model"] is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "Models not loaded. "
                "Run the workshop notebook to generate model files in ./models/, "
                "then restart the server."
            ),
        )


def _build_feature_vector(features: Dict[str, float]) -> np.ndarray:
    """Build a (1, 78) numpy array in the correct feature order."""
    return np.array([[
        features.get(f, 0.0) for f in _state["feature_cols"]
    ]])


# ── Endpoints ──────────────────────────────────────────────────────────────────

@app.post("/predict", response_model=PredictionResponse, tags=["Inference"])
async def predict(flow: FlowFeatures) -> Dict[str, Any]:
    """
    Classify a single network flow as BENIGN, ATTACK, or SUSPICIOUS.

    Provide the 78 CICFlowMeter feature values. Missing features default to 0.0.
    Use GET /features for the complete ordered feature list.
    """
    _check_models_loaded()
    t0 = time.perf_counter()

    try:
        # Build feature vector in correct order
        x_raw = _build_feature_vector(flow.features)
        x_sc  = _state["scaler"].transform(x_raw)

        # XGBoost prediction
        prob  = float(_state["xgb_model"].predict_proba(x_raw)[0, 1])
        label = "ATTACK" if prob > 0.5 else "BENIGN"
        model_name = "xgboost_v1"

        result: Dict[str, Any] = {
            "label":      label,
            "confidence": round(prob, 4),
            "model":      model_name,
        }

        # Optional: Autoencoder anomaly scoring
        if flow.use_ensemble and _state["ae_model"] is not None:
            ae     = _state["ae_model"]
            x_t    = torch.FloatTensor(x_sc).to(DEVICE)
            ae_sc  = float(ae.anomaly_score(x_t)[0])
            ae_anom = ae_sc > ae._threshold

            result["ae_score"]   = round(ae_sc, 6)
            result["ae_anomaly"] = ae_anom

            # Hybrid: if XGB says BENIGN but AE flags → SUSPICIOUS (possible zero-day)
            if ae_anom and label == "BENIGN":
                result["label"] = "SUSPICIOUS"
                result["model"] = "ensemble_v1"

        result["latency_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        _state["n_predictions"] += 1
        return result

    except Exception as e:
        logger.error("Prediction error: %s", e)
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/predict/batch", tags=["Inference"])
async def predict_batch(batch: BatchFlowFeatures) -> List[Dict[str, Any]]:
    """
    Classify multiple network flows in one request.

    More efficient than calling /predict repeatedly for high-throughput scenarios.
    """
    _check_models_loaded()
    results = []
    for flow in batch.flows:
        try:
            x_raw = _build_feature_vector(flow.features)
            prob  = float(_state["xgb_model"].predict_proba(x_raw)[0, 1])
            results.append({
                "label":      "ATTACK" if prob > 0.5 else "BENIGN",
                "confidence": round(prob, 4),
                "model":      "xgboost_v1",
            })
        except Exception as e:
            results.append({"error": str(e)})
    _state["n_predictions"] += len(batch.flows)
    return results


@app.get("/health", tags=["System"])
async def health() -> Dict[str, Any]:
    """Server health check and model status."""
    return {
        "status":           "ok" if _state["xgb_model"] is not None else "degraded",
        "models_loaded":    _state["xgb_model"] is not None,
        "ae_loaded":        _state["ae_model"] is not None,
        "ae_threshold":     _state["ae_model"]._threshold if _state["ae_model"] else None,
        "n_features":       len(_state["feature_cols"]) if _state["feature_cols"] else None,
        "device":           DEVICE,
        "loaded_at":        _state["loaded_at"],
        "total_predictions": _state["n_predictions"],
        "version":          "1.0.0",
    }


@app.get("/features", tags=["System"])
async def list_features() -> Dict[str, Any]:
    """Return the ordered list of expected feature names."""
    if _state["feature_cols"] is None:
        raise HTTPException(status_code=503, detail="Models not loaded")
    return {
        "features": _state["feature_cols"],
        "count":    len(_state["feature_cols"]),
        "note":     "Missing features in /predict requests default to 0.0",
    }


@app.get("/metrics", tags=["System"])
async def model_metrics() -> Dict[str, Any]:
    """Return cached model performance metrics from training."""
    metrics_path = MODEL_DIR / "metrics.json"
    if not metrics_path.exists():
        return {"message": "No metrics file found. Run the notebook to generate it."}
    import json
    with open(metrics_path) as f:
        return json.load(f)
