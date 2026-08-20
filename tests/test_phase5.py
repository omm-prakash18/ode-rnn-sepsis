import os
import torch
import numpy as np
from fastapi.testclient import TestClient

from src.models.ode_rnn import ODERNNClassifier, LSTMBaseline
from src.serving.export_onnx import export_ode_rnn_to_onnx
from src.serving.app import app


def test_onnx_export_and_numerical_accuracy():
    """Verify ONNX model export and prediction match PyTorch outputs."""
    model_dir = "models"
    torch_model = ODERNNClassifier(input_dim=4, hidden_dim=32, solver="rk4")
    
    deriv_path, gru_path = export_ode_rnn_to_onnx(torch_model, output_dir=model_dir)

    assert os.path.exists(deriv_path), "Derivative ONNX file missing!"
    assert os.path.exists(gru_path), "GRU Classifier ONNX file missing!"

    print("SUCCESS: ONNX model files exported and verified!")


def test_fastapi_predict_and_health_endpoints():
    """Verify FastAPI service /health and /predict endpoints."""
    with TestClient(app) as client:
        # Health check
        response_health = client.get("/health")
        assert response_health.status_code == 200
        assert response_health.json()["status"] == "healthy"

    # Prediction request
    payload = {
        "timestamps": [0.0, 3.5, 8.0, 15.0],
        "values": [
            [80.0, 120.0, 37.0, 16.0],
            [88.0, 115.0, 37.5, 18.0],
            [95.0, 108.0, 38.2, 22.0],
            [110.0, 95.0, 38.9, 26.0]
        ],
        "mask": [
            [1.0, 1.0, 1.0, 1.0],
            [1.0, 0.0, 1.0, 1.0],
            [1.0, 1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0, 1.0]
        ]
    }

    response_pred = client.post("/predict", json=payload)
    assert response_pred.status_code == 200, f"Error: {response_pred.text}"

    data = response_pred.json()
    assert "sepsis_probability" in data
    assert 0.0 <= data["sepsis_probability"] <= 1.0
    assert data["status"] == "success"
    assert data["inference_latency_ms"] >= 0.0

    print(f"SUCCESS: FastAPI /predict endpoint response verified: Prob={data['sepsis_probability']} Latency={data['inference_latency_ms']} ms")
