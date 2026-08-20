import os
import sys
import time
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import List, Optional
import onnxruntime as ort

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

app = FastAPI(
    title="Continuous-Time ODE-RNN Sepsis Prediction Microservice",
    description="Low-latency irregular time series inference service with embedded RK4 ODE solver.",
    version="1.0.0"
)


class PredictRequest(BaseModel):
    timestamps: List[float] = Field(..., example=[0.0, 2.5, 6.0, 12.0])
    values: List[List[float]] = Field(..., example=[[80.0, 120.0, 37.0, 16.0], [85.0, 118.0, 37.2, 18.0], [92.0, 110.0, 38.1, 20.0], [105.0, 98.0, 38.5, 24.0]])
    mask: List[List[float]] = Field(..., example=[[1.0, 1.0, 1.0, 1.0], [1.0, 0.0, 1.0, 1.0], [1.0, 1.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]])


class PredictResponse(BaseModel):
    sepsis_probability: float
    sepsis_risk_level: str
    inference_latency_ms: float
    status: str


# Global ONNX Sessions
ORT_DERIVATIVE_SESSION: Optional[ort.InferenceSession] = None
ORT_GRU_SESSION: Optional[ort.InferenceSession] = None


def load_onnx_models():
    global ORT_DERIVATIVE_SESSION, ORT_GRU_SESSION
    model_dir = "models"
    deriv_path = os.path.join(model_dir, "ode_derivative.onnx")
    gru_path = os.path.join(model_dir, "gru_classifier.onnx")

    if not os.path.exists(deriv_path) or not os.path.exists(gru_path):
        # Auto-export if models directory is missing
        from src.models.ode_rnn import ODERNNClassifier
        from src.serving.export_onnx import export_ode_rnn_to_onnx
        m = ODERNNClassifier(input_dim=4, hidden_dim=32)
        export_ode_rnn_to_onnx(m, output_dir=model_dir)

    ORT_DERIVATIVE_SESSION = ort.InferenceSession(deriv_path, providers=["CPUExecutionProvider"])
    ORT_GRU_SESSION = ort.InferenceSession(gru_path, providers=["CPUExecutionProvider"])
    print("[INFO] Loaded ONNX Runtime inference sessions successfully.")


@app.on_event("startup")
def startup_event():
    load_onnx_models()


def rk4_step_onnx(session: ort.InferenceSession, t: float, h: np.ndarray, dt: float) -> np.ndarray:
    """Fixed-step 4th-order Runge-Kutta step using ONNX Runtime derivative session."""
    def eval_f(t_val, h_val):
        t_in = np.array([t_val], dtype=np.float32)
        out = session.run(None, {"t": t_in, "h": h_val.astype(np.float32)})[0]
        return out

    k1 = eval_f(t, h)
    k2 = eval_f(t + 0.5 * dt, h + 0.5 * dt * k1)
    k3 = eval_f(t + 0.5 * dt, h + 0.5 * dt * k2)
    k4 = eval_f(t + dt, h + dt * k3)

    return h + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


@app.post("/predict", response_model=PredictResponse)
def predict_sepsis(req: PredictRequest):
    start_time = time.time()

    timestamps = np.array(req.timestamps, dtype=np.float32)
    values = np.array(req.values, dtype=np.float32)
    mask = np.array(req.mask, dtype=np.float32)

    n_obs = len(timestamps)
    if n_obs == 0 or len(values) != n_obs or len(mask) != n_obs:
        raise HTTPException(status_code=400, detail="Mismatched input lengths for timestamps, values, and mask.")

    # Hidden state dimension (matching exported ONNX model)
    hidden_dim = 32
    h = np.zeros((1, hidden_dim), dtype=np.float32)

    # Sequence Loop: Alternate RK4 ODE integration and GRU state jumps
    logits = np.array([[0.0]], dtype=np.float32)

    for i in range(n_obs):
        if i > 0:
            t_prev = timestamps[i - 1]
            t_curr = timestamps[i]
            dt = t_curr - t_prev
            if dt > 1e-5:
                # Embedded RK4 step (dt integration)
                h = rk4_step_onnx(ORT_DERIVATIVE_SESSION, float(t_prev), h, float(dt))

        # Discrete GRU Update
        x_i = values[i:i+1, :]  # [1, input_dim]
        m_i = mask[i:i+1, :]    # [1, input_dim]
        gru_input = np.concatenate([x_i, m_i], axis=-1).astype(np.float32)

        outputs = ORT_GRU_SESSION.run(None, {"gru_input": gru_input, "h": h})
        h = outputs[0]
        logits = outputs[1]

    # Compute probability via sigmoid
    prob = float(1.0 / (1.0 + np.exp(-logits[0, 0])))
    latency_ms = (time.time() - start_time) * 1000.0

    risk_level = "HIGH" if prob >= 0.5 else ("MEDIUM" if prob >= 0.25 else "LOW")

    return PredictResponse(
        sepsis_probability=round(prob, 4),
        sepsis_risk_level=risk_level,
        inference_latency_ms=round(latency_ms, 2),
        status="success"
    )


@app.get("/health")
def health_check():
    return {"status": "healthy", "service": "ODE-RNN Sepsis Predictor"}
