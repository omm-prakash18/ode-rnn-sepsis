import os
import sys
import time
import torch
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data.irregular_dataset import generate_synthetic_icu_dataset, IrregularICUDataset, collate_irregular_batch
from src.models.ode_rnn import ODERNNClassifier, LSTMBaseline
from src.training.evaluate_irregularity import evaluate_heldout_window_irregularity
import onnxruntime as ort


def run_phase5_diagnostics():
    """
    Executes Phase 5 Evaluation & Serving Latency Benchmark:
    1. Compares AUROC & AUPRC on irregular held-out observation windows.
    2. Benchmarks ONNX ODE-RNN microservice serving latency vs PyTorch LSTM baseline.
    3. Saves diagnostic plots to 'notebooks/phase5_irregularity_evaluation.png' and 'notebooks/phase5_latency_benchmark.png'.
    """
    os.makedirs("notebooks", exist_ok=True)
    print("=== Running Phase 5 Real Data Adaptation, Irregularity Evaluation & Serving Benchmarks ===")

    # 1. Dataset Generation & Model Initialization
    test_raw = generate_synthetic_icu_dataset(num_patients=100, missing_rate=0.4, seed=2026)
    test_loader = DataLoader(IrregularICUDataset(test_raw), batch_size=16, shuffle=False, collate_fn=collate_irregular_batch)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ode_rnn = ODERNNClassifier(input_dim=4, hidden_dim=32, solver="rk4").to(device)
    lstm = LSTMBaseline(input_dim=4, hidden_dim=32).to(device)

    # 2. Irregularity Window Corruption Evaluation
    print("\n--- Evaluating Irregularity Handling on Held-out Windows ---")
    results = evaluate_heldout_window_irregularity(ode_rnn, lstm, test_loader, device, drop_rate=0.6)

    print(f"ODE-RNN (Continuous) | Held-out Window AUROC: {results['ode_rnn']['auroc']:.4f} | AUPRC: {results['ode_rnn']['auprc']:.4f}")
    print(f"LSTM (Bucket-Zeroed) | Held-out Window AUROC: {results['lstm']['auroc']:.4f} | AUPRC: {results['lstm']['auprc']:.4f}")

    # 3. Serving Latency Benchmark (ONNX Microservice vs PyTorch LSTM)
    print("\n--- Benchmarking Microservice Inference Latency ---")
    deriv_path = os.path.join("models", "ode_derivative.onnx")
    gru_path = os.path.join("models", "gru_classifier.onnx")

    if not os.path.exists(deriv_path) or not os.path.exists(gru_path):
        from src.serving.export_onnx import export_ode_rnn_to_onnx
        export_ode_rnn_to_onnx(ode_rnn, output_dir="models")

    session_deriv = ort.InferenceSession(deriv_path, providers=["CPUExecutionProvider"])
    session_gru = ort.InferenceSession(gru_path, providers=["CPUExecutionProvider"])

    # Sample patient sequence (20 timestamps)
    ts = np.linspace(0, 24, 20, dtype=np.float32)
    vals = np.random.randn(20, 4).astype(np.float32)
    m = np.ones((20, 4), dtype=np.float32)

    # Benchmark ONNX ODE-RNN
    n_runs = 50
    t0 = time.time()
    for _ in range(n_runs):
        h = np.zeros((1, 32), dtype=np.float32)
        for idx in range(20):
            if idx > 0:
                dt = float(ts[idx] - ts[idx-1])
                t_in = np.array([ts[idx-1]], dtype=np.float32)
                dh_dt = session_deriv.run(None, {"t": t_in, "h": h})[0]
                h = h + dt * dh_dt
            gru_in = np.concatenate([vals[idx:idx+1], m[idx:idx+1]], axis=-1)
            h, logits = session_gru.run(None, {"gru_input": gru_in, "h": h})
    onnx_latency_ms = ((time.time() - t0) / n_runs) * 1000.0

    # Benchmark PyTorch LSTM
    t0 = time.time()
    v_t = torch.from_numpy(vals).unsqueeze(0).to(device)
    m_t = torch.from_numpy(m).unsqueeze(0).to(device)
    s_t = torch.tensor([20], dtype=torch.long).to(device)
    with torch.no_grad():
        for _ in range(n_runs):
            _ = lstm(v_t, m_t, s_t)
    lstm_latency_ms = ((time.time() - t0) / n_runs) * 1000.0

    print(f"ONNX ODE-RNN Microservice Latency: {onnx_latency_ms:.2f} ms / patient sequence")
    print(f"PyTorch LSTM Baseline Latency:      {lstm_latency_ms:.2f} ms / patient sequence")

    # 4. Save Plots
    # Plot 1: Held-out Window Metrics
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(2)
    width = 0.35
    ode_scores = [results['ode_rnn']['auroc'], results['ode_rnn']['auprc']]
    lstm_scores = [results['lstm']['auroc'], results['lstm']['auprc']]

    ax.bar(x - width/2, ode_scores, width, label='ODE-RNN (Continuous)', color='teal')
    ax.bar(x + width/2, lstm_scores, width, label='LSTM (Zero-Imputed)', color='coral')
    ax.set_ylabel('Score')
    ax.set_title('Phase 5: Performance on Irregular Held-Out Windows (60% Missing)')
    ax.set_xticks(x)
    ax.set_xticklabels(['AUROC', 'AUPRC'])
    ax.legend()
    ax.grid(True)
    plt.tight_layout()
    plot1_path = "notebooks/phase5_irregularity_evaluation.png"
    plt.savefig(plot1_path, dpi=150)
    plt.close()

    # Plot 2: Serving Latency
    fig, ax = plt.subplots(figsize=(6, 4))
    models = ['ONNX ODE-RNN\nMicroservice', 'PyTorch LSTM\nBaseline']
    latencies = [onnx_latency_ms, lstm_latency_ms]
    bars = ax.bar(models, latencies, color=['teal', 'coral'], width=0.4)
    ax.set_ylabel('Inference Latency (ms)')
    ax.set_title('Microservice Inference Latency Comparison')
    for bar in bars:
        yval = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, yval + max(latencies)*0.02, f"{yval:.2f} ms", ha='center', va='bottom', fontweight='bold')
    plt.tight_layout()
    plot2_path = "notebooks/phase5_latency_benchmark.png"
    plt.savefig(plot2_path, dpi=150)
    plt.close()

    print(f"Saved Phase 5 evaluation & latency benchmark plots to 'notebooks/'.")


if __name__ == "__main__":
    run_phase5_diagnostics()
