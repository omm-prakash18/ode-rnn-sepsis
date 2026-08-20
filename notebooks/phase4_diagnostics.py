import os
import sys
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data.irregular_dataset import (
    generate_synthetic_icu_dataset,
    IrregularICUDataset,
    collate_irregular_batch
)
from src.models.ode_rnn import ODERNNClassifier, LSTMBaseline
from src.training.train_utils import train_epoch_ode_rnn, evaluate_model, track_hidden_norms


def run_phase4_diagnostics():
    """
    Executes Phase 4 Diagnostics:
    1. Generates irregular synthetic ICU sepsis dataset with 50% missingness rate.
    2. Trains Continuous-Time ODE-RNN vs LSTM Baseline.
    3. Evaluates AUROC and AUPRC.
    4. Logs and visualizes hidden state norm ||h(t)|| dynamics over continuous time.
    5. Saves diagnostic plots to 'notebooks/phase4_ode_rnn_diagnostics.png'.
    """
    os.makedirs("notebooks", exist_ok=True)
    print("=== Running Phase 4 ODE-RNN Model & Baseline Comparison Diagnostics ===")

    # 1. Dataset Generation (Irregularity missing_rate=0.5)
    train_raw = generate_synthetic_icu_dataset(num_patients=120, missing_rate=0.5, seed=42)
    val_raw = generate_synthetic_icu_dataset(num_patients=40, missing_rate=0.5, seed=99)

    train_loader = DataLoader(IrregularICUDataset(train_raw), batch_size=32, shuffle=True, collate_fn=collate_irregular_batch)
    val_loader = DataLoader(IrregularICUDataset(val_raw), batch_size=32, shuffle=False, collate_fn=collate_irregular_batch)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 2. Model Initialization
    ode_rnn = ODERNNClassifier(input_dim=4, hidden_dim=32, solver="rk4", use_adjoint=True).to(device)
    lstm = LSTMBaseline(input_dim=4, hidden_dim=32).to(device)

    opt_ode = torch.optim.Adam(ode_rnn.parameters(), lr=1e-2)
    opt_lstm = torch.optim.Adam(lstm.parameters(), lr=1e-2)
    criterion = nn.BCEWithLogitsLoss()

    print("Training Continuous-Time ODE-RNN vs Standard LSTM Baseline (10 epochs)...", flush=True)

    ode_losses, lstm_losses = [], []
    ode_aurocs, lstm_aurocs = [], []

    for epoch in range(1, 11):
        # Train ODE-RNN
        ode_loss = train_epoch_ode_rnn(ode_rnn, train_loader, opt_ode, criterion, device)
        _, ode_auroc, _ = evaluate_model(ode_rnn, val_loader, device, is_lstm=False)

        # Train LSTM Baseline
        lstm.train()
        l_loss = 0.0
        for batch in train_loader:
            v, m, l, s = batch["values"].to(device), batch["mask"].to(device), batch["labels"].to(device), batch["seq_lengths"].to(device)
            opt_lstm.zero_grad()
            out = lstm(v, m, s)
            loss_val = criterion(out.squeeze(-1), l)
            loss_val.backward()
            opt_lstm.step()
            l_loss += loss_val.item() * v.shape[0]
        lstm_loss = l_loss / len(train_loader.dataset)
        _, lstm_auroc, _ = evaluate_model(lstm, val_loader, device, is_lstm=True)

        ode_losses.append(ode_loss)
        lstm_losses.append(lstm_loss)
        ode_aurocs.append(ode_auroc)
        lstm_aurocs.append(lstm_auroc)

        if epoch % 5 == 0 or epoch == 1:
            print(f"Epoch {epoch:02d}/15 | ODE-RNN Loss: {ode_loss:.4f} (AUROC: {ode_auroc:.3f}) | LSTM Loss: {lstm_loss:.4f} (AUROC: {lstm_auroc:.3f})", flush=True)

    # 3. Hidden State Norm Dynamics Tracking
    sample_batch = next(iter(val_loader))
    ts, hidden_norms = track_hidden_norms(ode_rnn, sample_batch, device)
    norm_variance = np.var(hidden_norms)
    print(f"\nODE-RNN Hidden State Norm Variance: {norm_variance:.6f}")
    if norm_variance < 1e-4:
        print("[WARNING] Flat hidden state dynamics detected! ODE function may be dormant.")
    else:
        print("[DIAGNOSTIC PASSED] Dynamic continuous-time ODE evolution confirmed between observation jumps!")

    # 4. Visualization Plots
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Plot 1: Training Loss Convergence
    axes[0].plot(range(1, 11), ode_losses, 'b-o', label='ODE-RNN')
    axes[0].plot(range(1, 11), lstm_losses, 'r--s', label='LSTM Baseline')
    axes[0].set_title("Phase 4: Training Loss (BCE)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True)

    # Plot 2: Validation AUROC
    axes[1].plot(range(1, 11), ode_aurocs, 'b-o', label='ODE-RNN')
    axes[1].plot(range(1, 11), lstm_aurocs, 'r--s', label='LSTM Baseline')
    axes[1].set_title("Validation AUROC Comparison")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("AUROC")
    axes[1].legend()
    axes[1].grid(True)

    # Plot 3: ||h(t)|| Norm Over Time
    axes[2].plot(ts, hidden_norms, 'g-d', linewidth=2)
    axes[2].set_title("ODE Hidden State Norm ||h(t)|| Over Time")
    axes[2].set_xlabel("Timestamp (Hours)")
    axes[2].set_ylabel("||h(t)||")
    axes[2].grid(True)

    plt.tight_layout()
    plot_path = "notebooks/phase4_ode_rnn_diagnostics.png"
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f"Saved Phase 4 diagnostic plot to '{plot_path}'.")


if __name__ == "__main__":
    run_phase4_diagnostics()
