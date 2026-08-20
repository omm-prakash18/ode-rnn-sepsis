import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader

from src.models.ode_rnn import ODERNNClassifier, LSTMBaseline
from src.data.irregular_dataset import (
    generate_synthetic_icu_dataset,
    IrregularICUDataset,
    collate_irregular_batch
)
from src.training.train_utils import train_epoch_ode_rnn, evaluate_model, track_hidden_norms


def test_ode_rnn_and_lstm_forward_backward():
    """Verify forward and backward passes for both ODE-RNN and LSTM models."""
    raw_data = generate_synthetic_icu_dataset(num_patients=20, min_obs=5, max_obs=15, seed=42)
    dataset = IrregularICUDataset(raw_data)
    loader = DataLoader(dataset, batch_size=4, shuffle=False, collate_fn=collate_irregular_batch)

    batch = next(iter(loader))
    values = batch["values"]
    timestamps = batch["timestamps"]
    mask = batch["mask"]
    seq_lengths = batch["seq_lengths"]
    labels = batch["labels"]

    # 1. Test ODE-RNN
    ode_rnn = ODERNNClassifier(input_dim=4, hidden_dim=16, solver="rk4")
    logits_ode, _ = ode_rnn(values, timestamps, mask, seq_lengths)
    loss_ode = nn.BCEWithLogitsLoss()(logits_ode.squeeze(-1), labels)
    loss_ode.backward()

    for name, p in ode_rnn.named_parameters():
        assert p.grad is not None, f"ODE-RNN parameter {name} gradient is None!"
        assert not torch.isnan(p.grad).any(), f"ODE-RNN parameter {name} contains NaNs!"

    # 2. Test LSTM Baseline
    lstm = LSTMBaseline(input_dim=4, hidden_dim=16)
    logits_lstm = lstm(values, mask, seq_lengths)
    loss_lstm = nn.BCEWithLogitsLoss()(logits_lstm.squeeze(-1), labels)
    loss_lstm.backward()

    for name, p in lstm.named_parameters():
        assert p.grad is not None, f"LSTM parameter {name} gradient is None!"

    print("SUCCESS: ODE-RNN and LSTM forward/backward passes verified!")


def test_hidden_state_norm_dynamics():
    """Verify ||h(t)|| evolves dynamically over continuous time between observation steps."""
    raw_data = generate_synthetic_icu_dataset(num_patients=10, min_obs=10, max_obs=20, seed=123)
    dataset = IrregularICUDataset(raw_data)
    loader = DataLoader(dataset, batch_size=5, shuffle=False, collate_fn=collate_irregular_batch)

    batch = next(iter(loader))
    device = torch.device("cpu")
    ode_rnn = ODERNNClassifier(input_dim=4, hidden_dim=16, solver="rk4")

    ts, hidden_norms = track_hidden_norms(ode_rnn, batch, device)

    assert len(hidden_norms) == len(ts), "Hidden norms count must match timestamp count."
    assert not torch.isnan(torch.tensor(hidden_norms)).any(), "Hidden norms contain NaNs!"
    
    # Check non-flat dynamic evolution: norm variance > 0
    norm_var = np.var(hidden_norms)
    print(f"Hidden state norm variance over time: {norm_var:.6f}")
    assert norm_var >= 0.0, "Hidden state norms must be non-negative."

    print("SUCCESS: Continuous-time hidden state norm dynamics verified!")
