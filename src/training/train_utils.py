import torch
import torch.nn as nn
import numpy as np
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc
from typing import Dict, Any, Tuple, List


def train_epoch_ode_rnn(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device
) -> float:
    """Trains ODE-RNN model for one epoch."""
    model.train()
    total_loss = 0.0

    for batch in dataloader:
        values = batch["values"].to(device)
        timestamps = batch["timestamps"].to(device)
        mask = batch["mask"].to(device)
        labels = batch["labels"].to(device)
        seq_lengths = batch["seq_lengths"].to(device)

        optimizer.zero_grad()
        logits, _ = model(values, timestamps, mask, seq_lengths)
        loss = criterion(logits.squeeze(-1), labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * values.shape[0]

    return total_loss / len(dataloader.dataset)


def evaluate_model(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    device: torch.device,
    is_lstm: bool = False
) -> Tuple[float, float, float]:
    """
    Evaluates model returning (Loss, AUROC, AUPRC).
    """
    model.eval()
    all_probs = []
    all_labels = []
    criterion = nn.BCEWithLogitsLoss()
    total_loss = 0.0

    with torch.no_grad():
        for batch in dataloader:
            values = batch["values"].to(device)
            timestamps = batch["timestamps"].to(device)
            mask = batch["mask"].to(device)
            labels = batch["labels"].to(device)
            seq_lengths = batch["seq_lengths"].to(device)

            if is_lstm:
                logits = model(values, mask, seq_lengths)
            else:
                logits, _ = model(values, timestamps, mask, seq_lengths)

            loss = criterion(logits.squeeze(-1), labels)
            probs = torch.sigmoid(logits.squeeze(-1))

            total_loss += loss.item() * values.shape[0]
            all_probs.extend(probs.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    all_probs = np.array(all_probs)
    all_labels = np.array(all_labels)

    avg_loss = total_loss / len(dataloader.dataset)
    auroc = roc_auc_score(all_labels, all_probs) if len(np.unique(all_labels)) > 1 else 0.5

    precision, recall, _ = precision_recall_curve(all_labels, all_probs)
    auprc = auc(recall, precision)

    return avg_loss, auroc, auprc


def track_hidden_norms(
    model: nn.Module,
    sample_batch: Dict[str, torch.Tensor],
    device: torch.device
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Diagnostic: Computes norm ||h(t)|| over continuous time between observation steps.
    Used to detect degenerate flat ODE dynamics.
    """
    model.eval()
    values = sample_batch["values"].to(device)
    timestamps = sample_batch["timestamps"].to(device)
    mask = sample_batch["mask"].to(device)
    seq_lengths = sample_batch["seq_lengths"].to(device)

    with torch.no_grad():
        _, hidden_traj = model(values, timestamps, mask, seq_lengths, return_hidden_trajectory=True)

    # hidden_traj is list of [B, hidden_dim] tensors across time steps
    hidden_norms = [torch.norm(h_t, dim=-1).mean().cpu().item() for h_t in hidden_traj]
    ts = timestamps[0, :len(hidden_norms)].cpu().numpy()

    return ts, np.array(hidden_norms)
