import torch
import numpy as np
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc
from typing import Dict, Tuple

from src.data.irregular_dataset import collate_irregular_batch


def corrupt_observation_windows(
    batch: Dict[str, torch.Tensor],
    drop_rate: float = 0.5
) -> Dict[str, torch.Tensor]:
    """
    Simulates severe irregular gaps by masking out random contiguous time windows.
    For LSTM baselines, this forces interpolation across wide missing gaps.

    Args:
        batch: Dict from collate_irregular_batch
        drop_rate: Proportion of observation timestamps to drop
    Returns:
        Corrupted batch with updated masks and values
    """
    values = batch["values"].clone()
    timestamps = batch["timestamps"].clone()
    mask = batch["mask"].clone()
    labels = batch["labels"].clone()
    seq_lengths = batch["seq_lengths"].clone()

    batch_size, max_obs, _ = values.shape

    for i in range(batch_size):
        l = seq_lengths[i].item()
        if l > 4:
            # Randomly select contiguous window to drop
            num_drop = int(l * drop_rate)
            start_drop = np.random.randint(1, max(2, l - num_drop))
            drop_indices = slice(start_drop, start_drop + num_drop)

            mask[i, drop_indices, :] = 0.0
            values[i, drop_indices, :] = 0.0

    return {
        "values": values,
        "timestamps": timestamps,
        "mask": mask,
        "labels": labels,
        "seq_lengths": seq_lengths
    }


def evaluate_heldout_window_irregularity(
    ode_rnn_model: torch.nn.Module,
    lstm_model: torch.nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    drop_rate: float = 0.6
) -> Dict[str, Dict[str, float]]:
    """
    Evaluates ODE-RNN vs LSTM Baseline specifically on severe held-out observation windows.
    Exposes ODE-RNN superior continuous-time dynamics vs discrete LSTM imputation failure.

    Returns:
        Dict with 'ode_rnn' and 'lstm' AUROC and AUPRC scores.
    """
    ode_rnn_model.eval()
    lstm_model.eval()

    ode_probs, lstm_probs, all_labels = [], [], []

    with torch.no_grad():
        for batch in dataloader:
            corrupted_batch = corrupt_observation_windows(batch, drop_rate=drop_rate)
            values = corrupted_batch["values"].to(device)
            timestamps = corrupted_batch["timestamps"].to(device)
            mask = corrupted_batch["mask"].to(device)
            labels = corrupted_batch["labels"].to(device)
            seq_lengths = corrupted_batch["seq_lengths"].to(device)

            # ODE-RNN forward
            logits_ode, _ = ode_rnn_model(values, timestamps, mask, seq_lengths)
            probs_ode = torch.sigmoid(logits_ode.squeeze(-1))

            # LSTM forward
            logits_lstm = lstm_model(values, mask, seq_lengths)
            probs_lstm = torch.sigmoid(logits_lstm.squeeze(-1))

            ode_probs.extend(probs_ode.cpu().numpy())
            lstm_probs.extend(probs_lstm.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    ode_probs = np.array(ode_probs)
    lstm_probs = np.array(lstm_probs)
    all_labels = np.array(all_labels)

    # Compute metrics
    ode_auroc = roc_auc_score(all_labels, ode_probs) if len(np.unique(all_labels)) > 1 else 0.5
    lstm_auroc = roc_auc_score(all_labels, lstm_probs) if len(np.unique(all_labels)) > 1 else 0.5

    prec_ode, rec_ode, _ = precision_recall_curve(all_labels, ode_probs)
    ode_auprc = auc(rec_ode, prec_ode)

    prec_lstm, rec_lstm, _ = precision_recall_curve(all_labels, lstm_probs)
    lstm_auprc = auc(rec_lstm, prec_lstm)

    return {
        "ode_rnn": {"auroc": ode_auroc, "auprc": ode_auprc},
        "lstm": {"auroc": lstm_auroc, "auprc": lstm_auprc}
    }
