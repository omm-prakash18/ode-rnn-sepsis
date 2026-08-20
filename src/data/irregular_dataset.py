import torch
import numpy as np
from torch.utils.data import Dataset
from typing import List, Tuple, Dict, Any


def generate_synthetic_icu_dataset(
    num_patients: int = 200,
    num_channels: int = 4,
    min_obs: int = 10,
    max_obs: int = 30,
    t_max: float = 24.0,
    missing_rate: float = 0.4,
    seed: int = 42
) -> List[Dict[str, Any]]:
    """
    Generates a synthetic irregular ICU vitals dataset.
    Channels: e.g. [Heart Rate, Systolic BP, Temperature, Respiration Rate]

    Args:
        num_patients: Number of patient sequences
        num_channels: Number of vital sign channels
        min_obs: Minimum observation timestamps per patient
        max_obs: Maximum observation timestamps per patient
        t_max: Maximum observation horizon in hours
        missing_rate: Probability that a channel is missing at an observation timestamp
        seed: Random seed
    Returns:
        List of dictionaries with keys: 'values', 'timestamps', 'mask', 'label'
    """
    np.random.seed(seed)
    torch.manual_seed(seed)

    dataset = []
    channel_means = np.array([80.0, 120.0, 37.0, 16.0], dtype=np.float32)
    channel_stds = np.array([12.0, 15.0, 0.8, 3.0], dtype=np.float32)

    for p in range(num_patients):
        n_obs = np.random.randint(min_obs, max_obs + 1)
        # Irregular timestamps monotonically increasing U(0, t_max)
        t_raw = np.sort(np.random.uniform(0.0, t_max, size=n_obs)).astype(np.float32)
        t_raw[0] = 0.0  # Force first observation at t=0

        # Sepsis label (binary) based on non-linear drift in vitals
        has_sepsis = 1 if np.random.rand() < 0.3 else 0

        # Generate base signal trajectories
        values = np.zeros((n_obs, num_channels), dtype=np.float32)
        mask = np.ones((n_obs, num_channels), dtype=np.float32)

        for c in range(num_channels):
            # Base sinusoidal + random walk drift
            drift = (0.5 * t_raw / t_max) if has_sepsis else (0.1 * np.sin(t_raw / 3.0))
            val_c = channel_means[c] + channel_stds[c] * (drift + np.random.normal(0, 0.5, size=n_obs))
            values[:, c] = val_c

            # Randomly drop observations per channel
            m_c = (np.random.rand(n_obs) > missing_rate).astype(np.float32)
            # Ensure at least one observation per timestamp
            if m_c.sum() == 0:
                m_c[np.random.randint(0, n_obs)] = 1.0
            mask[:, c] = m_c

        # Zero-out missing values (mask=0) so no fake values pollute raw data
        values = values * mask

        dataset.append({
            "values": torch.from_numpy(values),        # [n_obs, num_channels]
            "timestamps": torch.from_numpy(t_raw),     # [n_obs]
            "mask": torch.from_numpy(mask),            # [n_obs, num_channels]
            "label": torch.tensor(has_sepsis, dtype=torch.float32)
        })

    return dataset


class IrregularICUDataset(Dataset):
    """PyTorch Dataset wrapper for irregular time series."""
    def __init__(self, data_list: List[Dict[str, Any]]):
        self.data = data_list

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return self.data[idx]


def collate_irregular_batch(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """
    Custom collate_fn for batching variable-length irregular time series.

    Pads sequences to max_obs_len within the batch WITHOUT value imputation.

    Returns:
        values: [Batch, max_obs, num_channels]
        timestamps: [Batch, max_obs]
        mask: [Batch, max_obs, num_channels]
        labels: [Batch]
        seq_lengths: [Batch]
    """
    batch_size = len(batch)
    num_channels = batch[0]["values"].shape[1]
    seq_lengths = torch.tensor([item["values"].shape[0] for item in batch], dtype=torch.long)
    max_len = torch.max(seq_lengths).item()

    padded_values = torch.zeros((batch_size, max_len, num_channels), dtype=torch.float32)
    padded_timestamps = torch.zeros((batch_size, max_len), dtype=torch.float32)
    padded_mask = torch.zeros((batch_size, max_len, num_channels), dtype=torch.float32)
    labels = torch.zeros(batch_size, dtype=torch.float32)

    for i, item in enumerate(batch):
        l = item["values"].shape[0]
        padded_values[i, :l, :] = item["values"]
        padded_timestamps[i, :l] = item["timestamps"]
        padded_mask[i, :l, :] = item["mask"]
        labels[i] = item["label"]

    return {
        "values": padded_values,
        "timestamps": padded_timestamps,
        "mask": padded_mask,
        "labels": labels,
        "seq_lengths": seq_lengths
    }
