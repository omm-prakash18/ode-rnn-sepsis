"""
MIMIC-III / PhysioNet Sepsis Challenge 2019 Data Preprocessing Script.
Note: Raw PSV files require PhysioNet credentialed access.
This module adapts raw PhysioNet ICU files to the Phase 3 irregular dataset format.
"""

import os
import pandas as pd
import numpy as np
import torch
from typing import List, Dict, Any, Tuple


DEFAULT_VITALS_CHANNELS = ["HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp"]


def preprocess_physionet_patient_file(
    filepath: str,
    vitals_channels: List[str] = DEFAULT_VITALS_CHANNELS,
    max_horizon_hours: float = 48.0
) -> Dict[str, torch.Tensor]:
    """
    Reads a single PhysioNet 2019 patient PSV file, performs per-patient z-score
    normalization, right-truncation at 48h, and extracts timestamp/value/mask tensors.

    Args:
        filepath: Path to .psv patient file
        vitals_channels: List of vital signs columns to extract
        max_horizon_hours: Maximum sequence length horizon
    Returns:
        Dict containing: 'values', 'timestamps', 'mask', 'label'
    """
    df = pd.read_csv(filepath, sep="|")

    # 1. Truncate at max horizon or sepsis onset
    df = df[df["ICULOS"] <= max_horizon_hours]
    if len(df) == 0:
        return None

    timestamps = df["ICULOS"].values.astype(np.float32)

    # 2. Extract Sepsis Label (1 if SepsisLabel is ever 1, else 0)
    sepsis_label = 1.0 if (df["SepsisLabel"].sum() > 0) else 0.0

    # 3. Process Vital Sign Channels
    n_obs = len(timestamps)
    num_channels = len(vitals_channels)

    values = np.zeros((n_obs, num_channels), dtype=np.float32)
    mask = np.zeros((n_obs, num_channels), dtype=np.float32)

    for c, channel_name in enumerate(vitals_channels):
        if channel_name in df.columns:
            col_vals = df[channel_name].values
            obs_mask = ~np.isnan(col_vals)

            mask[:, c] = obs_mask.astype(np.float32)
            # Replace NaNs with 0.0 (un-imputed, zeroed where mask=0)
            clean_vals = np.nan_to_num(col_vals, nan=0.0)

            # Per-patient z-score normalization on observed values
            if obs_mask.sum() > 1:
                mean_val = col_vals[obs_mask].mean()
                std_val = col_vals[obs_mask].std() + 1e-5
                clean_vals[obs_mask] = (clean_vals[obs_mask] - mean_val) / std_val

            values[:, c] = clean_vals

    return {
        "values": torch.from_numpy(values),
        "timestamps": torch.from_numpy(timestamps),
        "mask": torch.from_numpy(mask),
        "label": torch.tensor(sepsis_label, dtype=torch.float32)
    }


def load_physionet_sepsis_dataset(
    data_dir: str,
    max_patients: int = 500
) -> List[Dict[str, torch.Tensor]]:
    """
    Iterates over PhysioNet PSV files in data_dir and processes them into irregular dataset list.
    """
    if not os.path.exists(data_dir):
        print(f"[INFO] PhysioNet data directory '{data_dir}' not found. Use synthetic dataset generator for offline verification.")
        return []

    dataset = []
    files = [f for f in os.listdir(data_dir) if f.endswith(".psv")][:max_patients]
    for filename in files:
        filepath = os.path.join(data_dir, filename)
        item = preprocess_physionet_patient_file(filepath)
        if item is not None:
            dataset.append(item)

    print(f"Successfully processed {len(dataset)} PhysioNet patient sequences.")
    return dataset
