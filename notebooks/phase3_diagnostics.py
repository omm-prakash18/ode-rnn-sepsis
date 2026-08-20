import os
import sys
import torch
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data.irregular_dataset import generate_synthetic_icu_dataset


def run_phase3_diagnostics():
    """
    Executes Phase 3 Diagnostics:
    Visualizes raw irregular time series observations and channel missingness masks
    for a sample ICU patient.
    """
    os.makedirs("notebooks", exist_ok=True)
    print("=== Running Phase 3 Irregular Data Pipeline Diagnostics ===")

    dataset = generate_synthetic_icu_dataset(num_patients=10, seed=42)
    sample = dataset[0]

    values = sample["values"].numpy()        # [n_obs, num_channels]
    timestamps = sample["timestamps"].numpy() # [n_obs]
    mask = sample["mask"].numpy()            # [n_obs, num_channels]
    label = sample["label"].item()

    channel_names = ["Heart Rate", "Systolic BP", "Temperature", "Resp Rate"]

    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    fig.suptitle(f"Phase 3: Sample ICU Patient Irregular Vitals (Sepsis Label: {int(label)})", fontsize=14, fontweight='bold')

    # Plot 1: Observed Vitals Trajectories
    ax1 = axes[0, 0]
    for c in range(4):
        obs_idx = (mask[:, c] == 1.0)
        ax1.plot(timestamps[obs_idx], values[obs_idx, c], 'o-', label=channel_names[c])
    ax1.set_title("Observed Vitals Over Time")
    ax1.set_xlabel("Time (Hours)")
    ax1.set_ylabel("Measured Value")
    ax1.legend()
    ax1.grid(True)

    # Plot 2: Missingness Mask Heatmap
    ax2 = axes[0, 1]
    cax = ax2.imshow(mask.T, aspect='auto', cmap='Blues', interpolation='nearest')
    ax2.set_title("Channel Observation Mask Matrix (1 = Observed, 0 = Missing)")
    ax2.set_yticks(range(4))
    ax2.set_yticklabels(channel_names)
    ax2.set_xlabel("Observation Timestamp Index")
    fig.colorbar(cax, ax=ax2)

    # Plot 3: Inter-Observation Delta-t Distribution
    ax3 = axes[1, 0]
    dt_intervals = np.diff(timestamps)
    ax3.hist(dt_intervals, bins=10, color='teal', edgecolor='black', alpha=0.7)
    ax3.set_title("Irregular Inter-Observation Time Intervals (Δt)")
    ax3.set_xlabel("Δt (Hours)")
    ax3.set_ylabel("Frequency")
    ax3.grid(True)

    # Plot 4: Channel Sparsity Overview
    ax4 = axes[1, 1]
    obs_counts = mask.sum(axis=0)
    total_stamps = len(timestamps)
    missing_pcts = (1.0 - obs_counts / total_stamps) * 100.0
    bars = ax4.bar(channel_names, missing_pcts, color=['crimson', 'darkorange', 'purple', 'forestgreen'], alpha=0.8)
    ax4.set_title("Channel Missingness Percentage (%)")
    ax4.set_ylabel("Missingness (%)")
    for bar in bars:
        yval = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width()/2, yval + 1, f"{yval:.1f}%", ha='center', va='bottom', fontweight='bold')
    ax4.set_ylim(0, 100)
    ax4.grid(True)

    plt.tight_layout()
    plot_path = "notebooks/phase3_irregular_data_sample.png"
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f"Saved irregular data diagnostic plot to '{plot_path}'.")


if __name__ == "__main__":
    run_phase3_diagnostics()
