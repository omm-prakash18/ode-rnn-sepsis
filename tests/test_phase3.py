import torch
from torch.utils.data import DataLoader

from src.data.irregular_dataset import (
    generate_synthetic_icu_dataset,
    IrregularICUDataset,
    collate_irregular_batch
)


def test_irregular_data_pipeline_batching():
    """Verify batching preserves per-sample timestamps, sequence lengths, and masks."""
    raw_data = generate_synthetic_icu_dataset(num_patients=50, min_obs=10, max_obs=25, seed=42)
    dataset = IrregularICUDataset(raw_data)
    loader = DataLoader(dataset, batch_size=8, shuffle=False, collate_fn=collate_irregular_batch)

    batch = next(iter(loader))
    values = batch["values"]
    timestamps = batch["timestamps"]
    mask = batch["mask"]
    labels = batch["labels"]
    seq_lengths = batch["seq_lengths"]

    assert values.shape[0] == 8, "Batch size mismatch."
    assert values.dim() == 3, "Values tensor must be 3D [B, max_obs, num_channels]."
    assert timestamps.dim() == 2, "Timestamps tensor must be 2D [B, max_obs]."
    assert mask.shape == values.shape, "Mask shape must match values shape."

    # 1. Check individual sequence lengths match raw dataset
    for i in range(8):
        raw_item = raw_data[i]
        expected_len = raw_item["values"].shape[0]
        assert seq_lengths[i].item() == expected_len, f"Sequence length mismatch for item {i}."

        # Verify timestamps match raw timestamps exactly
        torch.testing.assert_close(timestamps[i, :expected_len], raw_item["timestamps"])

        # Verify unpadded masks match
        torch.testing.assert_close(mask[i, :expected_len], raw_item["mask"])

        # Verify padded area is zeroed out for masks
        if expected_len < timestamps.shape[1]:
            assert torch.all(mask[i, expected_len:] == 0.0), "Padded region mask must be zero."

    print("SUCCESS: Data pipeline batching & timestamp preservation test passed!")


def test_mask_and_no_nan_imputation():
    """Verify that masks flag missing values accurately and no NaNs exist."""
    raw_data = generate_synthetic_icu_dataset(num_patients=30, missing_rate=0.5, seed=123)
    dataset = IrregularICUDataset(raw_data)
    loader = DataLoader(dataset, batch_size=16, shuffle=False, collate_fn=collate_irregular_batch)

    for batch in loader:
        values = batch["values"]
        mask = batch["mask"]
        seq_lengths = batch["seq_lengths"]

        assert not torch.isnan(values).any(), "Values tensor contains NaNs!"
        assert not torch.isnan(mask).any(), "Mask tensor contains NaNs!"

        # Verify where mask==0, values are 0 (no fake observations)
        missing_locations = (mask == 0.0)
        assert torch.all(values[missing_locations] == 0.0), (
            "Unobserved channels must be zeroed out without fake value imputation!"
        )

        # Verify valid observation locations have mask==1.0
        for i, l in enumerate(seq_lengths):
            obs_mask = mask[i, :l]
            assert (obs_mask.sum() > 0), f"Sample {i} has zero observations!"

    print("SUCCESS: Mask flagging and NaN-free data integrity test passed!")
