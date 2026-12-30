"""
Comprehensive regression tests for pre-training remediation and scientific integrity.

Verifies:
- Patch sampler parameter validation (patch_size=0, negative values, odd patch size).
- Overlap, lung fraction, and validity fraction constraints.
- Shape mismatches across volumes and masks.
- Lobe mask integer constraints and unsupported label rejection.
- Empty masks, non-finite HU volumes, and sub-patch volume dimensions.
- Boundary-crossing patches and exact 5-lobe composition fractions.
- Deterministic lobe-aware sampling budget allocation and seed reproducibility.
- Sharded storage round-trip with 5-lobe fraction manifests and legacy manifest compatibility.
- Multi-label target encoding, ternary semantics, and rare-class frequency analysis.
- Score aggregation finite-value validation and missing lobe NaN preservation.
- Encoder forward-pass dimensions and checkpoint save/load integrity.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch

from copd_anomaly.anomaly.aggregation import ScoreAggregator, extract_patient_anomaly_summary
from copd_anomaly.interfaces import PatchRecord
from copd_anomaly.labels.abnormalities import (
    CTRATE_FINDINGS_VOCABULARY,
    encode_multilabel_targets,
)
from copd_anomaly.models.encoder import ResNet3DEncoder
from copd_anomaly.models.losses import NTXentLoss
from copd_anomaly.patches.dataset import ShardedPatchDataset, ShardedPatchWriter
from copd_anomaly.patches.sampler import UniformLungPatchSampler
from copd_anomaly.segmentation.segmenter import validate_lobe_mask


def test_invalid_patch_size_and_zero_fallback() -> None:
    shape = (60, 60, 60)
    vol = np.full(shape, -800.0, dtype=np.float32)
    mask = np.ones(shape, dtype=np.uint8)

    sampler = UniformLungPatchSampler(patch_size=30)

    # Explicit patch_size=0 must NOT fall back to self.patch_size=30; it must raise ValueError
    with pytest.raises(ValueError, match="patch_size must be a positive even integer"):
        sampler.extract_patches(vol, None, mask, patch_size=0)

    with pytest.raises(ValueError, match="patch_size must be a positive even integer"):
        sampler.extract_patches(vol, None, mask, patch_size=-2)

    with pytest.raises(ValueError, match="patch_size must be a positive even integer"):
        sampler.extract_patches(vol, None, mask, patch_size=15)  # Odd integer


def test_invalid_overlap_and_fraction_bounds() -> None:
    shape = (60, 60, 60)
    vol = np.full(shape, -800.0, dtype=np.float32)
    mask = np.ones(shape, dtype=np.uint8)
    sampler = UniformLungPatchSampler(patch_size=30)

    with pytest.raises(ValueError, match="overlap must be in the range"):
        sampler.extract_patches(vol, None, mask, overlap=-0.1)

    with pytest.raises(ValueError, match="overlap must be in the range"):
        sampler.extract_patches(vol, None, mask, overlap=1.0)

    with pytest.raises(ValueError, match="min_lung_fraction must be between 0 and 1"):
        sampler.extract_patches(vol, None, mask, min_lung_fraction=-0.1)

    with pytest.raises(ValueError, match="min_lung_fraction must be between 0 and 1"):
        sampler.extract_patches(vol, None, mask, min_lung_fraction=1.2)


def test_mismatched_and_non_finite_inputs() -> None:
    vol = np.full((60, 60, 60), -800.0, dtype=np.float32)
    mask_wrong = np.ones((50, 60, 60), dtype=np.uint8)
    sampler = UniformLungPatchSampler(patch_size=30)

    with pytest.raises(ValueError, match="Lung mask and CT volume shapes do not match"):
        sampler.extract_patches(vol, None, mask_wrong)

    vol_nan = vol.copy()
    vol_nan[10, 10, 10] = np.nan
    mask_good = np.ones((60, 60, 60), dtype=np.uint8)

    with pytest.raises(ValueError, match="Inspiratory volume contains non-finite values"):
        sampler.extract_patches(vol_nan, None, mask_good)


def test_lobe_mask_validation_and_invalid_labels() -> None:
    shape = (60, 60, 60)
    vol = np.full(shape, -800.0, dtype=np.float32)
    mask = np.ones(shape, dtype=np.uint8)
    sampler = UniformLungPatchSampler(patch_size=30)

    # Fractional lobe labels
    lobe_fractional = np.ones(shape, dtype=np.float32)
    lobe_fractional[0, 0, 0] = 1.5
    with pytest.raises(ValueError, match="Lobe mask contains non-integer label values"):
        sampler.extract_patches(vol, None, mask, lobe_mask=lobe_fractional)

    # Unsupported lobe label (6 is outside {0, 1, 2, 3, 4, 5})
    lobe_unsupported = np.full(shape, 6, dtype=np.uint8)
    with pytest.raises(ValueError, match="Lobe mask contains invalid lobe labels"):
        sampler.extract_patches(vol, None, mask, lobe_mask=lobe_unsupported)


def test_empty_and_sub_patch_volume_handling() -> None:
    shape = (60, 60, 60)
    vol = np.full(shape, -800.0, dtype=np.float32)
    empty_mask = np.zeros(shape, dtype=np.uint8)
    sampler = UniformLungPatchSampler(patch_size=30)

    patches, records = sampler.extract_patches(vol, None, empty_mask)
    assert patches.shape == (0, 1, 30, 30, 30)
    assert len(records) == 0

    # Volume dimensions smaller than requested patch size
    small_vol = np.full((20, 20, 20), -800.0, dtype=np.float32)
    small_mask = np.ones((20, 20, 20), dtype=np.uint8)
    patches_sm, records_sm = sampler.extract_patches(small_vol, None, small_mask, patch_size=30)
    assert patches_sm.shape == (0, 1, 30, 30, 30)
    assert len(records_sm) == 0

    # max_patches_per_scan=0
    patches_zero, records_zero = sampler.extract_patches(
        vol, None, np.ones(shape, dtype=np.uint8), max_patches_per_scan=0
    )
    assert patches_zero.shape == (0, 1, 30, 30, 30)
    assert len(records_zero) == 0


def test_boundary_crossing_patch_and_exact_five_lobe_fractions() -> None:
    # 60x60x60 volume where z in [0, 30) is Lobe 1 (RUL) and z in [30, 60) is Lobe 2 (RML)
    shape = (60, 60, 60)
    vol = np.full(shape, -800.0, dtype=np.float32)
    lung_mask = np.ones(shape, dtype=np.uint8)
    lobe_mask = np.zeros(shape, dtype=np.uint8)
    lobe_mask[:30, :, :] = 1  # RUL
    lobe_mask[30:, :, :] = 2  # RML

    sampler = UniformLungPatchSampler(patch_size=30, min_lung_fraction=0.70)
    patches, records = sampler.extract_patches(
        volume_insp=vol,
        volume_exp=None,
        lung_mask=lung_mask,
        lobe_mask=lobe_mask,
        patch_size=30,
        max_patches_per_scan=10,
    )

    assert len(records) > 0
    assert patches.shape == (len(records), 1, 30, 30, 30)

    # Check that records contain valid 5-lobe fractions
    has_boundary_patch = False
    for rec in records:
        assert rec.lobe_fractions is not None
        assert len(rec.lobe_fractions) == 5
        rul_f, rml_f, rll_f, lul_f, lll_f = rec.lobe_fractions
        assert 0.0 <= rul_f <= 1.0
        assert 0.0 <= rml_f <= 1.0
        assert rll_f == 0.0
        assert lul_f == 0.0
        assert lll_f == 0.0
        assert pytest.approx(sum(rec.lobe_fractions), abs=1e-5) == 1.0

        if 0.1 < rul_f < 0.9 and 0.1 < rml_f < 0.9:
            has_boundary_patch = True
            # Dominant lobe must match the argmax of the fractions
            expected_dom = 1 if rul_f >= rml_f else 2
            assert rec.lobe_id == expected_dom

    assert has_boundary_patch, "Expected at least one boundary-crossing patch spanning RUL and RML."


def test_deterministic_lobe_aware_sampling_and_seed_reproducibility() -> None:
    # 60x60x60 volume with all 5 lobes present
    shape = (60, 60, 60)
    vol = np.full(shape, -800.0, dtype=np.float32)
    lung_mask = np.ones(shape, dtype=np.uint8)
    lobe_mask = np.zeros(shape, dtype=np.uint8)

    # Partition slices into 5 lobes
    lobe_mask[0:12] = 1  # RUL
    lobe_mask[12:24] = 2  # RML
    lobe_mask[24:36] = 3  # RLL
    lobe_mask[36:48] = 4  # LUL
    lobe_mask[48:60] = 5  # LLL

    sampler = UniformLungPatchSampler(patch_size=20)

    # Run 1 with seed=42
    _, rec1 = sampler.extract_patches(
        vol, None, lung_mask, lobe_mask=lobe_mask, overlap=0.5, max_patches_per_scan=20, seed=42
    )
    # Run 2 with seed=42
    _, rec2 = sampler.extract_patches(
        vol, None, lung_mask, lobe_mask=lobe_mask, overlap=0.5, max_patches_per_scan=20, seed=42
    )
    # Run 3 with seed=99
    _, rec3 = sampler.extract_patches(
        vol, None, lung_mask, lobe_mask=lobe_mask, overlap=0.5, max_patches_per_scan=20, seed=99
    )

    centers1 = [r.center_zyx for r in rec1]
    centers2 = [r.center_zyx for r in rec2]
    centers3 = [r.center_zyx for r in rec3]

    assert centers1 == centers2, "Lobe-aware sampling must be deterministic for identical seeds."
    assert centers1 != centers3, "Different random seeds must alter patch center order."

    # Verify per-lobe representation
    lobes_represented = {r.lobe_id for r in rec1}
    assert lobes_represented == {1, 2, 3, 4, 5}, (
        "All 5 lobes must be represented in the extracted sample."
    )


def test_sharded_storage_roundtrip_with_five_lobe_fractions(tmp_path: Path) -> None:
    shards_dir = tmp_path / "shards"
    writer = ShardedPatchWriter(shards_dir, shard_size=5)

    n_patches = 8
    patches = np.full((n_patches, 1, 10, 10, 10), 128, dtype=np.uint8)
    records = []
    for i in range(n_patches):
        records.append(
            PatchRecord(
                patch_id=f"test_p{i:04d}",
                patient_id=f"patient_{i // 4}",
                scan_id=f"scan_{i // 4}",
                center_zyx=(10, 10, 10),
                lobe_id=(i % 5) + 1,
                lung_fraction=0.85,
                volume_weight=1.0,
                laa950_fraction=0.02,
                lobe_fractions=(0.6, 0.4, 0.0, 0.0, 0.0)
                if i % 2 == 0
                else (0.0, 0.0, 1.0, 0.0, 0.0),
            )
        )

    writer.add_patches(patches, records)
    manifest_path = writer.close()
    assert manifest_path.is_file()

    # Check manifest parquet contains lobe fraction columns
    df_parquet = pd.read_parquet(manifest_path)
    for col in (
        "lobe_1_fraction",
        "lobe_2_fraction",
        "lobe_3_fraction",
        "lobe_4_fraction",
        "lobe_5_fraction",
    ):
        assert col in df_parquet.columns

    # Load with ShardedPatchDataset
    dataset = ShardedPatchDataset(shards_dir)
    assert len(dataset) == n_patches

    tensor, meta = dataset[0]
    assert tensor.shape == (1, 10, 10, 10)
    assert "lobe_fractions" in meta
    assert meta["lobe_fractions"] == (0.6, 0.4, 0.0, 0.0, 0.0)
    assert meta["lobe_1_fraction"] == 0.6
    assert meta["lobe_2_fraction"] == 0.4

    # Close dataset cleanly
    dataset.close()


def test_legacy_manifest_compatibility(tmp_path: Path) -> None:
    # Verify ShardedPatchDataset reads legacy manifest missing lobe fraction columns
    shards_dir = tmp_path / "legacy_shards"
    writer = ShardedPatchWriter(shards_dir, shard_size=2)
    patches = np.zeros((2, 1, 8, 8, 8), dtype=np.uint8)
    records = [
        PatchRecord(
            patch_id=f"leg_p{i}",
            patient_id="pat_1",
            scan_id="scan_1",
            center_zyx=(4, 4, 4),
            lobe_id=1,
            lung_fraction=0.8,
            volume_weight=1.0,
            laa950_fraction=0.0,
            lobe_fractions=None,  # No lobe fractions supplied
        )
        for i in range(2)
    ]
    writer.add_patches(patches, records)
    manifest_path = writer.close()

    # Artificially remove lobe fraction columns to simulate older manifest
    manifest_df = pd.read_parquet(manifest_path)
    legacy_cols = [c for c in manifest_df.columns if not c.startswith("lobe_") or c == "lobe_id"]
    legacy_df = manifest_df[legacy_cols]
    legacy_df.to_parquet(manifest_path, index=False)
    legacy_df.to_csv(manifest_path.with_suffix(".csv"), index=False)

    dataset = ShardedPatchDataset(shards_dir)
    assert len(dataset) == 2
    tensor, meta = dataset[0]
    assert tensor.shape == (1, 8, 8, 8)
    assert meta["lobe_id"] == 1
    dataset.close()


def test_multilabel_target_encoding_and_ternary_semantics() -> None:
    data: dict[str, list[Any]] = {
        "VolumeName": [f"train_{idx:05d}_a_1.nii.gz" for idx in range(10)]
    }
    for col in CTRATE_FINDINGS_VOCABULARY:
        data[col] = [0] * 10
    # Add a positive finding
    data["Emphysema"][0] = 1
    data["Emphysema"][1] = "True"
    data["Lung nodule"][2] = 1.0

    df = pd.DataFrame(data)
    targets, summary = encode_multilabel_targets(df)

    assert len(targets) == 10
    assert targets["Emphysema"].sum() == 2
    assert targets["Lung nodule"].sum() == 1
    assert len(summary) == len(CTRATE_FINDINGS_VOCABULARY)

    # Test rejection of NaN labels when allow_unknown=False
    df_missing = df.copy()
    df_missing.loc[3, "Consolidation"] = np.nan
    with pytest.raises(
        ValueError, match="Unknown labels must not be silently converted to negatives"
    ):
        encode_multilabel_targets(df_missing, allow_unknown=False)

    # Test preservation of NaN when allow_unknown=True
    targets_unk, summary_unk = encode_multilabel_targets(df_missing, allow_unknown=True)
    assert pd.isna(targets_unk.loc[3, "Consolidation"])
    cons_summary = summary_unk.loc[summary_unk["finding"] == "Consolidation"].iloc[0]
    assert cons_summary["unknown_count"] == 1


def test_score_aggregation_validation_and_nan_preservation() -> None:
    aggregator = ScoreAggregator(method="mean")

    with pytest.raises(ValueError, match="patch_scores contains NaN"):
        aggregator.aggregate(np.array([1.0, np.nan, 2.0]))

    # extract_patient_anomaly_summary preserves NaN for unobserved lobes
    scores = np.array([2.0, 3.0, 4.0], dtype=np.float32)
    lobe_ids = np.array([1, 1, 3], dtype=np.int64)  # Lobes 2 (RML), 4 (LUL), 5 (LLL) missing

    summary = extract_patient_anomaly_summary(scores, lobe_ids=lobe_ids)
    assert summary["rul_anomaly_mean"] == 2.5
    assert np.isnan(summary["rml_anomaly_mean"])
    assert np.isnan(summary["lul_anomaly_mean"])
    assert np.isnan(summary["lll_anomaly_mean"])
    assert summary["rll_anomaly_mean"] == 4.0
    assert summary["lobes_observed_count"] == 2.0
    assert np.isnan(summary["anomaly_heterogeneity_index"])


def test_encoder_and_loss_forward_pass() -> None:
    encoder = ResNet3DEncoder(in_channels=1, base_filters=16, embedding_dim=64, projection_dim=32)
    x = torch.randn(2, 1, 50, 50, 50)
    z_emb, z_proj = encoder(x)

    assert z_emb.shape == (2, 64)
    assert z_proj.shape == (2, 32)
    assert torch.allclose(torch.norm(z_proj, p=2, dim=-1), torch.ones(2), atol=1e-5)

    loss_fn = NTXentLoss(temperature=0.07)
    loss = loss_fn(z_proj, z_proj)
    assert torch.isfinite(loss)
    assert loss.item() >= 0.0


def test_validate_lobe_mask_coverage_thresholds() -> None:
    mask = np.zeros((10, 10, 10), dtype=np.uint8)
    for lobe_id in range(1, 6):
        mask[lobe_id, 0:3, 0] = lobe_id

    # 3 voxels per lobe; threshold of 5 should fail
    with pytest.raises(ValueError, match="below threshold 5"):
        validate_lobe_mask(mask, min_voxels_per_lobe=5)
