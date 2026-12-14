"""Unit tests for CT-RATE split integrity and streaming preflight safety."""
from pathlib import Path

import nibabel as nib
import numpy as np
from copd_anomaly.data.ctrate_streamer import load_ctrate_hu
from __future__ import annotations

import pandas as pd
import pytest

from copd_anomaly.data.ctrate_streamer import (
    create_tiered_splits,
    extract_patient_id,
    verify_split_leakage,
)
from scripts.stream_ctrate import _load_resume_writer, stream_ctrate


def test_extract_patient_id_uses_split_prefix() -> None:
    assert extract_patient_id("train_10001_a_1.nii.gz") == "train_10001"
    assert extract_patient_id("valid_20001_a_1.nii.gz") == "valid_20001"


def test_create_tiered_splits_is_patient_disjoint() -> None:
    train = pd.DataFrame({"VolumeName": [f"train_{idx:05d}_a_1.nii.gz" for idx in range(130)]})
    valid = pd.DataFrame({"VolumeName": [f"valid_{idx:05d}_a_1.nii.gz" for idx in range(130, 200)]})
    splits = create_tiered_splits(train, valid, tier="lean", seed=42)
    patients = {name: set(frame["patient_id"].astype(str)) for name, frame in splits.items()}
    assert len(splits["train"]) == 100
    assert len(splits["val"]) == 30
    assert len(splits["test"]) == 70
    assert patients["train"].isdisjoint(patients["val"])
    assert patients["train"].isdisjoint(patients["test"])
    assert patients["val"].isdisjoint(patients["test"])


def test_split_leakage_is_rejected() -> None:
    with pytest.raises(AssertionError, match="Patient leakage detected"):
        verify_split_leakage({"patient_a"}, {"patient_a"}, {"patient_b"})


def test_streaming_requires_token_before_file_or_network_access(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HF_TOKEN", "")
    monkeypatch.setenv("HF_READ", "")
    with pytest.raises(EnvironmentError, match="CT-RATE access token not found"):
        stream_ctrate(
            train_metadata_path=tmp_path / "missing_train.csv",
            valid_metadata_path=tmp_path / "missing_valid.csv",
            output_dir=tmp_path / "out",
        )
    assert not (tmp_path / "out").exists()


def test_invalid_tier_fails_closed() -> None:
    train = pd.DataFrame({"VolumeName": ["train_10001_a_1.nii.gz"]})
    valid = pd.DataFrame({"VolumeName": ["valid_20001_a_1.nii.gz"]})
    with pytest.raises(ValueError, match="Unknown CT-RATE tier"):
        create_tiered_splits(train, valid, tier="typo")


def test_resume_refuses_orphan_shards(tmp_path) -> None:
    split_dir = tmp_path / "train"
    split_dir.mkdir()
    (split_dir / "shard_0000.npy").write_bytes(b"interrupted write")
    with pytest.raises(FileNotFoundError, match="without a manifest"):
        _load_resume_writer(split_dir, shard_size=10, resume=True)


def test_streaming_rejects_invalid_patch_size_before_network_access(tmp_path) -> None:
    with pytest.raises(ValueError, match="patch_size must be"):
        stream_ctrate(
            train_metadata_path=tmp_path / "missing_train.csv",
            valid_metadata_path=tmp_path / "missing_valid.csv",
            output_dir=tmp_path / "out",
            patch_size=1,
        )
def test_load_ctrate_hu_preserves_fixed_hu_and_padding(
    tmp_path: Path,
) -> None:
    raw = np.full((8, 8, 8), 1000, dtype=np.int16)
    raw[0, 0, 0] = -8192
    raw[1, 1, 1] = 2000
    raw[2, 2, 2] = 0

    image_path = tmp_path / "synthetic.nii.gz"
    nib.save(nib.Nifti1Image(raw, np.eye(4)), image_path)

    _, hu, valid = load_ctrate_hu(image_path)

    assert hu.shape == raw.shape
    assert valid.shape == raw.shape

    # Only the observed -8192 sentinel is treated as invalid.
    assert not valid[0, 0, 0]
    assert hu[0, 0, 0] == pytest.approx(-1024.0)

    # Fixed-volume HU values must not receive CSV intercept scaling.
    assert valid[1, 1, 1]
    assert hu[1, 1, 1] == pytest.approx(2000.0)

    assert valid[3, 3, 3]
    assert hu[3, 3, 3] == pytest.approx(1000.0)

    # Zero is preserved as a valid voxel.
    assert valid[2, 2, 2]
    assert hu[2, 2, 2] == pytest.approx(0.0)
