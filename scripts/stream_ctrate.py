
"""
Resumable CT-RATE streaming and patch-shard preparation.

Requires approved CT-RATE access and metadata CSVs.

Stores patch shards, manifests, configuration, and logs.
Raw downloaded volumes are deleted by CTRATEStreamer.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import traceback
from pathlib import Path

import pandas as pd

from copd_anomaly.data.ctrate_streamer import (
    CTRATEStreamer,
    create_tiered_splits,
)
from copd_anomaly.patches.dataset import ShardedPatchWriter
from copd_anomaly.utils.helpers import get_logger

logger = get_logger("stream_ctrate")


def _attach_stream_file_log(log_path: Path) -> None:
    """Attach a file handler without duplicating existing handlers."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    resolved_path = str(log_path.resolve())

    if any(
        isinstance(handler, logging.FileHandler)
        and handler.baseFilename == resolved_path
        for handler in logger.handlers
    ):
        return

    handler = logging.FileHandler(
        log_path,
        encoding="utf-8",
    )
    handler.setFormatter(
        logging.Formatter(
            fmt="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )
    logger.addHandler(handler)


def _load_resume_writer(
    output_dir: Path,
    shard_size: int,
    resume: bool,
) -> tuple[ShardedPatchWriter, set[str]]:
    """Load existing manifest and shard state safely when resuming."""
    manifest_path = output_dir / "patch_manifest.parquet"
    csv_path = output_dir / "patch_manifest.csv"

    existing_manifest = (
        manifest_path
        if manifest_path.is_file()
        else csv_path if csv_path.is_file() else None
    )

    existing_shards = list(output_dir.glob("shard_*.npy"))

    if existing_manifest is None and existing_shards:
        raise FileNotFoundError(
            f"Found shard files in {output_dir} without a manifest. "
            "Restore the manifest or choose a fresh directory."
        )

    if existing_manifest is not None and not resume:
        raise FileExistsError(
            f"Existing patch manifest found at {existing_manifest}; "
            "use --resume or choose a fresh output directory."
        )

    writer = ShardedPatchWriter(
        output_dir=output_dir,
        shard_size=shard_size,
    )

    completed_scans: set[str] = set()

    if existing_manifest is not None:
        existing = (
            pd.read_parquet(manifest_path)
            if manifest_path.is_file()
            else pd.read_csv(csv_path)
        )

        if existing.empty and existing_shards:
            raise RuntimeError(
                f"Shard files exist under {output_dir}, but the manifest "
                "is empty. Inspect the files before resuming."
            )

        if not existing.empty:
            required = {
                "scan_id",
                "shard_name",
                "index_in_shard",
            }
            missing = required - set(existing.columns)

            if missing:
                raise ValueError(
                    "Existing patch manifest is missing required columns: "
                    f"{sorted(missing)}"
                )

            manifest_shards = set(
                existing["shard_name"].astype(str).unique()
            )

            orphan_shards = {
                path.name
                for path in existing_shards
                if path.name not in manifest_shards
            }

            if orphan_shards:
                raise RuntimeError(
                    f"Unreferenced shard files found under {output_dir}: "
                    f"{sorted(orphan_shards)[:10]}. "
                    "Inspect or rebuild this split."
                )

            missing_shards = [
                name
                for name in manifest_shards
                if not (output_dir / name).is_file()
            ]

            if missing_shards:
                raise FileNotFoundError(
                    f"Manifest references missing shard files: "
                    f"{missing_shards[:5]}"
                )

            writer.all_manifest_records = existing.to_dict(
                orient="records"
            )

            completed_scans = set(
                existing["scan_id"].astype(str).unique()
            )

        shard_indices = [
            int(path.stem.split("_")[-1])
            for path in output_dir.glob("shard_*.npy")
            if path.stem.split("_")[-1].isdigit()
        ]

        writer.current_shard_idx = max(shard_indices, default=-1) + 1

        logger.info(
            "Resuming %s with %d existing patches across %d shards.",
            output_dir,
            len(writer.all_manifest_records),
            writer.current_shard_idx,
        )

    return writer, completed_scans


def _append_log(
    log_path: Path,
    record: dict[str, object],
) -> None:
    """Append one scan status record to the CSV log."""
    log_path.parent.mkdir(parents=True, exist_ok=True)

    frame = pd.DataFrame([record])
    frame.to_csv(
        log_path,
        mode="a",
        header=not log_path.exists(),
        index=False,
    )


def stream_ctrate(
    train_metadata_path: Path,
    valid_metadata_path: Path,
    output_dir: Path,
    tier: str = "lean",
    repo_id: str = "ibrahimhamamci/CT-RATE",
    patch_size: int = 50,
    max_patches_per_scan: int = 100,
    shard_size: int = 1000,
    seed: int = 42,
    temp_dir: Path = Path("data/interim/ctrate_temp"),
    max_volumes_per_split: int | None = None,
    resume: bool = True,
    use_lobe_segmentation: bool = False,
) -> dict[str, int]:
    """Stream selected CT-RATE scans into resumable patch shards."""

    if tier not in {"lean", "medium", "full"}:
        raise ValueError(
            f"Unsupported tier {tier!r}; choose lean, medium, or full."
        )

    if patch_size < 8:
        raise ValueError(
            f"patch_size must be >= 8 voxels, got {patch_size}."
        )

    if max_patches_per_scan < 1 or shard_size < 1:
        raise ValueError(
            "max_patches_per_scan and shard_size must both be >= 1."
        )

    if (
        max_volumes_per_split is not None
        and max_volumes_per_split < 1
    ):
        raise ValueError(
            "max_volumes_per_split must be >= 1 when supplied."
        )

    if not (
        os.environ.get("HF_TOKEN")
        or os.environ.get("HF_READ")
    ):
        raise OSError(
            "CT-RATE access token not found. Set HF_TOKEN "
            "(recommended) or HF_READ in your environment. "
            "Never paste the token into source code or commit it."
        )

    for path in (
        train_metadata_path,
        valid_metadata_path,
    ):
        if not path.is_file():
            raise FileNotFoundError(
                f"CT-RATE metadata CSV not found: {path}"
            )

    train_metadata = pd.read_csv(train_metadata_path)
    valid_metadata = pd.read_csv(valid_metadata_path)

    for name, frame in (
        ("train", train_metadata),
        ("valid", valid_metadata),
    ):
        if "VolumeName" not in frame.columns:
            raise ValueError(
                f"{name} metadata must contain a 'VolumeName' column."
            )

        if frame.empty:
            raise ValueError(
                f"{name} metadata is empty."
            )

    splits = create_tiered_splits(
        train_metadata,
        valid_metadata,
        tier=tier,
        seed=seed,
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    _attach_stream_file_log(
        output_dir / "streaming.log"
    )

    split_summary: dict[str, int] = {}
    scan_status_summary: dict[str, dict[str, int]] = {}
    failed_volumes: list[dict[str, str]] = []

    streamer = CTRATEStreamer(
        repo_id=repo_id,
        temp_dir=temp_dir,
        patch_size=patch_size,
        max_patches_per_scan=max_patches_per_scan,
        use_lobe_segmentation=use_lobe_segmentation,
    )

    # Increment preprocessing_version whenever the volume interpretation,
    # geometry handling, validity mask, or patch-generation logic changes.
    config = {
        "repo_id": repo_id,
        "tier": tier,
        "seed": seed,
        "patch_size": patch_size,
        "max_patches_per_scan": max_patches_per_scan,
        "shard_size": shard_size,
        "max_volumes_per_split": max_volumes_per_split,
        "use_lobe_segmentation": use_lobe_segmentation,
        "source_variant": "train_fixed/valid_fixed",
        "preprocessing_version": 2,
        "source_train_metadata": str(train_metadata_path),
        "source_valid_metadata": str(valid_metadata_path),
        "note": (
            "CT-RATE report labels are proxy labels; "
            "this script does not establish clinical normality."
        ),
    }

    config_path = output_dir / "stream_config.json"

    if config_path.is_file():
        if not resume:
            raise FileExistsError(
                f"Existing stream config found at {config_path}; "
                "use --resume or choose a fresh output directory."
            )

        previous_config = json.loads(
            config_path.read_text(encoding="utf-8")
        )

        if previous_config != config:
            raise ValueError(
                "Resume configuration differs from the existing "
                "stream_config.json. Use a fresh output directory "
                "when changing the preprocessing version, tier, seed, "
                "repository, or extraction settings."
            )
    else:
        config_path.write_text(
            json.dumps(config, indent=2),
            encoding="utf-8",
        )

    for split_name, split_frame in splits.items():
        split_dir = output_dir / split_name
        split_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        selected_path = split_dir / "selected_volumes.csv"

        if selected_path.is_file():
            previous_selection = pd.read_csv(selected_path)
            current_selection = split_frame.reset_index(drop=True)

            selection_columns = [
                "VolumeName",
                "patient_id",
                "split",
            ]

            if (
                not set(selection_columns).issubset(
                    previous_selection.columns
                )
                or not previous_selection[selection_columns]
                .astype(str)
                .equals(
                    current_selection[selection_columns].astype(str)
                )
            ):
                raise ValueError(
                    f"Selected cohort for {split_name} differs from "
                    "the saved selection. Use a fresh output directory."
                )
        else:
            split_frame.to_csv(
                selected_path,
                index=False,
            )

        (split_dir / "selected_patient_ids.txt").write_text(
            "\n".join(
                sorted(
                    split_frame["patient_id"].astype(str).unique()
                )
            ) + "\n",
            encoding="utf-8",
        )

        writer, completed_scans = _load_resume_writer(
            split_dir,
            shard_size,
            resume,
        )

        log_path = split_dir / "stream_log.csv"

        if log_path.is_file():
            try:
                prior_log = pd.read_csv(log_path)
            except (
                pd.errors.ParserError,
                UnicodeDecodeError,
            ) as exc:
                raise RuntimeError(
                    f"Streaming log is corrupt or incomplete: {log_path}. "
                    "Back it up and repair/remove the incomplete final row "
                    "before resuming."
                ) from exc
        else:
            prior_log = pd.DataFrame()

        completed_without_patches: set[str] = set()

        if (
            not prior_log.empty
            and {"scan_id", "status"}.issubset(prior_log.columns)
        ):
            completed_without_patches = set(
                prior_log.loc[
                    prior_log["status"] == "no_patches",
                    "scan_id",
                ].astype(str)
            )

        volumes = split_frame.to_dict(
            orient="records"
        )

        # Optional smoke selection: choose the smallest scans by metadata
        # dimensions to limit download and processing costs.
        if max_volumes_per_split is not None:
            required_dimensions = [
                "Rows",
                "Columns",
                "NumberofSlices",
            ]

            missing = [
                col
                for col in required_dimensions
                if col not in split_frame.columns
            ]

            if missing:
                raise ValueError(
                    "Metadata missing dimensions required for safe "
                    f"smoke selection: {missing}"
                )

            estimated_voxels = (
                pd.to_numeric(
                    split_frame["Rows"],
                    errors="coerce",
                )
                * pd.to_numeric(
                    split_frame["Columns"],
                    errors="coerce",
                )
                * pd.to_numeric(
                    split_frame["NumberofSlices"],
                    errors="coerce",
                )
            )

            if (
                estimated_voxels.isna().any()
                or (estimated_voxels <= 0).any()
            ):
                raise ValueError(
                    "Invalid scan dimensions; cannot safely select "
                    "smoke scans."
                )

            smoke_frame = (
                split_frame.assign(
                    _estimated_voxels=estimated_voxels
                )
                .sort_values(
                    "_estimated_voxels",
                    kind="stable",
                )
            )

            volumes = (
                smoke_frame.head(max_volumes_per_split)
                .drop(columns="_estimated_voxels")
                .to_dict(orient="records")
            )

            logger.info(
                "Smoke selection for %s: %s",
                split_name,
                [row["VolumeName"] for row in volumes],
            )

        for row in volumes:
            volume_name = str(row["VolumeName"])
            scan_id = Path(volume_name).name.replace(
                ".nii.gz",
                "",
            )
            patient_id = str(row["patient_id"])

            if (
                scan_id in completed_scans
                or scan_id in completed_without_patches
            ):
                logger.info(
                    "Skipping completed volume %s (resume).",
                    volume_name,
                )
                continue

            try:
                count = streamer.stream_and_process_scan(
                    volume_name=volume_name,
                    patient_id=patient_id,
                    writer=writer,
                )

                if count > 0:
                    completed_scans.add(scan_id)
                    status = "success"
                else:
                    status = "no_patches"

                _append_log(
                    log_path,
                    {
                        "scan_id": scan_id,
                        "patient_id": patient_id,
                        "volume_name": volume_name,
                        "status": status,
                        "patch_count": count,
                        "error": "",
                    },
                )

                logger.info(
                    "%s: status=%s patches=%d",
                    volume_name,
                    status,
                    count,
                )

            except Exception as exc:
                _append_log(
                    log_path,
                    {
                        "scan_id": scan_id,
                        "patient_id": patient_id,
                        "volume_name": volume_name,
                        "status": "failed",
                        "patch_count": 0,
                        "error": (
                            f"exception={type(exc).__name__}; "
                            f"message={exc}\n"
                            f"{traceback.format_exc()}"
                        ),
                    },
                )

                logger.exception(
                    "Failed volume %s; continuing to next selected volume.",
                    volume_name,
                )

        # Flush remaining patches and persist the manifest.
        writer.close()

        manifest_path = split_dir / "patch_manifest.parquet"

        if manifest_path.is_file():
            manifest_frame = pd.read_parquet(manifest_path)
            split_summary[split_name] = len(manifest_frame)
        else:
            split_summary[split_name] = 0

        if log_path.is_file():
            final_log = pd.read_csv(log_path)

            if "status" in final_log.columns:
                scan_status_summary[split_name] = {
                    str(status): int(count)
                    for status, count in (
                        final_log["status"]
                        .value_counts(dropna=False)
                        .items()
                    )
                }

            if {
                "volume_name",
                "status",
                "error",
            }.issubset(final_log.columns):
                failed_rows = final_log[
                    final_log["status"] == "failed"
                ]

                failed_volumes.extend(
                    [
                        {
                            "split": split_name,
                            "volume_name": str(row["volume_name"]),
                            "error": str(row["error"]),
                        }
                        for _, row in failed_rows.iterrows()
                    ]
                )

        logger.info(
            "Split %s complete: %d patch records.",
            split_name,
            split_summary[split_name],
        )

    no_training_patches = split_summary.get("train", 0) == 0

    if no_training_patches:
        logger.error(
            "No training patches were produced; "
            "writing diagnostics before returning failure."
        )

    summary_path = output_dir / "patch_counts.json"
    summary_tmp = summary_path.with_name(
        f".{summary_path.name}.tmp"
    )

    try:
        summary_tmp.write_text(
            json.dumps(split_summary, indent=2),
            encoding="utf-8",
        )

        json.loads(
            summary_tmp.read_text(encoding="utf-8")
        )

        os.replace(
            summary_tmp,
            summary_path,
        )
    finally:
        summary_tmp.unlink(missing_ok=True)

    run_summary = {
        "patch_counts": split_summary,
        "scan_status_counts": scan_status_summary,
        "failed_volume_count": len(failed_volumes),
        "failed_volumes": failed_volumes,
        "note": (
            "Review failed_volumes and stream_log.csv before training. "
            "A nonzero training patch count does not mean every scan succeeded."
        ),
    }

    run_summary_path = output_dir / "stream_summary.json"
    run_summary_tmp = run_summary_path.with_name(
        f".{run_summary_path.name}.tmp"
    )

    try:
        run_summary_tmp.write_text(
            json.dumps(run_summary, indent=2),
            encoding="utf-8",
        )

        json.loads(
            run_summary_tmp.read_text(encoding="utf-8")
        )

        os.replace(
            run_summary_tmp,
            run_summary_path,
        )
    finally:
        run_summary_tmp.unlink(missing_ok=True)

    if failed_volumes:
        logger.warning(
            "%d CT-RATE volume(s) failed. Inspect %s and each split's "
            "stream_log.csv.",
            len(failed_volumes),
            run_summary_path,
        )

    logger.info(
        "Streaming diagnostics saved to %s",
        run_summary_path,
    )

    if no_training_patches:
        raise RuntimeError(
            f"No training patches were produced. Inspect {run_summary_path} "
            "and train/stream_log.csv; check access, remote file names, "
            "segmentation output, and patch sampler thresholds."
        )

    return split_summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stream CT-RATE volumes into resumable patch shards."
    )

    parser.add_argument(
        "--train-metadata",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--valid-metadata",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/processed/ctrate_shards"),
    )
    parser.add_argument(
        "--tier",
        choices=["lean", "medium", "full"],
        default="lean",
    )
    parser.add_argument(
        "--repo-id",
        default="ibrahimhamamci/CT-RATE",
    )
    parser.add_argument(
        "--patch-size",
        type=int,
        default=50,
    )
    parser.add_argument(
        "--max-patches-per-scan",
        type=int,
        default=100,
    )
    parser.add_argument(
        "--shard-size",
        type=int,
        default=1000,
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )
    parser.add_argument(
        "--temp-dir",
        type=Path,
        default=Path("data/interim/ctrate_temp"),
    )
    parser.add_argument(
        "--max-volumes-per-split",
        type=int,
        default=None,
        help="Optional capped real-data smoke run.",
    )
    parser.add_argument(
        "--segment-lobes",
        action="store_true",
        help=(
            "Use TotalSegmentator five-lobe masks "
            "(requires the segmentation extra)."
        ),
    )
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
    )

    args = parser.parse_args()

    try:
        summary = stream_ctrate(
            train_metadata_path=args.train_metadata,
            valid_metadata_path=args.valid_metadata,
            output_dir=args.output_dir,
            tier=args.tier,
            repo_id=args.repo_id,
            patch_size=args.patch_size,
            max_patches_per_scan=args.max_patches_per_scan,
            shard_size=args.shard_size,
            seed=args.seed,
            temp_dir=args.temp_dir,
            max_volumes_per_split=args.max_volumes_per_split,
            resume=args.resume,
            use_lobe_segmentation=args.segment_lobes,
        )

    except Exception:
        logger.exception(
            "CT-RATE streaming terminated with an error."
        )
        raise

    logger.info(
        "Patch extraction summary: %s",
        summary,
    )


if __name__ == "__main__":
    main()
