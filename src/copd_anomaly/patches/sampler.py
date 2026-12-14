"""
3D Patch Sampler for thoracic CT volumes.

Extracts fixed-size 3D volumetric patches from inspiratory
(and optionally co-registered expiratory) scans.

Patches are restricted to segmented lung parenchyma and
filtered using a voxel validity mask.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from copd_anomaly.interfaces import PatchRecord, PatchSampler
from copd_anomaly.utils.helpers import get_logger

logger = get_logger("patch_sampler")


def window_and_to_uint8(
    volume_hu: np.ndarray,
    window_hu: tuple[float, float] = (-1024.0, 0.0),
) -> np.ndarray:
    """Window HU values and scale them to uint8."""
    min_hu, max_hu = window_hu

    if not np.isfinite(min_hu) or not np.isfinite(max_hu):
        raise ValueError("Window bounds must be finite.")

    if min_hu >= max_hu:
        raise ValueError("Minimum HU must be smaller than maximum HU.")

    clipped = np.clip(volume_hu, min_hu, max_hu)
    normalized = (clipped - min_hu) / (max_hu - min_hu) * 255.0

    return np.round(normalized).astype(np.uint8)


def uint8_to_float32(volume_uint8: np.ndarray) -> np.ndarray:
    """Scale uint8 [0, 255] to float32 [0, 1]."""
    return volume_uint8.astype(np.float32) / 255.0


class UniformLungPatchSampler(PatchSampler):
    """Extract fixed-size patches from lung parenchyma."""

    def __init__(
        self,
        patch_size: int = 50,
        min_lung_fraction: float = 0.70,
        window_hu: tuple[float, float] = (-1024.0, 0.0),
        min_valid_fraction: float = 1.0,
    ) -> None:
        if patch_size <= 0:
            raise ValueError("patch_size must be positive.")

        if not 0.0 <= min_lung_fraction <= 1.0:
            raise ValueError("min_lung_fraction must be between 0 and 1.")

        if not 0.0 <= min_valid_fraction <= 1.0:
            raise ValueError("min_valid_fraction must be between 0 and 1.")

        self.patch_size = patch_size
        self.min_lung_fraction = min_lung_fraction
        self.window_hu = window_hu
        self.min_valid_fraction = min_valid_fraction

    def extract_patches(
        self,
        volume_insp: np.ndarray,
        volume_exp: np.ndarray | None,
        lung_mask: np.ndarray,
        lobe_mask: np.ndarray | None = None,
        valid_mask: np.ndarray | None = None,
        patch_size: int | None = None,
        overlap: float = 0.2,
        min_lung_fraction: float | None = None,
        max_patches_per_scan: int = 100,
        patient_id: str = "unknown",
        scan_id: str = "unknown",
        seed: int = 42,
    ) -> tuple[np.ndarray, list[PatchRecord]]:
        """Extract valid lung patches and their metadata with deterministic lobe-aware sampling."""
        # Explicit patch_size check: patch_size=0 must not silently fall back to default
        ps = self.patch_size if patch_size is None else patch_size
        mlf = min_lung_fraction if min_lung_fraction is not None else self.min_lung_fraction

        if ps <= 0 or ps % 2 != 0:
            raise ValueError("patch_size must be a positive even integer.")

        if not 0.0 <= overlap < 1.0:
            raise ValueError("overlap must be in the range [0, 1).")

        if not 0.0 <= mlf <= 1.0:
            raise ValueError("min_lung_fraction must be between 0 and 1.")

        if not 0.0 <= self.min_valid_fraction <= 1.0:
            raise ValueError("min_valid_fraction must be between 0 and 1.")

        if max_patches_per_scan < 0:
            raise ValueError("max_patches_per_scan cannot be negative.")

        if volume_insp.ndim != 3:
            raise ValueError("Inspiratory volume must be 3D.")

        if lung_mask.shape != volume_insp.shape:
            raise ValueError("Lung mask and CT volume shapes do not match.")

        if lobe_mask is not None:
            if lobe_mask.shape != volume_insp.shape:
                raise ValueError("Lobe mask and CT volume shapes do not match.")
            if not np.isfinite(lobe_mask).all():
                raise ValueError("Lobe mask contains non-finite values.")
            if not np.equal(lobe_mask, np.round(lobe_mask)).all():
                raise ValueError("Lobe mask contains non-integer label values.")
            unique_lobes = set(np.unique(lobe_mask).astype(int))
            if not unique_lobes.issubset({0, 1, 2, 3, 4, 5}):
                raise ValueError(
                    f"Lobe mask contains invalid lobe labels: {sorted(unique_lobes)}; "
                    "expected labels in {0, 1, 2, 3, 4, 5}."
                )

        if volume_exp is not None and volume_exp.shape != volume_insp.shape:
            raise ValueError("Expiratory and inspiratory volume shapes do not match.")

        if valid_mask is None:
            valid_mask = np.ones(volume_insp.shape, dtype=bool)
        elif valid_mask.shape != volume_insp.shape:
            raise ValueError("Validity mask and CT volume shapes do not match.")
        else:
            valid_mask = valid_mask.astype(bool, copy=False)

        if not np.isfinite(volume_insp).all():
            raise ValueError("Inspiratory volume contains non-finite values.")

        if volume_exp is not None and not np.isfinite(volume_exp).all():
            raise ValueError("Expiratory volume contains non-finite values.")

        if not np.any(valid_mask):
            raise ValueError("Volume contains no valid voxels.")

        z_dim, y_dim, x_dim = volume_insp.shape

        if min(z_dim, y_dim, x_dim) < ps:
            logger.warning(
                "%s: volume dimensions are smaller than patch size %d.",
                scan_id,
                ps,
            )
            return np.zeros((0, 1 if volume_exp is None else 2, ps, ps, ps), dtype=np.uint8), []

        if max_patches_per_scan == 0:
            return np.zeros((0, 1 if volume_exp is None else 2, ps, ps, ps), dtype=np.uint8), []

        uint8_insp = window_and_to_uint8(volume_insp, self.window_hu)

        uint8_exp = (
            window_and_to_uint8(volume_exp, self.window_hu) if volume_exp is not None else None
        )

        channels = 2 if uint8_exp is not None else 1

        stride = max(1, int(ps * (1.0 - overlap)))
        half_p = ps // 2

        z_centers = range(half_p, z_dim - half_p + 1, stride)
        y_centers = range(half_p, y_dim - half_p + 1, stride)
        x_centers = range(half_p, x_dim - half_p + 1, stride)

        # Pre-screen grid candidate centers on lung mask
        grid_candidates = []
        for z in z_centers:
            for y in y_centers:
                for x in x_centers:
                    if lung_mask[z, y, x] == 0:
                        continue
                    grid_candidates.append((z, y, x))

        total_patch_voxels = ps**3
        rng = np.random.RandomState(seed)

        # Evaluate candidate eligibility and compute lobe composition
        eligible_candidates: list[dict[str, Any]] = []
        for z, y, x in grid_candidates:
            z_start, z_end = z - half_p, z + half_p
            y_start, y_end = y - half_p, y + half_p
            x_start, x_end = x - half_p, x + half_p

            slices = (
                slice(z_start, z_end),
                slice(y_start, y_end),
                slice(x_start, x_end),
            )

            sub_mask = lung_mask[slices] > 0
            sub_valid = valid_mask[slices]

            valid_fraction = float(np.mean(sub_valid))
            if valid_fraction < self.min_valid_fraction:
                continue

            valid_lung = sub_mask & sub_valid
            lung_voxels = int(np.count_nonzero(valid_lung))
            lung_frac = lung_voxels / float(total_patch_voxels)

            if lung_frac < mlf or lung_voxels == 0:
                continue

            dominant_lobe: int | None = None
            lobe_fractions: tuple[float, float, float, float, float] | None = None
            if lobe_mask is not None:
                sub_lobe = lobe_mask[slices]
                valid_lobe = sub_lobe[valid_lung]
                valid_lobe_assigned = valid_lobe[valid_lobe > 0]

                if valid_lobe_assigned.size > 0:
                    counts = np.bincount(valid_lobe_assigned.astype(np.int64))
                    dominant_lobe = int(np.argmax(counts))

                # Exact 5-lobe composition: (RUL, RML, RLL, LUL, LLL) -> labels 1..5
                fractions = [
                    float(np.count_nonzero(valid_lung & (sub_lobe == lobe_id))) / float(lung_voxels)
                    for lobe_id in (1, 2, 3, 4, 5)
                ]
                lobe_fractions = (
                    fractions[0],
                    fractions[1],
                    fractions[2],
                    fractions[3],
                    fractions[4],
                )

            eligible_candidates.append(
                {
                    "center": (z, y, x),
                    "slices": slices,
                    "lung_frac": lung_frac,
                    "lung_voxels": lung_voxels,
                    "valid_lung": valid_lung,
                    "dominant_lobe": dominant_lobe,
                    "lobe_fractions": lobe_fractions,
                }
            )

        # Deterministic lobe-aware candidate selection
        if lobe_mask is not None and any(
            c["dominant_lobe"] in (1, 2, 3, 4, 5) for c in eligible_candidates
        ):
            lobe_candidates: dict[int, list[dict[str, Any]]] = {
                lobe_id: [] for lobe_id in (1, 2, 3, 4, 5)
            }
            unassigned_candidates: list[dict[str, Any]] = []
            for cand in eligible_candidates:
                dom = cand["dominant_lobe"]
                if dom in (1, 2, 3, 4, 5):
                    lobe_candidates[dom].append(cand)
                else:
                    unassigned_candidates.append(cand)

            for lobe_id in (1, 2, 3, 4, 5):
                if lobe_candidates[lobe_id]:
                    perm = rng.permutation(len(lobe_candidates[lobe_id]))
                    lobe_candidates[lobe_id] = [lobe_candidates[lobe_id][i] for i in perm]
            if unassigned_candidates:
                perm = rng.permutation(len(unassigned_candidates))
                unassigned_candidates = [unassigned_candidates[i] for i in perm]

            active_lobes = [
                lobe_id for lobe_id in (1, 2, 3, 4, 5) if len(lobe_candidates[lobe_id]) > 0
            ]
            absent_lobes = [
                lobe_id for lobe_id in (1, 2, 3, 4, 5) if len(lobe_candidates[lobe_id]) == 0
            ]
            if absent_lobes:
                logger.warning(
                    "%s: lobes %s have no eligible candidate patches.",
                    scan_id,
                    absent_lobes,
                )

            # Round-robin allocation among active lobes
            selected_items: list[dict[str, Any]] = []
            seen_centers: set[tuple[int, int, int]] = set()
            idx_by_lobe = dict.fromkeys(active_lobes, 0)

            while len(selected_items) < max_patches_per_scan:
                progress = False
                for lobe_id in active_lobes:
                    if len(selected_items) >= max_patches_per_scan:
                        break
                    if idx_by_lobe[lobe_id] < len(lobe_candidates[lobe_id]):
                        cand = lobe_candidates[lobe_id][idx_by_lobe[lobe_id]]
                        idx_by_lobe[lobe_id] += 1
                        if cand["center"] not in seen_centers:
                            seen_centers.add(cand["center"])
                            selected_items.append(cand)
                            progress = True
                if not progress:
                    # If all active lobes exhausted their candidates, use unassigned candidates
                    for cand in unassigned_candidates:
                        if len(selected_items) >= max_patches_per_scan:
                            break
                        if cand["center"] not in seen_centers:
                            seen_centers.add(cand["center"])
                            selected_items.append(cand)
                    break
        else:
            # Fallback: whole-lung sampling when no lobe mask is supplied or no lobe labels
            if eligible_candidates:
                perm = rng.permutation(len(eligible_candidates))
                selected_items = [eligible_candidates[i] for i in perm][:max_patches_per_scan]
            else:
                selected_items = []

        extracted_patches: list[np.ndarray] = []
        records: list[PatchRecord] = []
        per_lobe_counts = dict.fromkeys((1, 2, 3, 4, 5), 0)

        for cand in selected_items:
            z, y, x = cand["center"]
            slices = cand["slices"]
            lung_frac = cand["lung_frac"]
            lung_voxels = cand["lung_voxels"]
            valid_lung = cand["valid_lung"]
            dominant_lobe = cand["dominant_lobe"]
            lobe_fractions = cand["lobe_fractions"]

            sub_hu = volume_insp[slices]
            laa950_count = int(np.count_nonzero(valid_lung & (sub_hu <= -950.0)))
            laa950_frac = laa950_count / float(lung_voxels)

            patch_insp = uint8_insp[slices]
            if uint8_exp is not None:
                patch_exp = uint8_exp[slices]
                patch_tensor = np.stack(
                    [patch_insp, patch_exp],
                    axis=0,
                )
            else:
                patch_tensor = patch_insp[np.newaxis, ...]

            if dominant_lobe in per_lobe_counts:
                per_lobe_counts[dominant_lobe] += 1

            patch_idx = len(records)
            rec = PatchRecord(
                patch_id=f"{scan_id}_p{patch_idx:04d}",
                patient_id=patient_id,
                scan_id=scan_id,
                center_zyx=(int(z), int(y), int(x)),
                lobe_id=dominant_lobe,
                lung_fraction=float(lung_frac),
                volume_weight=1.0,
                laa950_fraction=float(laa950_frac),
                lobe_fractions=lobe_fractions,
            )

            extracted_patches.append(patch_tensor)
            records.append(rec)

        if not extracted_patches:
            logger.warning(
                "%s: no patches passed lung and validity thresholds.",
                scan_id,
            )
            return np.zeros(
                (0, channels, ps, ps, ps),
                dtype=np.uint8,
            ), []

        patches_array = np.stack(extracted_patches, axis=0)

        logger.info(
            "Extracted %d valid patches for %s (shape: %s, per-lobe counts: %s)",
            len(records),
            scan_id,
            patches_array.shape,
            per_lobe_counts,
        )

        return patches_array, records
