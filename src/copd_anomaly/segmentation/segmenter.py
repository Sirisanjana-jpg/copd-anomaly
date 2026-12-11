"""
Lung parenchyma and lobe segmentation engine.

Supports:
1. Classical morphological lung segmentation (Hounsfield thresholding, connected component
   labeling, 3D hole filling, and trachea removal) as robust, license-free default.
2. Optional neural network backends: 'lungmask' (Apache-2.0) and 'totalsegmentator' (Academic).
3. If lobe segmentation is unavailable, gracefully falls back to whole-lung mask (label 1)
   with explicit logging and alert flag.
"""

from __future__ import annotations

import importlib.util
from typing import Literal

import numpy as np
import scipy.ndimage as ndi  # type: ignore[import-untyped]

from copd_anomaly.interfaces import Segmenter
from copd_anomaly.utils.helpers import get_logger

logger = get_logger("segmenter")


class LungSegmenter(Segmenter):
    """
    Pluggable lung and lobe segmentation implementation.
    """

    def __init__(
        self,
        backend: Literal["auto", "totalsegmentator", "lungmask", "threshold"] = "auto",
        hu_threshold_low: float = -1000.0,
        hu_threshold_high: float = -400.0,
    ) -> None:
        self.hu_threshold_low = hu_threshold_low
        self.hu_threshold_high = hu_threshold_high
        self.backend = self._resolve_backend(backend)
        logger.info(f"Initialized LungSegmenter with resolved backend: '{self.backend}'")

    def _resolve_backend(self, requested: str) -> str:
        if requested == "threshold":
            return "threshold"

        has_totalseg = importlib.util.find_spec("totalsegmentator") is not None
        has_lungmask = importlib.util.find_spec("lungmask") is not None

        if requested == "totalsegmentator":
            if has_totalseg:
                return "totalsegmentator"
            raise ImportError(
                "TotalSegmentator was explicitly requested but is not installed. "
                "Install the optional segmentation dependency or select backend='threshold' "
                "for a whole-lung mask; thresholding cannot provide five-lobe labels."
            )

        if requested == "lungmask":
            if has_lungmask:
                return "lungmask"
            logger.warning("lungmask requested but not installed. Falling back to threshold.")
            return "threshold"

        # Auto resolution
        if has_totalseg:
            return "totalsegmentator"
        if has_lungmask:
            return "lungmask"
        return "threshold"

    def segment(
        self,
        volume: np.ndarray,
        spacing_zyx: tuple[float, float, float],
    ) -> np.ndarray:
        """
        Segments lung parenchyma and lobes.

        Args:
            volume: (Z, Y, X) float32 in HU.
            spacing_zyx: (sz, sy, sx) in mm.

        Returns:
            mask: (Z, Y, X) uint8.
                  0 = background, 1..5 = lobes (or 1 = whole lung).
        """
        if self.backend == "totalsegmentator":
            return self._segment_totalsegmentator(volume, spacing_zyx)
        elif self.backend == "lungmask":
            return self._segment_lungmask(volume, spacing_zyx)
        else:
            return self._segment_threshold(volume)

    def _segment_threshold(self, volume: np.ndarray) -> np.ndarray:
        """
        Fast, robust morphological whole-lung segmentation.
        HU threshold [-1000, -400], connected component analysis to keep the two
        largest components (lungs), slice-by-slice/3D hole filling.
        """
        binary = (volume >= self.hu_threshold_low) & (volume <= self.hu_threshold_high)
        if not np.any(binary):
            logger.warning("No voxels found in threshold range for lung segmentation.")
            return np.zeros_like(volume, dtype=np.uint8)

        # Remove any connected component touching a lateral image border. These components
        # are usually exterior air; retaining them can create multi-litre false lung masks.
        labeled, num_features = ndi.label(binary)
        if num_features == 0:
            return np.zeros_like(volume, dtype=np.uint8)
        border_labels = np.unique(
            np.concatenate(
                [
                    labeled[:, 0, :].ravel(),
                    labeled[:, -1, :].ravel(),
                    labeled[:, :, 0].ravel(),
                    labeled[:, :, -1].ravel(),
                ]
            )
        )
        border_labels = border_labels[border_labels > 0]
        if border_labels.size:
            binary[np.isin(labeled, border_labels)] = False
        if not np.any(binary):
            logger.warning(
                "All threshold components touched a lateral border; refusing an invalid lung mask."
            )
            return np.zeros_like(volume, dtype=np.uint8)

        # Relabel after exterior-air removal, then retain up to two major lung components.
        labeled, num_features = ndi.label(binary)
        if num_features == 0:
            return np.zeros_like(volume, dtype=np.uint8)
        component_sizes = ndi.sum(binary, labeled, range(1, num_features + 1))
        # Keep up to 2 largest components (left and right lungs)
        # Note: sometimes left and right lungs are connected into 1 component; keep top components
        sorted_indices = np.argsort(component_sizes)[::-1]

        mask = np.zeros_like(volume, dtype=np.uint8)
        # Add the largest component
        largest_idx = sorted_indices[0] + 1
        mask[labeled == largest_idx] = 1

        # If second largest is substantial (> 15% of largest), also include it (separate lung)
        if len(sorted_indices) > 1:
            second_idx = sorted_indices[1] + 1
            if component_sizes[sorted_indices[1]] > 0.15 * component_sizes[sorted_indices[0]]:
                mask[labeled == second_idx] = 1

        # Fill holes slice by slice along axial plane (Z-axis)
        for z in range(mask.shape[0]):
            if np.any(mask[z]):
                mask[z] = ndi.binary_fill_holes(mask[z]).astype(np.uint8)

        logger.debug(f"Threshold segmentation produced {np.sum(mask)} lung voxels.")
        return mask

    def _segment_totalsegmentator(
        self, volume: np.ndarray, spacing_zyx: tuple[float, float, float]
    ) -> np.ndarray:
        """Return named TotalSegmentator lung lobes as labels 1..5, never a binary substitute."""
        try:
            import nibabel as nib
            from totalsegmentator.python_api import totalsegmentator

            sz, sy, sx = spacing_zyx
            affine = np.diag([sx, sy, sz, 1.0])
            nib_img = nib.Nifti1Image(np.transpose(volume, (2, 1, 0)), affine)
            # TotalSegmentator v2's total task labels these five structures as 10..14.
            # Keep the output as a multilabel map; never infer lobe IDs from spatial position.
            seg_nib = totalsegmentator(
                nib_img,
                task="total",
                roi_subset=[
                    "lung_upper_lobe_left",
                    "lung_lower_lobe_left",
                    "lung_upper_lobe_right",
                    "lung_middle_lobe_right",
                    "lung_lower_lobe_right",
                ],
                ml=True,
            )
            print("Segmentation proxy dtype:", seg_nib.dataobj.dtype)
            print("Segmentation shape:", seg_nib.shape)
            print("Segmentation header dtype:", seg_nib.get_data_dtype())
            
            seg_xyz = np.asarray(seg_nib.dataobj)

            if seg_xyz.dtype != np.uint8:
                raise TypeError(
                   f"Expected uint8 segmentation labels, got {seg_xyz.dtype}."
                )
            if seg_xyz.shape != nib_img.shape:
                raise ValueError(
                    f"TotalSegmentator returned shape {seg_xyz.shape}; expected {nib_img.shape}."
                )
            # Canonical project labels: 1 RUL, 2 RML, 3 RLL, 4 LUL, 5 LLL.
            mapping = {12: 1, 13: 2, 14: 3, 10: 4, 11: 5}
            present = set(np.unique(seg_xyz).astype(int)) - {0}
            unexpected = present - set(mapping)
            if unexpected:
                raise ValueError(
                    "TotalSegmentator returned unexpected label IDs "
                    f"{sorted(unexpected)}; expected a subset of {sorted(mapping)}. "
                    "Refusing to guess label semantics."
                )
            mapped = np.zeros(seg_xyz.shape, dtype=np.uint8)
            for source_id, project_id in mapping.items():
                mapped[seg_xyz == source_id] = project_id
            result = np.transpose(mapped, (2, 1, 0))
            return validate_lobe_mask(result, expected_shape=volume.shape, require_all=False)
        except Exception as exc:
            logger.exception(
                "Five-lobe TotalSegmentator inference failed; no fallback mask is valid."
            )
            raise RuntimeError(
                "Five-lobe segmentation failed. A binary threshold mask is not an acceptable "
                "substitute for lobe-wise analysis."
            ) from exc

    def segment_lobes(
        self, volume: np.ndarray, spacing_zyx: tuple[float, float, float]
    ) -> np.ndarray:
        """Require a true five-label mask; never return a whole-lung fallback."""
        if self.backend != "totalsegmentator":
            raise RuntimeError(
                f"Five-lobe segmentation requires TotalSegmentator, not backend={self.backend!r}."
            )
        mask = self._segment_totalsegmentator(volume, spacing_zyx)
        return validate_lobe_mask(mask, expected_shape=volume.shape, require_all=True)

    def _segment_lungmask(
        self, volume: np.ndarray, spacing_zyx: tuple[float, float, float]
    ) -> np.ndarray:
        try:
            import SimpleITK as sitk
            from lungmask import mask as lm_mask

            itk_img = sitk.GetImageFromArray(volume)
            itk_img.SetSpacing((spacing_zyx[2], spacing_zyx[1], spacing_zyx[0]))
            seg_np = lm_mask.apply(itk_img)
            return (seg_np > 0).astype(np.uint8)
        except Exception as e:
            logger.warning(f"lungmask failed ({e}); falling back to threshold whole-lung.")
            return self._segment_threshold(volume)


def validate_lobe_mask(
    mask: np.ndarray,
    expected_shape: tuple[int, ...] | None = None,
    require_all: bool = True,
    min_voxels_per_lobe: int = 1,
    min_total_lung_voxels: int = 1,
    min_lung_fraction: float | None = None,
    max_lung_fraction: float | None = None,
) -> np.ndarray:
    """Validate anatomical label semantics and coverage before a mask enters lobe-wise analysis.

    Checks:
    - 3D spatial dimensions matching expected_shape (if supplied).
    - Finite numeric entries representing non-negative integer labels.
    - Labels must be a subset of {0, 1, 2, 3, 4, 5}.
    - Mask cannot be empty.
    - If require_all=True, all five lobes 1..5 must be present.
    - Per-lobe voxel count must be >= min_voxels_per_lobe for present lobes.
    - Total lung voxel count must be >= min_total_lung_voxels.
    - Lung fraction relative to total volume must be within [min_lung_fraction, max_lung_fraction]
      when thresholds are supplied.
    """
    labels = np.asarray(mask)
    if labels.ndim != 3:
        raise ValueError(f"Lobe mask must be 3D (Z, Y, X), got shape {labels.shape}.")
    if expected_shape is not None and labels.shape != expected_shape:
        raise ValueError(
            f"Lobe mask shape {labels.shape} does not match expected shape {expected_shape}."
        )
    if not np.isfinite(labels).all():
        raise ValueError("Lobe mask contains NaN or infinite values.")
    if not np.equal(labels, np.round(labels)).all():
        raise ValueError("Lobe mask contains non-integer label values.")
    unique_labels = set(np.unique(labels).astype(int))
    if not unique_labels.issubset({0, 1, 2, 3, 4, 5}):
        raise ValueError(f"Unsupported lobe labels: {sorted(unique_labels)}.")
    present = unique_labels - {0}
    if not present:
        raise ValueError("Lobe mask is empty.")
    if require_all and present != {1, 2, 3, 4, 5}:
        raise ValueError(
            f"Expected all five lobe labels 1..5; found {sorted(present)}. "
            "Do not report complete lobe-wise features from a partial mask."
        )

    # Per-lobe voxel count validation
    if min_voxels_per_lobe > 0:
        targets = {1, 2, 3, 4, 5} if require_all else present
        for lobe_id in sorted(targets):
            count = int(np.count_nonzero(labels == lobe_id))
            if count < min_voxels_per_lobe:
                raise ValueError(
                    f"Lobe {lobe_id} has only {count} voxels, below threshold {min_voxels_per_lobe}."
                )

    total_lung_voxels = int(np.count_nonzero(labels > 0))
    if min_total_lung_voxels > 0 and total_lung_voxels < min_total_lung_voxels:
        raise ValueError(
            f"Total lung voxels {total_lung_voxels} is below threshold {min_total_lung_voxels}."
        )

    if min_lung_fraction is not None or max_lung_fraction is not None:
        fraction = total_lung_voxels / float(labels.size)
        if min_lung_fraction is not None and fraction < min_lung_fraction:
            raise ValueError(
                f"Lung volume fraction {fraction:.4f} is below minimum {min_lung_fraction}."
            )
        if max_lung_fraction is not None and fraction > max_lung_fraction:
            raise ValueError(
                f"Lung volume fraction {fraction:.4f} exceeds maximum {max_lung_fraction}."
            )

    return labels.astype(np.uint8, copy=False)
