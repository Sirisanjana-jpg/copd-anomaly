"""
Patch-to-Patient Anomaly Score Aggregators.

Maps fine-grained 3D volumetric patch anomaly scores s(x) to a holistic
scan-level anomaly severity index S(X).
"""

from __future__ import annotations

from typing import Literal

import numpy as np

from copd_anomaly.interfaces import Aggregator
from copd_anomaly.utils.helpers import get_logger

logger = get_logger("score_aggregation")


class ScoreAggregator(Aggregator):
    """Unified patch score aggregator supporting multiple pooling functions."""

    def __init__(
        self,
        method: Literal["mean", "p90", "p95", "top_k", "weighted", "lobe_max"] = "p90",
        top_k: int = 10,
    ) -> None:
        self.method = method
        self.top_k = top_k

    def aggregate(
        self,
        patch_scores: np.ndarray,
        volume_weights: np.ndarray | None = None,
        lobe_ids: np.ndarray | None = None,
    ) -> float:
        """
        Aggregates patch anomaly scores into a patient-level scalar score.

        Args:
            patch_scores: (N_patches,) float32 anomaly scores.
            volume_weights: Optional (N_patches,) sampling weights.
            lobe_ids: Optional (N_patches,) lobe assignments (1..5).

        Returns:
            Scalar anomaly score S(X).
        """
        scores = np.asarray(patch_scores, dtype=np.float32)
        if len(scores) == 0:
            logger.warning("Empty patch scores provided to aggregate; returning 0.0.")
            return 0.0

        if not np.isfinite(scores).all():
            raise ValueError("patch_scores contains NaN or infinite values.")

        if self.method == "mean":
            return float(np.mean(scores))
        if self.method == "p90":
            return float(np.percentile(scores, 90))
        if self.method == "p95":
            return float(np.percentile(scores, 95))
        if self.method == "top_k":
            k = min(self.top_k, len(scores))
            top_k_vals = np.partition(scores, -k)[-k:]
            return float(np.mean(top_k_vals))
        if self.method == "weighted":
            if volume_weights is not None:
                weights = np.asarray(volume_weights, dtype=np.float32)
                if not np.isfinite(weights).all():
                    raise ValueError("volume_weights contains non-finite values.")
                if len(weights) != len(scores):
                    raise ValueError("Length mismatch between patch_scores and volume_weights.")
                if np.sum(weights) > 0:
                    return float(np.average(scores, weights=weights))
            return float(np.mean(scores))
        if self.method == "lobe_max":
            if lobe_ids is not None:
                lobes = np.asarray(lobe_ids)
                if len(lobes) != len(scores):
                    raise ValueError("Length mismatch between patch_scores and lobe_ids.")
                if np.any(lobes > 0):
                    lobe_means = []
                    for lobe_id in range(1, 6):
                        in_lobe = lobes == lobe_id
                        if np.any(in_lobe):
                            lobe_means.append(float(np.mean(scores[in_lobe])))
                    if lobe_means:
                        return float(np.max(lobe_means))
            return float(np.mean(scores))

        return float(np.mean(scores))


def extract_patient_anomaly_summary(
    patch_scores: np.ndarray,
    lobe_ids: np.ndarray | None = None,
) -> dict[str, float]:
    """Extracts multi-faceted patient-level anomaly score metrics."""
    scores = np.asarray(patch_scores, dtype=np.float32)
    if len(scores) == 0:
        return {}

    if not np.isfinite(scores).all():
        raise ValueError("patch_scores contains NaN or infinite values.")

    summary = {
        "anomaly_mean": float(np.mean(scores)),
        "anomaly_std": float(np.std(scores)),
        "anomaly_median": float(np.median(scores)),
        "anomaly_p90": float(np.percentile(scores, 90)),
        "anomaly_p95": float(np.percentile(scores, 95)),
        "anomaly_max": float(np.max(scores)),
    }

    if lobe_ids is not None:
        lobes = np.asarray(lobe_ids)
        if len(lobes) != len(scores):
            raise ValueError("Length mismatch between patch_scores and lobe_ids.")
        lobe_names = ["rul", "rml", "rll", "lul", "lll"]
        lobe_means = {}
        for lobe_id, name in enumerate(lobe_names, start=1):
            mask = lobes == lobe_id
            if np.any(mask):
                val = float(np.mean(scores[mask]))
                summary[f"{name}_anomaly_mean"] = val
                lobe_means[name] = val
            else:
                summary[f"{name}_anomaly_mean"] = float("nan")

        summary["lobes_observed_count"] = float(len(lobe_means))
        if (
            "rul" in lobe_means
            and "lul" in lobe_means
            and "rll" in lobe_means
            and "lll" in lobe_means
        ):
            upper_mean = (lobe_means["rul"] + lobe_means["lul"]) / 2.0
            lower_mean = (lobe_means["rll"] + lobe_means["lll"]) / 2.0
            summary["anomaly_upper_lower_ratio"] = float(upper_mean / (lower_mean + 1e-6))
        else:
            summary["anomaly_upper_lower_ratio"] = float("nan")

        if len(lobe_means) == 5:
            summary["anomaly_heterogeneity_index"] = float(np.std(list(lobe_means.values())))
        else:
            summary["anomaly_heterogeneity_index"] = float("nan")

    return summary
