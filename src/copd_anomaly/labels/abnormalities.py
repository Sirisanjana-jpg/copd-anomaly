"""
CT-RATE Abnormality label definitions, multi-label target processing, and normal control filtering.

Preserves the full 18-finding CT-RATE multi-label vocabulary.
Enforces zero-abnormality criteria for normal lung controls:
All target negative columns must be 0 (negative).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Canonical 18 CT-RATE radiologist report finding labels
CTRATE_FINDINGS_VOCABULARY = [
    "Medical material",
    "Arterial wall calcification",
    "Cardiomegaly",
    "Pericardial effusion",
    "Coronary artery wall calcification",
    "Hiatal hernia",
    "Lymphadenopathy",
    "Emphysema",
    "Atelectasis",
    "Lung nodule",
    "Lung opacity",
    "Pulmonary fibrotic sequela",
    "Pleural effusion",
    "Mosaic attenuation pattern",
    "Peribronchial thickening",
    "Consolidation",
    "Bronchiectasis",
    "Interlobular septal thickening",
]

TARGET_NORMAL_NEGATIVE_COLUMNS = [
    "Emphysema",
    "Mosaic attenuation pattern",
    "Lung opacity",
    "Consolidation",
    "Atelectasis",
    "Pulmonary fibrotic sequela",
    "Bronchiectasis",
]

TARGET_EVAL_COLUMNS = [
    "Emphysema",
    "Mosaic attenuation pattern",
]


def is_normal_control(row: pd.Series | dict) -> bool:
    """
    Checks if a CT-RATE scan meets the strict normal control definition.
    All target abnormality columns must be 0 (or False / absent).
    """
    for col in TARGET_NORMAL_NEGATIVE_COLUMNS:
        # Check standard and snake_case column names
        val = None
        if col in row:
            val = row[col]
        elif col.lower().replace(" ", "_") in row:
            val = row[col.lower().replace(" ", "_")]

        if val is not None and pd.notna(val):
            # Treat numeric > 0 or bool True as abnormal
            if isinstance(val, (int, float, np.integer, np.floating)) and val > 0:
                return False
            if isinstance(val, bool) and val is True:
                return False
            if str(val).strip() in ("1", "1.0", "True", "true", "positive"):
                return False

    return True


def filter_normal_controls(df: pd.DataFrame) -> pd.DataFrame:
    """
    Filters a metadata DataFrame down to scans with zero reported abnormalities.
    """
    mask = df.apply(is_normal_control, axis=1)
    return df[mask].reset_index(drop=True)


def encode_multilabel_targets(
    df: pd.DataFrame,
    target_columns: list[str] | None = None,
    id_column: str = "VolumeName",
    allow_unknown: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Encode multi-label abnormality targets preserving the multi-label nature of CT-RATE.

    Args:
        df: Input DataFrame containing scan identifiers and finding columns.
        target_columns: Finding columns to encode (defaults to CTRATE_FINDINGS_VOCABULARY).
        id_column: Column name uniquely identifying the scan/volume.
        allow_unknown: If False (default), raises ValueError if any finding label is missing/NaN,
                       preventing silent negative (0) imputation. If True, leaves NaN intact.

    Returns:
        targets_df: DataFrame with id_column and clean binary 0/1 (or NaN if allow_unknown) targets.
        summary_df: Summary DataFrame with positive counts, negative counts, unknown counts,
                    prevalence %, and rare-class indicators.
    """
    targets = target_columns or CTRATE_FINDINGS_VOCABULARY
    if id_column not in df.columns:
        raise ValueError(f"Scan ID column {id_column!r} not found in input DataFrame.")

    missing_cols = [c for c in targets if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required finding columns in metadata: {missing_cols}")

    if df[id_column].duplicated().any():
        raise ValueError(f"Duplicate scan IDs found in {id_column!r}.")

    result = pd.DataFrame({id_column: df[id_column].values})

    stats = []
    total_scans = len(df)

    for col in targets:
        raw_series = df[col]
        # Map values to 0, 1, or NaN
        converted = pd.to_numeric(raw_series, errors="coerce")
        # Handle string booleans if numeric conversion yielded NaN
        if converted.isna().any():
            str_series = raw_series.astype(str).str.strip().str.lower()
            bool_true_mask = str_series.isin(["true", "positive", "yes"])
            bool_false_mask = str_series.isin(["false", "negative", "no"])
            converted = converted.where(~bool_true_mask, 1.0)
            converted = converted.where(~bool_false_mask, 0.0)

        n_nan = int(converted.isna().sum())
        if n_nan > 0 and not allow_unknown:
            raise ValueError(
                f"Finding column {col!r} contains {n_nan} missing/NaN values. "
                "Unknown labels must not be silently converted to negatives (0). "
                "Resolve missing labels or pass allow_unknown=True."
            )

        # Ensure valid binary entries
        non_nan_vals = converted.dropna()
        invalid_vals = set(np.unique(non_nan_vals)) - {0.0, 1.0}
        if invalid_vals:
            raise ValueError(
                f"Finding column {col!r} contains non-binary values: {sorted(invalid_vals)}. "
                "Expected binary {0, 1} indicators."
            )

        n_pos = int((converted == 1.0).sum())
        n_neg = int((converted == 0.0).sum())
        prev_pct = (n_pos / float(total_scans)) * 100.0 if total_scans > 0 else 0.0
        is_rare = prev_pct < 1.0 or n_pos < 50

        stats.append(
            {
                "finding": col,
                "positive_count": n_pos,
                "negative_count": n_neg,
                "unknown_count": n_nan,
                "prevalence_pct": round(prev_pct, 2),
                "is_rare": is_rare,
            }
        )

        if allow_unknown:
            result[col] = converted
        else:
            result[col] = converted.astype(int)

    summary_df = pd.DataFrame(stats)
    return result, summary_df
