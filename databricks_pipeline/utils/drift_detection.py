"""
PSI-Based Data Drift Detection

Computes Population Stability Index (PSI) between a reference distribution
and a current distribution to detect data drift in the Silver layer.

PSI thresholds:
  < 0.1  → No significant change (stable)
  0.1–0.2 → Moderate change (warning)
  > 0.2  → Significant drift (alert)

Used at the Silver→Gold boundary to gate aggregation pipelines.
"""

import logging
from dataclasses import dataclass
from enum import Enum
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class DriftLevel(str, Enum):
    STABLE  = "stable"
    WARNING = "warning"
    ALERT   = "alert"


@dataclass
class DriftResult:
    """Result of a PSI drift check for a single column."""
    column: str
    psi_score: float
    level: DriftLevel
    reference_rows: int
    current_rows: int
    bins: int
    message: str


def _compute_psi(
    reference: pd.Series,
    current: pd.Series,
    bins: int = 10,
    epsilon: float = 1e-6,
) -> float:
    """
    Compute PSI between two numeric distributions.

    Args:
        reference: Reference (baseline) distribution.
        current: Current distribution to compare.
        bins: Number of bins to use for histogramming.
        epsilon: Small constant to avoid log(0).

    Returns:
        PSI score (float, non-negative).
    """
    reference = reference.dropna()
    current   = current.dropna()

    if len(reference) == 0 or len(current) == 0:
        logger.warning("Cannot compute PSI: one or both series are empty after dropna.")
        return 0.0

    # Build bins from reference distribution
    breakpoints = np.percentile(reference, np.linspace(0, 100, bins + 1))
    breakpoints = np.unique(breakpoints)  # Remove duplicate bin edges

    if len(breakpoints) < 2:
        logger.warning("Cannot compute PSI: insufficient unique breakpoints.")
        return 0.0

    ref_counts, _ = np.histogram(reference, bins=breakpoints)
    cur_counts, _ = np.histogram(current,   bins=breakpoints)

    ref_pct = (ref_counts / len(reference)) + epsilon
    cur_pct = (cur_counts / len(current))   + epsilon

    psi = np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct))
    return float(round(psi, 6))


def check_column_drift(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    column: str,
    warning_threshold: float = 0.1,
    alert_threshold:   float = 0.2,
    bins: int = 10,
) -> DriftResult:
    """
    Check drift for a single numeric column.

    Args:
        reference_df: Baseline DataFrame (e.g., last week's Silver data).
        current_df: Current DataFrame to compare.
        column: Column name to check.
        warning_threshold: PSI above this triggers WARNING.
        alert_threshold: PSI above this triggers ALERT.
        bins: Number of histogram bins.

    Returns:
        DriftResult dataclass.
    """
    for df, name in [(reference_df, "reference"), (current_df, "current")]:
        if column not in df.columns:
            raise ValueError(f"Column '{column}' not found in {name} DataFrame.")

    psi = _compute_psi(reference_df[column], current_df[column], bins=bins)

    if psi > alert_threshold:
        level = DriftLevel.ALERT
        msg = f"ALERT: PSI={psi:.4f} exceeds alert threshold {alert_threshold} for '{column}'."
    elif psi > warning_threshold:
        level = DriftLevel.WARNING
        msg = f"WARNING: PSI={psi:.4f} exceeds warning threshold {warning_threshold} for '{column}'."
    else:
        level = DriftLevel.STABLE
        msg = f"STABLE: PSI={psi:.4f} within normal range for '{column}'."

    logger.info(msg)
    return DriftResult(
        column=column,
        psi_score=psi,
        level=level,
        reference_rows=len(reference_df),
        current_rows=len(current_df),
        bins=bins,
        message=msg,
    )


def check_pipeline_drift(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    columns: list,
    warning_threshold: float = 0.1,
    alert_threshold:   float = 0.2,
) -> dict:
    """
    Check drift for multiple columns in one call.

    Args:
        reference_df: Baseline DataFrame.
        current_df: Current DataFrame.
        columns: List of numeric column names to check.
        warning_threshold: PSI warning level.
        alert_threshold: PSI alert level.

    Returns:
        Dict mapping column name → DriftResult.
    """
    results = {}
    for col in columns:
        try:
            results[col] = check_column_drift(
                reference_df, current_df, col,
                warning_threshold=warning_threshold,
                alert_threshold=alert_threshold,
            )
        except ValueError as exc:
            logger.warning("Skipping drift check for '%s': %s", col, exc)

    alert_cols   = [c for c, r in results.items() if r.level == DriftLevel.ALERT]
    warning_cols = [c for c, r in results.items() if r.level == DriftLevel.WARNING]

    if alert_cols:
        logger.error("Drift ALERTS on columns: %s", alert_cols)
    if warning_cols:
        logger.warning("Drift WARNINGS on columns: %s", warning_cols)

    return results


def has_critical_drift(drift_results: dict) -> bool:
    """Return True if any column has an ALERT-level drift result."""
    return any(r.level == DriftLevel.ALERT for r in drift_results.values())
