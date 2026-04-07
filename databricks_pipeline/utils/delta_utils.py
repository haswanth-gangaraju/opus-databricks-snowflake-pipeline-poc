"""
Delta Lake utility helpers (simulated for local testing).

In production these wrap actual Delta Lake / PySpark APIs on Databricks.
In test/mock mode they operate on pandas DataFrames stored as parquet files.
"""

import logging
from pathlib import Path
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)


class DeltaUtilsError(Exception):
    """Raised when a Delta utility operation fails."""


# ---------------------------------------------------------------------------
# Schema evolution helpers
# ---------------------------------------------------------------------------

def check_schema_compatibility(
    existing_df: pd.DataFrame,
    incoming_df: pd.DataFrame,
    key_columns: list,
) -> dict:
    """
    Check schema compatibility between existing and incoming DataFrames.

    Returns a dict with:
        - added_columns: columns in incoming not in existing
        - removed_columns: columns in existing not in incoming
        - type_changes: columns where dtype changed
        - compatible: bool — True if safe to merge
        - key_columns_present: bool — all key columns present in both
    """
    existing_cols = set(existing_df.columns)
    incoming_cols = set(incoming_df.columns)

    added   = incoming_cols - existing_cols
    removed = existing_cols - incoming_cols

    type_changes = {}
    for col in existing_cols & incoming_cols:
        if existing_df[col].dtype != incoming_df[col].dtype:
            type_changes[col] = {
                "existing": str(existing_df[col].dtype),
                "incoming": str(incoming_df[col].dtype),
            }

    key_cols_present = all(
        k in existing_cols and k in incoming_cols for k in key_columns
    )

    compatible = key_cols_present and len(removed) == 0

    result = {
        "added_columns": list(added),
        "removed_columns": list(removed),
        "type_changes": type_changes,
        "compatible": compatible,
        "key_columns_present": key_cols_present,
    }

    if added:
        logger.info("Schema evolution: %d new column(s) detected: %s", len(added), list(added))
    if removed:
        logger.warning("Schema evolution: %d column(s) dropped: %s", len(removed), list(removed))
    if type_changes:
        logger.warning("Schema evolution: type changes detected: %s", type_changes)

    return result


# ---------------------------------------------------------------------------
# Delta table simulation (local parquet mock)
# ---------------------------------------------------------------------------

def write_delta_table(df: pd.DataFrame, path: str, mode: str = "overwrite") -> None:
    """
    Write a DataFrame to a Delta-like parquet table (local mock).

    Args:
        df: DataFrame to write.
        path: Target directory path.
        mode: 'overwrite' or 'append'.
    """
    target = Path(path)
    target.mkdir(parents=True, exist_ok=True)
    parquet_file = target / "data.parquet"

    if mode == "append" and parquet_file.exists():
        existing = pd.read_parquet(parquet_file)
        df = pd.concat([existing, df], ignore_index=True)

    df.to_parquet(parquet_file, index=False)
    logger.info("Written %d rows to Delta table mock at '%s' (mode=%s).", len(df), path, mode)


def read_delta_table(path: str) -> Optional[pd.DataFrame]:
    """
    Read a Delta-like parquet table (local mock).

    Returns None if the table does not exist.
    """
    parquet_file = Path(path) / "data.parquet"
    if not parquet_file.exists():
        logger.info("Delta table not found at '%s' — returning None.", path)
        return None
    df = pd.read_parquet(parquet_file)
    logger.info("Read %d rows from Delta table mock at '%s'.", len(df), path)
    return df


def optimize_delta_table(path: str) -> dict:
    """
    Simulate a Delta OPTIMIZE + VACUUM operation.

    In production this runs OPTIMIZE on the Delta table to compact
    small files and VACUUM to remove old versions beyond the retention period.

    Returns a dict summarising what would have happened.
    """
    parquet_file = Path(path) / "data.parquet"
    if not parquet_file.exists():
        return {"optimized": False, "reason": "table_not_found", "path": path}

    df = pd.read_parquet(parquet_file)
    # Simulate: drop duplicate rows (compaction effect)
    before = len(df)
    df = df.drop_duplicates()
    after = len(df)
    df.to_parquet(parquet_file, index=False)

    result = {
        "optimized": True,
        "path": path,
        "rows_before": before,
        "rows_after": after,
        "duplicates_removed": before - after,
    }
    logger.info("OPTIMIZE complete for '%s': %d → %d rows.", path, before, after)
    return result


# ---------------------------------------------------------------------------
# Table stats
# ---------------------------------------------------------------------------

def get_table_stats(df: pd.DataFrame, key_col: str) -> dict:
    """Return basic quality statistics for a Delta table DataFrame."""
    if df is None or df.empty:
        return {"row_count": 0, "null_keys": 0, "duplicate_keys": 0}

    return {
        "row_count": len(df),
        "null_keys": int(df[key_col].isna().sum()) if key_col in df.columns else -1,
        "duplicate_keys": int(df[key_col].duplicated().sum()) if key_col in df.columns else -1,
        "columns": list(df.columns),
    }
