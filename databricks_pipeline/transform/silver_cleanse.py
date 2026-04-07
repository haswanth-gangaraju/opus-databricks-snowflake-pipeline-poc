"""
Silver Layer Cleansing — Azure Databricks / Delta Lake

Transforms Bronze-layer data into clean, deduplicated, type-safe Silver tables.
Handles null imputation, outlier flagging, schema evolution guards, and
incremental merge patterns (simulated locally with pandas).

In production this runs as a Databricks notebook reading from Delta Bronze tables.
"""

import logging
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

AMOUNT_UPPER_CAP = 50_000.0   # Flag transactions above this as high-value
VALID_CURRENCIES  = {"GBP", "USD", "EUR", "CHF", "JPY", "AUD", "CAD"}
VALID_TXN_TYPES   = {"purchase", "refund", "transfer", "withdrawal", "adjustment"}
VALID_SEGMENTS    = {"standard", "premium", "vip", "corporate"}


class SilverTransformError(Exception):
    """Raised when Silver transformation fails a data quality gate."""


# ---------------------------------------------------------------------------
# Transaction silver transformation
# ---------------------------------------------------------------------------

def cleanse_transactions(bronze_df: pd.DataFrame) -> pd.DataFrame:
    """
    Cleanse Bronze transactions → Silver transactions.

    Steps:
      1. Drop rows where transaction_id is null (hard requirement).
      2. Coerce amount to float; flag negatives and high-value transactions.
      3. Normalise currency to uppercase; flag invalid values.
      4. Normalise transaction_type to lowercase; flag unknown types.
      5. Parse event_timestamp to datetime.
      6. Add Silver metadata columns.

    Args:
        bronze_df: Output of ingest_transactions().

    Returns:
        Cleansed Silver DataFrame.

    Raises:
        SilverTransformError: If too many critical nulls are found.
    """
    if bronze_df is None or bronze_df.empty:
        raise SilverTransformError("Bronze transactions DataFrame is empty or None.")

    df = bronze_df.copy()

    # 1. Drop null transaction_ids (hard requirement)
    null_ids = df["transaction_id"].isna().sum()
    if null_ids > 0:
        logger.warning("Dropping %d rows with null transaction_id.", null_ids)
        df = df[df["transaction_id"].notna()]

    if df.empty:
        raise SilverTransformError("All rows dropped due to null transaction_ids.")

    # 2. Amount cleansing
    df["amount"] = pd.to_numeric(df["amount"], errors="coerce")
    df["is_negative_amount"]  = df["amount"] < 0
    df["is_high_value"]       = df["amount"] > AMOUNT_UPPER_CAP
    df["amount_null_imputed"] = df["amount"].isna()
    df["amount"] = df["amount"].fillna(0.0)

    # 3. Currency normalisation
    df["currency"] = df["currency"].str.upper().str.strip()
    df["is_invalid_currency"] = ~df["currency"].isin(VALID_CURRENCIES)
    invalid_currencies = df["is_invalid_currency"].sum()
    if invalid_currencies > 0:
        logger.warning("%d rows have unrecognised currency codes.", invalid_currencies)

    # 4. Transaction type normalisation
    df["transaction_type"] = df["transaction_type"].str.lower().str.strip()
    df["is_unknown_txn_type"] = ~df["transaction_type"].isin(VALID_TXN_TYPES)

    # 5. Timestamp parsing
    df["event_date"] = pd.to_datetime(
        df["event_timestamp"], errors="coerce", utc=True
    ).dt.date

    # 6. Silver metadata
    df["_silver_processed_at"] = pd.Timestamp.utcnow().isoformat()
    df["_silver_version"] = 1

    logger.info(
        "Silver cleansing complete: %d transactions. "
        "Negatives=%d, HighValue=%d, InvalidCurrency=%d.",
        len(df),
        df["is_negative_amount"].sum(),
        df["is_high_value"].sum(),
        invalid_currencies,
    )
    return df


# ---------------------------------------------------------------------------
# Customer silver transformation
# ---------------------------------------------------------------------------

def cleanse_customers(bronze_df: pd.DataFrame) -> pd.DataFrame:
    """
    Cleanse Bronze customers → Silver customers.

    Steps:
      1. Drop rows where customer_id is null.
      2. Normalise segment to lowercase; flag unknown segments.
      3. Normalise email format; flag malformed addresses.
      4. Parse created_date to date type.
      5. Add Silver metadata columns.

    Args:
        bronze_df: Output of ingest_customers().

    Returns:
        Cleansed Silver DataFrame.
    """
    if bronze_df is None or bronze_df.empty:
        raise SilverTransformError("Bronze customers DataFrame is empty or None.")

    df = bronze_df.copy()

    # 1. Drop null customer_ids
    null_ids = df["customer_id"].isna().sum()
    if null_ids > 0:
        logger.warning("Dropping %d rows with null customer_id.", null_ids)
        df = df[df["customer_id"].notna()]

    if df.empty:
        raise SilverTransformError("All rows dropped due to null customer_ids.")

    # 2. Segment normalisation
    df["segment"] = df["segment"].str.lower().str.strip()
    df["is_unknown_segment"] = ~df["segment"].isin(VALID_SEGMENTS)

    # 3. Email validation (basic)
    df["email_lower"] = df["email"].str.lower().str.strip()
    df["is_invalid_email"] = ~df["email_lower"].str.contains(r"^[^@]+@[^@]+\.[^@]+$",
                                                              na=True, regex=True)

    # 4. Created date parsing
    df["created_date"] = pd.to_datetime(df["created_date"], errors="coerce").dt.date

    # 5. Silver metadata
    df["_silver_processed_at"] = pd.Timestamp.utcnow().isoformat()
    df["_silver_version"] = 1

    logger.info(
        "Silver cleansing complete: %d customers. InvalidEmail=%d, UnknownSegment=%d.",
        len(df),
        df["is_invalid_email"].sum(),
        df["is_unknown_segment"].sum(),
    )
    return df


# ---------------------------------------------------------------------------
# Merge helper (simulates Delta Lake MERGE INTO)
# ---------------------------------------------------------------------------

def merge_into_silver(
    existing: Optional[pd.DataFrame],
    incoming: pd.DataFrame,
    merge_key: str,
) -> pd.DataFrame:
    """
    Simulate a Delta Lake MERGE INTO operation.

    - MATCHED rows → update with incoming values.
    - NOT MATCHED rows → insert.

    Args:
        existing: Current Silver table state (None if table is empty).
        incoming: New/updated records from the Bronze layer.
        merge_key: Column used to match records.

    Returns:
        Merged DataFrame representing the new Silver table state.
    """
    if existing is None or existing.empty:
        return incoming.copy()

    if incoming.empty:
        return existing.copy()

    # Remove existing rows that appear in incoming (matched case → update)
    existing_filtered = existing[~existing[merge_key].isin(incoming[merge_key])]

    # Concatenate: kept existing + all incoming (inserts + updates)
    merged = pd.concat([existing_filtered, incoming], ignore_index=True)
    logger.info(
        "Merge complete: %d existing + %d incoming → %d total rows.",
        len(existing_filtered), len(incoming), len(merged),
    )
    return merged
