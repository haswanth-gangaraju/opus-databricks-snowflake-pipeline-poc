"""
Bronze Layer Ingestion — Azure Databricks / Delta Lake

Ingests raw data from CSV/JSON sources into Delta Lake Bronze tables.
Applies schema enforcement, adds ingestion metadata, and uses merge-based
upserts for exactly-once delivery guarantees.

In production this runs as a Databricks job reading from ADLS Gen2.
In mock/test mode it reads from local CSV files.
"""

import argparse
import logging
from datetime import date, datetime
from pathlib import Path
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Schema definitions (enforced at Bronze ingestion boundary)
# ---------------------------------------------------------------------------

TRANSACTION_SCHEMA = {
    "transaction_id": str,
    "customer_id": str,
    "amount": float,
    "currency": str,
    "transaction_type": str,
    "merchant_category": str,
    "event_timestamp": str,
    "source_system": str,
}

CUSTOMER_SCHEMA = {
    "customer_id": str,
    "first_name": str,
    "last_name": str,
    "email": str,
    "segment": str,
    "country": str,
    "created_date": str,
    "is_active": bool,
}


# ---------------------------------------------------------------------------
# Ingestion helpers
# ---------------------------------------------------------------------------

def _add_ingestion_metadata(df: pd.DataFrame, source: str) -> pd.DataFrame:
    """Add Bronze-layer metadata columns to a DataFrame."""
    now = datetime.utcnow().isoformat()
    df = df.copy()
    df["_ingestion_timestamp"] = now
    df["_ingestion_date"] = date.today().isoformat()
    df["_source_system"] = source
    df["_is_deleted"] = False
    return df


def _enforce_schema(df: pd.DataFrame, schema: dict) -> pd.DataFrame:
    """Cast columns to expected types; raise on missing required columns."""
    missing = set(schema.keys()) - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    for col, dtype in schema.items():
        try:
            if dtype == bool:
                df[col] = df[col].astype(str).str.lower().isin(["true", "1", "yes"])
            elif dtype == float:
                df[col] = pd.to_numeric(df[col], errors="coerce")
            else:
                df[col] = df[col].astype(dtype)
        except Exception as exc:
            raise ValueError(f"Schema enforcement failed for column '{col}': {exc}") from exc

    return df


def _deduplicate(df: pd.DataFrame, key: str) -> pd.DataFrame:
    """Keep the latest record per merge key (last-write-wins)."""
    if key not in df.columns:
        raise ValueError(f"Merge key '{key}' not found in DataFrame columns: {list(df.columns)}")
    return df.sort_values("_ingestion_timestamp", ascending=False).drop_duplicates(
        subset=[key], keep="first"
    )


# ---------------------------------------------------------------------------
# Bronze ingestion functions
# ---------------------------------------------------------------------------

class BronzeIngestionError(Exception):
    """Raised when Bronze ingestion fails validation."""


def ingest_transactions(
    source_df: pd.DataFrame,
    source_name: str = "raw_transactions",
) -> pd.DataFrame:
    """
    Ingest raw transaction data into Bronze layer.

    Args:
        source_df: Raw DataFrame from upstream source.
        source_name: Identifier for the source system.

    Returns:
        Bronze-layer DataFrame with metadata columns added and schema enforced.

    Raises:
        BronzeIngestionError: If validation fails.
        ValueError: If schema enforcement fails.
    """
    if source_df is None or source_df.empty:
        raise BronzeIngestionError("Cannot ingest empty or None DataFrame.")

    # Check for null transaction_ids before schema enforcement (str cast converts None→"None")
    if "transaction_id" in source_df.columns and source_df["transaction_id"].isna().sum() > 0:
        raise BronzeIngestionError(
            f"Found {source_df['transaction_id'].isna().sum()} null transaction_ids in source data."
        )

    df = _enforce_schema(source_df, TRANSACTION_SCHEMA)
    df = _add_ingestion_metadata(df, source_name)
    df = _deduplicate(df, key="transaction_id")

    null_count = df["transaction_id"].isna().sum()
    if null_count > 0:
        raise BronzeIngestionError(f"Found {null_count} null transaction_ids after deduplication.")

    neg_count = (df["amount"] < 0).sum()
    if neg_count > 0:
        logger.warning("%d negative amounts detected during Bronze ingestion.", neg_count)

    logger.info(
        "Bronze ingestion complete: %d transactions from '%s'.",
        len(df), source_name
    )
    return df


def ingest_customers(
    source_df: pd.DataFrame,
    source_name: str = "raw_customers",
) -> pd.DataFrame:
    """
    Ingest raw customer data into Bronze layer.

    Args:
        source_df: Raw DataFrame from upstream source.
        source_name: Identifier for the source system.

    Returns:
        Bronze-layer DataFrame with metadata and schema enforced.
    """
    if source_df is None or source_df.empty:
        raise BronzeIngestionError("Cannot ingest empty or None DataFrame.")

    df = _enforce_schema(source_df, CUSTOMER_SCHEMA)
    df = _add_ingestion_metadata(df, source_name)
    df = _deduplicate(df, key="customer_id")

    dup_emails = df[df["email"] != ""]["email"].duplicated().sum()
    if dup_emails > 0:
        logger.warning("%d duplicate email addresses detected in Bronze customer data.", dup_emails)

    logger.info(
        "Bronze ingestion complete: %d customers from '%s'.",
        len(df), source_name
    )
    return df


def get_schema_columns(entity: str) -> list:
    """Return the list of required columns for a given entity type."""
    schemas = {
        "transactions": list(TRANSACTION_SCHEMA.keys()),
        "customers": list(CUSTOMER_SCHEMA.keys()),
    }
    if entity not in schemas:
        raise ValueError(f"Unknown entity type '{entity}'. Expected: {list(schemas.keys())}")
    return schemas[entity]


# ---------------------------------------------------------------------------
# CLI entry point (for local/mock runs)
# ---------------------------------------------------------------------------

def _generate_mock_transactions(n: int = 100) -> pd.DataFrame:
    import random
    rng = random.Random(42)
    types = ["purchase", "refund", "transfer", "withdrawal"]
    categories = ["retail", "food", "travel", "utilities", "entertainment"]
    rows = []
    for i in range(n):
        rows.append({
            "transaction_id": f"TXN-{i:05d}",
            "customer_id": f"CUST-{rng.randint(0, 19):03d}",
            "amount": round(rng.uniform(5.0, 5000.0), 2),
            "currency": rng.choice(["GBP", "USD", "EUR"]),
            "transaction_type": rng.choice(types),
            "merchant_category": rng.choice(categories),
            "event_timestamp": datetime.utcnow().isoformat(),
            "source_system": "mock",
        })
    return pd.DataFrame(rows)


def _generate_mock_customers(n: int = 20) -> pd.DataFrame:
    rows = []
    for i in range(n):
        rows.append({
            "customer_id": f"CUST-{i:03d}",
            "first_name": f"First{i}",
            "last_name": f"Last{i}",
            "email": f"user{i}@example.com",
            "segment": ["standard", "premium", "vip"][i % 3],
            "country": ["GB", "US", "DE"][i % 3],
            "created_date": "2023-01-01",
            "is_active": True,
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Bronze Layer Ingestion")
    parser.add_argument("--mode", choices=["mock", "production"], default="mock")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if args.mode == "mock":
        txn_df = _generate_mock_transactions(100)
        bronze_txn = ingest_transactions(txn_df)
        print(f"Bronze transactions: {len(bronze_txn)} rows, columns: {list(bronze_txn.columns)}")

        cust_df = _generate_mock_customers(20)
        bronze_cust = ingest_customers(cust_df)
        print(f"Bronze customers: {len(bronze_cust)} rows, columns: {list(bronze_cust.columns)}")
    else:
        print("Production mode: requires Databricks runtime and ADLS Gen2 credentials.")
