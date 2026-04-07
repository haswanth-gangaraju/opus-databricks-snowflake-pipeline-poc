"""
Gold Layer Aggregation — Azure Databricks / Delta Lake

Transforms Silver-layer data into business-ready Gold aggregation tables.
Computes transaction KPIs by date/customer/segment and a Customer 360 view.

In production this runs incrementally via Databricks structured streaming
or scheduled Delta Live Tables pipelines.
"""

import logging
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)


class GoldAggregationError(Exception):
    """Raised when Gold aggregation fails a quality gate."""


# ---------------------------------------------------------------------------
# Gold: Transaction Summary (daily aggregations)
# ---------------------------------------------------------------------------

def build_transaction_summary(silver_txn_df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate Silver transactions into daily summary Gold table.

    Output schema:
        summary_date, customer_id, transaction_type, transaction_count,
        total_amount, avg_amount, max_amount, high_value_count,
        negative_count, _gold_processed_at

    Args:
        silver_txn_df: Output of cleanse_transactions().

    Returns:
        Gold transaction summary DataFrame.
    """
    if silver_txn_df is None or silver_txn_df.empty:
        raise GoldAggregationError("Silver transactions DataFrame is empty or None.")

    required = {"transaction_id", "customer_id", "amount",
                "transaction_type", "event_date", "is_high_value", "is_negative_amount"}
    missing = required - set(silver_txn_df.columns)
    if missing:
        raise GoldAggregationError(f"Missing required columns in Silver txn: {missing}")

    df = silver_txn_df.copy()

    agg = (
        df.groupby(["event_date", "customer_id", "transaction_type"], as_index=False)
        .agg(
            transaction_count=("transaction_id", "count"),
            total_amount=("amount", "sum"),
            avg_amount=("amount", "mean"),
            max_amount=("amount", "max"),
            high_value_count=("is_high_value", "sum"),
            negative_count=("is_negative_amount", "sum"),
        )
        .rename(columns={"event_date": "summary_date"})
    )

    agg["total_amount"]   = agg["total_amount"].round(2)
    agg["avg_amount"]     = agg["avg_amount"].round(2)
    agg["summary_key"]    = (
        agg["summary_date"].astype(str) + "_" +
        agg["customer_id"] + "_" +
        agg["transaction_type"]
    )
    agg["_gold_processed_at"] = pd.Timestamp.utcnow().isoformat()

    logger.info(
        "Gold transaction summary: %d aggregated rows from %d Silver transactions.",
        len(agg), len(df),
    )
    return agg


# ---------------------------------------------------------------------------
# Gold: Customer 360
# ---------------------------------------------------------------------------

def build_customer_360(
    silver_txn_df: pd.DataFrame,
    silver_cust_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Build Customer 360 Gold view joining transaction history with customer profile.

    Output schema:
        customer_id, segment, country, is_active, first_transaction_date,
        last_transaction_date, total_transactions, total_spend, avg_transaction_value,
        high_value_transaction_count, days_since_last_transaction, _gold_processed_at

    Args:
        silver_txn_df: Cleansed Silver transactions.
        silver_cust_df: Cleansed Silver customers.

    Returns:
        Customer 360 Gold DataFrame.
    """
    if silver_txn_df is None or silver_txn_df.empty:
        raise GoldAggregationError("Silver transactions is empty — cannot build Customer 360.")
    if silver_cust_df is None or silver_cust_df.empty:
        raise GoldAggregationError("Silver customers is empty — cannot build Customer 360.")

    # Aggregate transactions per customer
    txn_agg = (
        silver_txn_df.groupby("customer_id", as_index=False)
        .agg(
            first_transaction_date=("event_date", "min"),
            last_transaction_date=("event_date", "max"),
            total_transactions=("transaction_id", "count"),
            total_spend=("amount", "sum"),
            avg_transaction_value=("amount", "mean"),
            high_value_transaction_count=("is_high_value", "sum"),
        )
    )
    txn_agg["total_spend"]             = txn_agg["total_spend"].round(2)
    txn_agg["avg_transaction_value"]   = txn_agg["avg_transaction_value"].round(2)

    # Compute days since last transaction
    today = pd.Timestamp.utcnow().date()
    txn_agg["days_since_last_transaction"] = txn_agg["last_transaction_date"].apply(
        lambda d: (today - d).days if d else None
    )

    # Join with customer profile
    cust_cols = ["customer_id", "segment", "country", "is_active", "email_lower"]
    cust_available = [c for c in cust_cols if c in silver_cust_df.columns]
    cust_subset = silver_cust_df[cust_available].drop_duplicates(subset=["customer_id"])

    c360 = txn_agg.merge(cust_subset, on="customer_id", how="left")
    c360["_gold_processed_at"] = pd.Timestamp.utcnow().isoformat()

    logger.info("Customer 360 built: %d customers.", len(c360))
    return c360


# ---------------------------------------------------------------------------
# Incremental merge helper (simulates Delta MERGE for Gold tables)
# ---------------------------------------------------------------------------

def incremental_merge(
    existing: Optional[pd.DataFrame],
    incoming: pd.DataFrame,
    merge_key: str,
) -> pd.DataFrame:
    """
    Apply incremental update to a Gold table using a merge key.

    Simulates Delta Lake MERGE INTO for Gold aggregation tables.
    Matched rows are updated; new rows are inserted.
    """
    if existing is None or existing.empty:
        return incoming.copy()
    if incoming.empty:
        return existing.copy()

    kept = existing[~existing[merge_key].isin(incoming[merge_key])]
    result = pd.concat([kept, incoming], ignore_index=True)
    logger.info(
        "Gold incremental merge: %d kept + %d incoming → %d total.",
        len(kept), len(incoming), len(result),
    )
    return result
