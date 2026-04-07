"""Shared pytest fixtures for Databricks–Snowflake medallion pipeline tests."""

import pytest
import pandas as pd
from datetime import datetime


@pytest.fixture
def raw_transactions():
    """Minimal valid raw transaction DataFrame (Bronze input)."""
    return pd.DataFrame({
        "transaction_id":   ["TXN-001", "TXN-002", "TXN-003", "TXN-004", "TXN-005"],
        "customer_id":      ["CUST-001", "CUST-002", "CUST-001", "CUST-003", "CUST-002"],
        "amount":           [100.0, 250.50, 75.0, 5100.0, 30.0],
        "currency":         ["GBP", "GBP", "USD", "GBP", "EUR"],
        "transaction_type": ["purchase", "purchase", "refund", "purchase", "transfer"],
        "merchant_category":["retail", "food", "retail", "travel", "utilities"],
        "event_timestamp":  [datetime.utcnow().isoformat()] * 5,
        "source_system":    ["mock"] * 5,
    })


@pytest.fixture
def raw_customers():
    """Minimal valid raw customer DataFrame (Bronze input)."""
    return pd.DataFrame({
        "customer_id":  ["CUST-001", "CUST-002", "CUST-003"],
        "first_name":   ["Alice", "Bob", "Charlie"],
        "last_name":    ["Smith", "Jones", "Brown"],
        "email":        ["alice@example.com", "bob@example.com", "charlie@example.com"],
        "segment":      ["premium", "standard", "vip"],
        "country":      ["GB", "GB", "US"],
        "created_date": ["2023-01-15", "2022-06-01", "2024-03-10"],
        "is_active":    [True, True, False],
    })


@pytest.fixture
def bronze_transactions(raw_transactions):
    """Bronze transactions (after ingestion)."""
    from databricks_pipeline.ingest.bronze_ingestion import ingest_transactions
    return ingest_transactions(raw_transactions)


@pytest.fixture
def bronze_customers(raw_customers):
    """Bronze customers (after ingestion)."""
    from databricks_pipeline.ingest.bronze_ingestion import ingest_customers
    return ingest_customers(raw_customers)


@pytest.fixture
def silver_transactions(bronze_transactions):
    """Silver transactions (after cleansing)."""
    from databricks_pipeline.transform.silver_cleanse import cleanse_transactions
    return cleanse_transactions(bronze_transactions)


@pytest.fixture
def silver_customers(bronze_customers):
    """Silver customers (after cleansing)."""
    from databricks_pipeline.transform.silver_cleanse import cleanse_customers
    return cleanse_customers(bronze_customers)


@pytest.fixture
def large_transactions():
    """Large transaction DataFrame for drift detection tests (100 rows)."""
    import random
    rng = random.Random(99)
    return pd.DataFrame({
        "transaction_id":   [f"TXN-{i:04d}" for i in range(100)],
        "customer_id":      [f"CUST-{rng.randint(0, 9):02d}" for _ in range(100)],
        "amount":           [round(rng.uniform(10.0, 1000.0), 2) for _ in range(100)],
        "currency":         ["GBP"] * 100,
        "transaction_type": [rng.choice(["purchase", "refund", "transfer"]) for _ in range(100)],
        "merchant_category":["retail"] * 100,
        "event_timestamp":  [datetime.utcnow().isoformat()] * 100,
        "source_system":    ["mock"] * 100,
    })
