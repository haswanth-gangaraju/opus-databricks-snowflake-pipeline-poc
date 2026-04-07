"""Tests for Bronze Layer Ingestion (15 tests)."""

import pytest
import pandas as pd

from databricks_pipeline.ingest.bronze_ingestion import (
    ingest_transactions,
    ingest_customers,
    get_schema_columns,
    BronzeIngestionError,
    TRANSACTION_SCHEMA,
    CUSTOMER_SCHEMA,
)


class TestIngestTransactions:

    def test_returns_dataframe(self, raw_transactions):
        result = ingest_transactions(raw_transactions)
        assert isinstance(result, pd.DataFrame)

    def test_row_count_preserved(self, raw_transactions):
        result = ingest_transactions(raw_transactions)
        assert len(result) == len(raw_transactions)

    def test_ingestion_metadata_columns_added(self, raw_transactions):
        result = ingest_transactions(raw_transactions)
        for col in ["_ingestion_timestamp", "_ingestion_date", "_source_system", "_is_deleted"]:
            assert col in result.columns, f"Missing metadata column: {col}"

    def test_is_deleted_false(self, raw_transactions):
        result = ingest_transactions(raw_transactions)
        assert result["_is_deleted"].all() == False

    def test_source_system_set(self, raw_transactions):
        result = ingest_transactions(raw_transactions, source_name="test_src")
        assert (result["_source_system"] == "test_src").all()

    def test_deduplication_on_transaction_id(self):
        df = pd.DataFrame({
            "transaction_id":    ["TXN-001", "TXN-001"],
            "customer_id":       ["C1", "C1"],
            "amount":            [100.0, 200.0],
            "currency":          ["GBP", "GBP"],
            "transaction_type":  ["purchase", "purchase"],
            "merchant_category": ["retail", "retail"],
            "event_timestamp":   ["2024-01-01T10:00:00", "2024-01-01T11:00:00"],
            "source_system":     ["a", "a"],
        })
        result = ingest_transactions(df)
        assert len(result) == 1

    def test_empty_dataframe_raises(self):
        with pytest.raises(BronzeIngestionError):
            ingest_transactions(pd.DataFrame())

    def test_none_raises(self):
        with pytest.raises(BronzeIngestionError):
            ingest_transactions(None)

    def test_missing_column_raises(self, raw_transactions):
        df = raw_transactions.drop(columns=["amount"])
        with pytest.raises(ValueError):
            ingest_transactions(df)

    def test_amount_cast_to_float(self, raw_transactions):
        raw_transactions["amount"] = raw_transactions["amount"].astype(str)
        result = ingest_transactions(raw_transactions)
        assert result["amount"].dtype in [float, "float64"]

    def test_no_null_transaction_ids_in_output(self, raw_transactions):
        result = ingest_transactions(raw_transactions)
        assert result["transaction_id"].isna().sum() == 0

    def test_null_transaction_id_raises(self):
        df = pd.DataFrame({
            "transaction_id":    [None],
            "customer_id":       ["C1"],
            "amount":            [100.0],
            "currency":          ["GBP"],
            "transaction_type":  ["purchase"],
            "merchant_category": ["retail"],
            "event_timestamp":   ["2024-01-01T10:00:00"],
            "source_system":     ["a"],
        })
        with pytest.raises(BronzeIngestionError):
            ingest_transactions(df)


class TestIngestCustomers:

    def test_returns_dataframe(self, raw_customers):
        result = ingest_customers(raw_customers)
        assert isinstance(result, pd.DataFrame)

    def test_row_count_preserved(self, raw_customers):
        result = ingest_customers(raw_customers)
        assert len(result) == len(raw_customers)

    def test_metadata_added(self, raw_customers):
        result = ingest_customers(raw_customers)
        assert "_ingestion_timestamp" in result.columns


class TestGetSchemaColumns:

    def test_transactions_columns(self):
        cols = get_schema_columns("transactions")
        assert "transaction_id" in cols
        assert "amount" in cols

    def test_customers_columns(self):
        cols = get_schema_columns("customers")
        assert "customer_id" in cols

    def test_unknown_entity_raises(self):
        with pytest.raises(ValueError):
            get_schema_columns("invoices")
