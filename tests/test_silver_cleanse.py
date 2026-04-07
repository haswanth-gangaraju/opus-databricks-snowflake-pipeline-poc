"""Tests for Silver Layer Cleansing (18 tests)."""

import pytest
import pandas as pd

from databricks_pipeline.transform.silver_cleanse import (
    cleanse_transactions,
    cleanse_customers,
    merge_into_silver,
    SilverTransformError,
    VALID_CURRENCIES,
    VALID_TXN_TYPES,
)


class TestCleanseTransactions:

    def test_returns_dataframe(self, bronze_transactions):
        result = cleanse_transactions(bronze_transactions)
        assert isinstance(result, pd.DataFrame)

    def test_silver_metadata_added(self, bronze_transactions):
        result = cleanse_transactions(bronze_transactions)
        assert "_silver_processed_at" in result.columns
        assert "_silver_version" in result.columns

    def test_is_negative_amount_flag(self, bronze_transactions):
        bronze_transactions = bronze_transactions.copy()
        bronze_transactions.loc[0, "amount"] = -50.0
        result = cleanse_transactions(bronze_transactions)
        assert result["is_negative_amount"].any()

    def test_is_high_value_flag(self, bronze_transactions):
        bronze_transactions = bronze_transactions.copy()
        bronze_transactions.loc[0, "amount"] = 60_000.0
        result = cleanse_transactions(bronze_transactions)
        assert result["is_high_value"].any()

    def test_currency_uppercase(self, bronze_transactions):
        bronze_transactions = bronze_transactions.copy()
        bronze_transactions["currency"] = bronze_transactions["currency"].str.lower()
        result = cleanse_transactions(bronze_transactions)
        assert result["currency"].str.isupper().all()

    def test_invalid_currency_flagged(self, bronze_transactions):
        bronze_transactions = bronze_transactions.copy()
        bronze_transactions.loc[0, "currency"] = "XYZ"
        result = cleanse_transactions(bronze_transactions)
        assert result["is_invalid_currency"].any()

    def test_transaction_type_lowercase(self, bronze_transactions):
        bronze_transactions = bronze_transactions.copy()
        bronze_transactions["transaction_type"] = "PURCHASE"
        result = cleanse_transactions(bronze_transactions)
        assert (result["transaction_type"] == "purchase").all()

    def test_unknown_txn_type_flagged(self, bronze_transactions):
        bronze_transactions = bronze_transactions.copy()
        bronze_transactions.loc[0, "transaction_type"] = "mystery"
        result = cleanse_transactions(bronze_transactions)
        assert result["is_unknown_txn_type"].any()

    def test_event_date_parsed(self, bronze_transactions):
        result = cleanse_transactions(bronze_transactions)
        assert "event_date" in result.columns
        assert result["event_date"].notna().all()

    def test_empty_raises(self):
        with pytest.raises(SilverTransformError):
            cleanse_transactions(pd.DataFrame())

    def test_none_raises(self):
        with pytest.raises(SilverTransformError):
            cleanse_transactions(None)

    def test_null_amount_imputed_to_zero(self, bronze_transactions):
        bronze_transactions = bronze_transactions.copy()
        bronze_transactions.loc[0, "amount"] = None
        result = cleanse_transactions(bronze_transactions)
        assert result.loc[0, "amount"] == 0.0
        assert result.loc[0, "amount_null_imputed"] == True

    def test_all_original_rows_preserved(self, bronze_transactions):
        result = cleanse_transactions(bronze_transactions)
        assert len(result) == len(bronze_transactions)


class TestCleanseCustomers:

    def test_returns_dataframe(self, bronze_customers):
        result = cleanse_customers(bronze_customers)
        assert isinstance(result, pd.DataFrame)

    def test_segment_normalised(self, bronze_customers):
        bronze_customers = bronze_customers.copy()
        bronze_customers["segment"] = "PREMIUM"
        result = cleanse_customers(bronze_customers)
        assert (result["segment"] == "premium").all()

    def test_invalid_email_flagged(self, bronze_customers):
        bronze_customers = bronze_customers.copy()
        bronze_customers.loc[0, "email"] = "not-an-email"
        result = cleanse_customers(bronze_customers)
        assert result["is_invalid_email"].any()

    def test_empty_raises(self):
        with pytest.raises(SilverTransformError):
            cleanse_customers(pd.DataFrame())


class TestMergeIntoSilver:

    def test_none_existing_returns_incoming(self, silver_transactions):
        result = merge_into_silver(None, silver_transactions, "transaction_id")
        assert len(result) == len(silver_transactions)

    def test_merge_updates_matching_rows(self, silver_transactions):
        existing = silver_transactions.copy()
        incoming = silver_transactions.head(2).copy()
        incoming["amount"] = 9999.0
        result = merge_into_silver(existing, incoming, "transaction_id")
        assert len(result) == len(existing)
        updated = result[result["transaction_id"].isin(incoming["transaction_id"])]
        assert (updated["amount"] == 9999.0).all()

    def test_merge_inserts_new_rows(self, silver_transactions):
        existing = silver_transactions.head(3).copy()
        new_row = silver_transactions.tail(2).copy()
        result = merge_into_silver(existing, new_row, "transaction_id")
        assert len(result) == 5
