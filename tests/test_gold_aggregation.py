"""Tests for Gold Layer Aggregation (16 tests)."""

import pytest
import pandas as pd

from databricks_pipeline.transform.gold_aggregation import (
    build_transaction_summary,
    build_customer_360,
    incremental_merge,
    GoldAggregationError,
)


class TestBuildTransactionSummary:

    def test_returns_dataframe(self, silver_transactions):
        result = build_transaction_summary(silver_transactions)
        assert isinstance(result, pd.DataFrame)

    def test_required_output_columns(self, silver_transactions):
        result = build_transaction_summary(silver_transactions)
        for col in ["summary_date", "customer_id", "transaction_type",
                    "transaction_count", "total_amount", "avg_amount",
                    "max_amount", "summary_key", "_gold_processed_at"]:
            assert col in result.columns, f"Missing column: {col}"

    def test_transaction_count_correct(self, silver_transactions):
        result = build_transaction_summary(silver_transactions)
        total_original = len(silver_transactions)
        total_in_gold  = result["transaction_count"].sum()
        assert total_in_gold == total_original

    def test_total_amount_rounded(self, silver_transactions):
        result = build_transaction_summary(silver_transactions)
        assert (result["total_amount"] == result["total_amount"].round(2)).all()

    def test_summary_key_unique(self, silver_transactions):
        result = build_transaction_summary(silver_transactions)
        assert result["summary_key"].is_unique

    def test_empty_raises(self):
        with pytest.raises(GoldAggregationError):
            build_transaction_summary(pd.DataFrame())

    def test_none_raises(self):
        with pytest.raises(GoldAggregationError):
            build_transaction_summary(None)

    def test_missing_column_raises(self, silver_transactions):
        df = silver_transactions.drop(columns=["event_date"])
        with pytest.raises(GoldAggregationError):
            build_transaction_summary(df)

    def test_high_value_count_present(self, silver_transactions):
        result = build_transaction_summary(silver_transactions)
        assert "high_value_count" in result.columns

    def test_gold_metadata_added(self, silver_transactions):
        result = build_transaction_summary(silver_transactions)
        assert result["_gold_processed_at"].notna().all()


class TestBuildCustomer360:

    def test_returns_dataframe(self, silver_transactions, silver_customers):
        result = build_customer_360(silver_transactions, silver_customers)
        assert isinstance(result, pd.DataFrame)

    def test_customer_ids_match(self, silver_transactions, silver_customers):
        result = build_customer_360(silver_transactions, silver_customers)
        txn_customers = set(silver_transactions["customer_id"].unique())
        c360_customers = set(result["customer_id"].unique())
        assert c360_customers == txn_customers

    def test_total_spend_positive(self, silver_transactions, silver_customers):
        result = build_customer_360(silver_transactions, silver_customers)
        assert (result["total_spend"] >= 0).all()

    def test_days_since_last_txn_non_negative(self, silver_transactions, silver_customers):
        result = build_customer_360(silver_transactions, silver_customers)
        assert (result["days_since_last_transaction"] >= 0).all()

    def test_empty_transactions_raises(self, silver_customers):
        with pytest.raises(GoldAggregationError):
            build_customer_360(pd.DataFrame(), silver_customers)

    def test_empty_customers_raises(self, silver_transactions):
        with pytest.raises(GoldAggregationError):
            build_customer_360(silver_transactions, pd.DataFrame())


class TestIncrementalMerge:

    def test_none_existing_returns_incoming(self, silver_transactions):
        gold_df = build_transaction_summary(silver_transactions)
        result = incremental_merge(None, gold_df, "summary_key")
        assert len(result) == len(gold_df)

    def test_new_rows_appended(self, silver_transactions):
        gold_df = build_transaction_summary(silver_transactions)
        first_half  = gold_df.head(1)
        second_half = gold_df.tail(len(gold_df) - 1) if len(gold_df) > 1 else gold_df
        merged = incremental_merge(first_half, second_half, "summary_key")
        assert len(merged) >= len(first_half)
