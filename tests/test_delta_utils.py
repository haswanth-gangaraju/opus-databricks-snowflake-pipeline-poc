"""Tests for Delta Lake utility helpers (12 tests)."""

import pytest
import pandas as pd
import tempfile
import os

from databricks_pipeline.utils.delta_utils import (
    check_schema_compatibility,
    write_delta_table,
    read_delta_table,
    optimize_delta_table,
    get_table_stats,
    DeltaUtilsError,
)


@pytest.fixture
def sample_df():
    return pd.DataFrame({
        "id":     ["A", "B", "C"],
        "value":  [1.0, 2.0, 3.0],
        "label":  ["x", "y", "z"],
    })


class TestCheckSchemaCompatibility:

    def test_identical_schemas_compatible(self, sample_df):
        result = check_schema_compatibility(sample_df, sample_df.copy(), key_columns=["id"])
        assert result["compatible"] is True
        assert result["added_columns"] == []
        assert result["removed_columns"] == []

    def test_added_column_detected(self, sample_df):
        incoming = sample_df.copy()
        incoming["new_col"] = 999
        result = check_schema_compatibility(sample_df, incoming, key_columns=["id"])
        assert "new_col" in result["added_columns"]
        assert result["compatible"] is True

    def test_removed_column_detected(self, sample_df):
        incoming = sample_df.drop(columns=["label"])
        result = check_schema_compatibility(sample_df, incoming, key_columns=["id"])
        assert "label" in result["removed_columns"]
        assert result["compatible"] is False

    def test_missing_key_column_incompatible(self, sample_df):
        incoming = sample_df.drop(columns=["id"])
        result = check_schema_compatibility(sample_df, incoming, key_columns=["id"])
        assert result["compatible"] is False
        assert result["key_columns_present"] is False

    def test_type_change_detected(self, sample_df):
        incoming = sample_df.copy()
        incoming["value"] = incoming["value"].astype(str)
        result = check_schema_compatibility(sample_df, incoming, key_columns=["id"])
        assert "value" in result["type_changes"]


class TestWriteReadDeltaTable:

    def test_write_and_read_roundtrip(self, sample_df, tmp_path):
        path = str(tmp_path / "test_table")
        write_delta_table(sample_df, path)
        result = read_delta_table(path)
        assert result is not None
        assert len(result) == len(sample_df)

    def test_read_nonexistent_returns_none(self, tmp_path):
        path = str(tmp_path / "missing")
        result = read_delta_table(path)
        assert result is None

    def test_append_mode_adds_rows(self, sample_df, tmp_path):
        path = str(tmp_path / "append_table")
        write_delta_table(sample_df, path, mode="overwrite")
        write_delta_table(sample_df, path, mode="append")
        result = read_delta_table(path)
        assert len(result) == len(sample_df) * 2


class TestOptimizeDeltaTable:

    def test_optimize_returns_stats(self, sample_df, tmp_path):
        path = str(tmp_path / "opt_table")
        write_delta_table(sample_df, path)
        result = optimize_delta_table(path)
        assert result["optimized"] is True
        assert "rows_before" in result

    def test_optimize_missing_table(self, tmp_path):
        result = optimize_delta_table(str(tmp_path / "missing"))
        assert result["optimized"] is False


class TestGetTableStats:

    def test_basic_stats(self, sample_df):
        stats = get_table_stats(sample_df, key_col="id")
        assert stats["row_count"] == 3
        assert stats["null_keys"] == 0
        assert stats["duplicate_keys"] == 0

    def test_empty_df(self):
        stats = get_table_stats(pd.DataFrame(), key_col="id")
        assert stats["row_count"] == 0
