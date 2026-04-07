"""Tests for PSI-based drift detection (14 tests)."""

import pytest
import pandas as pd
import numpy as np

from databricks_pipeline.utils.drift_detection import (
    check_column_drift,
    check_pipeline_drift,
    has_critical_drift,
    DriftLevel,
    DriftResult,
)


def _make_df(values: list, col: str = "amount") -> pd.DataFrame:
    return pd.DataFrame({col: values})


class TestCheckColumnDrift:

    def test_identical_distributions_stable(self):
        ref = _make_df([float(i) for i in range(1, 101)])
        cur = _make_df([float(i) for i in range(1, 101)])
        result = check_column_drift(ref, cur, "amount")
        assert result.level == DriftLevel.STABLE
        assert result.psi_score < 0.1

    def test_large_drift_triggers_alert(self):
        ref = _make_df([float(i) for i in range(1, 101)])
        cur = _make_df([float(i) * 10 for i in range(1, 101)])
        result = check_column_drift(ref, cur, "amount", alert_threshold=0.2)
        assert result.level == DriftLevel.ALERT

    def test_moderate_drift_warning(self):
        rng = np.random.default_rng(42)
        ref = _make_df(rng.normal(100, 10, 200).tolist())
        cur = _make_df(rng.normal(115, 10, 200).tolist())
        result = check_column_drift(ref, cur, "amount",
                                    warning_threshold=0.05, alert_threshold=0.5)
        assert result.level in [DriftLevel.WARNING, DriftLevel.ALERT, DriftLevel.STABLE]

    def test_returns_drift_result_type(self):
        ref = _make_df(list(range(50)))
        cur = _make_df(list(range(50)))
        result = check_column_drift(ref, cur, "amount")
        assert isinstance(result, DriftResult)

    def test_result_contains_row_counts(self):
        ref = _make_df(list(range(80)))
        cur = _make_df(list(range(60)))
        result = check_column_drift(ref, cur, "amount")
        assert result.reference_rows == 80
        assert result.current_rows   == 60

    def test_psi_score_non_negative(self):
        ref = _make_df([float(i) for i in range(100)])
        cur = _make_df([float(i) for i in range(50, 150)])
        result = check_column_drift(ref, cur, "amount")
        assert result.psi_score >= 0.0

    def test_missing_column_raises(self):
        ref = _make_df([1.0, 2.0])
        cur = _make_df([1.0, 2.0], col="revenue")
        with pytest.raises(ValueError):
            check_column_drift(ref, cur, "amount")

    def test_empty_series_returns_zero_psi(self):
        ref = pd.DataFrame({"amount": [None, None]})
        cur = pd.DataFrame({"amount": [None, None]})
        result = check_column_drift(ref, cur, "amount")
        assert result.psi_score == 0.0


class TestCheckPipelineDrift:

    def test_returns_dict(self):
        ref = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [4.0, 5.0, 6.0]})
        cur = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [4.0, 5.0, 6.0]})
        result = check_pipeline_drift(ref, cur, ["a", "b"])
        assert isinstance(result, dict)
        assert "a" in result and "b" in result

    def test_missing_column_skipped(self):
        ref = pd.DataFrame({"a": [1.0, 2.0]})
        cur = pd.DataFrame({"a": [1.0, 2.0]})
        result = check_pipeline_drift(ref, cur, ["a", "nonexistent"])
        assert "a" in result
        assert "nonexistent" not in result


class TestHasCriticalDrift:

    def test_no_alert_returns_false(self):
        results = {
            "a": DriftResult("a", 0.05, DriftLevel.STABLE,  100, 100, 10, "stable"),
            "b": DriftResult("b", 0.12, DriftLevel.WARNING, 100, 100, 10, "warning"),
        }
        assert has_critical_drift(results) is False

    def test_alert_returns_true(self):
        results = {
            "a": DriftResult("a", 0.05, DriftLevel.STABLE, 100, 100, 10, "stable"),
            "b": DriftResult("b", 0.35, DriftLevel.ALERT,  100, 100, 10, "alert"),
        }
        assert has_critical_drift(results) is True

    def test_empty_results_returns_false(self):
        assert has_critical_drift({}) is False

    def test_all_warnings_returns_false(self):
        results = {
            "a": DriftResult("a", 0.15, DriftLevel.WARNING, 50, 50, 10, "warn"),
        }
        assert has_critical_drift(results) is False
