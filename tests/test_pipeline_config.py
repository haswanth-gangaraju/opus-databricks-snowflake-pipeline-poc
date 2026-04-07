"""Tests for pipeline configuration (7 tests)."""

import pytest
from databricks_pipeline.config.pipeline_config import (
    PipelineConfig,
    LayerConfig,
    DEFAULT_CONFIG,
)


class TestPipelineConfig:

    def test_default_config_created(self):
        assert DEFAULT_CONFIG is not None

    def test_bronze_base_path(self):
        assert "bronze" in DEFAULT_CONFIG.bronze_base

    def test_silver_base_path(self):
        assert "silver" in DEFAULT_CONFIG.silver_base

    def test_gold_base_path(self):
        assert "gold" in DEFAULT_CONFIG.gold_base

    def test_psi_alert_threshold(self):
        assert DEFAULT_CONFIG.psi_alert_threshold == 0.2

    def test_layer_configs_present(self):
        assert DEFAULT_CONFIG.bronze_transactions is not None
        assert DEFAULT_CONFIG.silver_transactions is not None
        assert DEFAULT_CONFIG.gold_transaction_summary is not None

    def test_snowflake_defaults(self):
        assert DEFAULT_CONFIG.snowflake_database == "ANALYTICS_DB"
        assert DEFAULT_CONFIG.snowflake_warehouse == "TRANSFORM_WH"
