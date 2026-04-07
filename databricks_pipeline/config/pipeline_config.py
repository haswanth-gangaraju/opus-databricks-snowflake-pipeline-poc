"""Centralised pipeline configuration for the Databricks–Snowflake medallion pipeline."""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class LayerConfig:
    """Configuration for a single medallion layer."""
    table_name: str
    delta_path: str
    partition_cols: list = field(default_factory=list)
    merge_key: str = "id"
    enable_schema_evolution: bool = True


@dataclass
class PipelineConfig:
    """Top-level pipeline configuration."""

    # Layer paths (local mock; in production these are ADLS Gen2 paths)
    bronze_base: str = "delta_tables/bronze"
    silver_base: str = "delta_tables/silver"
    gold_base:   str = "delta_tables/gold"

    # Bronze layer tables
    bronze_transactions: LayerConfig = field(default_factory=lambda: LayerConfig(
        table_name="bronze_transactions",
        delta_path="delta_tables/bronze/transactions",
        partition_cols=["ingestion_date"],
        merge_key="transaction_id",
    ))
    bronze_customers: LayerConfig = field(default_factory=lambda: LayerConfig(
        table_name="bronze_customers",
        delta_path="delta_tables/bronze/customers",
        partition_cols=[],
        merge_key="customer_id",
    ))

    # Silver layer tables
    silver_transactions: LayerConfig = field(default_factory=lambda: LayerConfig(
        table_name="silver_transactions",
        delta_path="delta_tables/silver/transactions",
        partition_cols=["event_date"],
        merge_key="transaction_id",
    ))
    silver_customers: LayerConfig = field(default_factory=lambda: LayerConfig(
        table_name="silver_customers",
        delta_path="delta_tables/silver/customers",
        partition_cols=[],
        merge_key="customer_id",
    ))

    # Gold layer tables
    gold_transaction_summary: LayerConfig = field(default_factory=lambda: LayerConfig(
        table_name="gold_transaction_summary",
        delta_path="delta_tables/gold/transaction_summary",
        partition_cols=["summary_date"],
        merge_key="summary_key",
    ))
    gold_customer_360: LayerConfig = field(default_factory=lambda: LayerConfig(
        table_name="gold_customer_360",
        delta_path="delta_tables/gold/customer_360",
        partition_cols=[],
        merge_key="customer_id",
    ))

    # Drift detection thresholds
    psi_alert_threshold: float = 0.2
    psi_warning_threshold: float = 0.1

    # Processing settings
    batch_size: int = 10_000
    max_retries: int = 3
    checkpoint_interval: int = 5

    # Snowflake connection (populated from environment/secrets in production)
    snowflake_account: Optional[str] = None
    snowflake_database: str = "ANALYTICS_DB"
    snowflake_schema: str = "MARTS"
    snowflake_warehouse: str = "TRANSFORM_WH"
    snowflake_role: str = "TRANSFORMER"


# Default config instance
DEFAULT_CONFIG = PipelineConfig()
