# Databricks–Snowflake Medallion Pipeline POC

**Role Context:** Senior Data Engineer (Azure / Databricks / Snowflake) — Opus Recruitment Solutions Ltd
**Rate:** £500–550/day outside IR35 | Location: Milton Keynes (remote-first)

A production-grade demonstration of a **Bronze → Silver → Gold medallion data pipeline** using Azure Databricks (PySpark + Delta Lake) feeding a Snowflake presentation layer, with dbt transformations, PSI-based drift detection, and comprehensive pytest test coverage.

---

## Architecture

```
Raw Data Sources (CSV / JSON / API)
        │
        ▼
┌───────────────────────────────────────────────────────────────────────┐
│  AZURE DATABRICKS (Delta Lake + PySpark)                               │
│                                                                         │
│  BRONZE layer  ─►  SILVER layer  ─►  GOLD layer (aggregated metrics)  │
│  (raw ingestion)   (cleansed)        (business-ready)                   │
└───────────────────────────────────────────────────────────────────────┘
        │
        ▼
┌───────────────────────────────────────────────────────────────────────┐
│  SNOWFLAKE (Presentation / dbt layer)                                   │
│                                                                         │
│  STAGING ─► INTERMEDIATE ─► MART (star schema)                         │
│  dbt models, tests, documentation, freshness checks                    │
└───────────────────────────────────────────────────────────────────────┘
        │
        ▼
   Analytics / BI consumers
```

---

## Components

### Azure Databricks Layer (`databricks_pipeline/`)
| Module | Description |
|--------|-------------|
| `ingest/bronze_ingestion.py` | Raw data ingestion → Delta Lake Bronze tables with schema enforcement |
| `transform/silver_cleanse.py` | Bronze → Silver: deduplication, null handling, data type coercion |
| `transform/gold_aggregation.py` | Silver → Gold: business metric aggregations, incremental updates |
| `utils/delta_utils.py` | Delta Lake helpers: OPTIMIZE, VACUUM, schema evolution, merge patterns |
| `utils/drift_detection.py` | PSI-based data drift monitoring with automated alerting |
| `config/pipeline_config.py` | Centralised pipeline configuration |

### Snowflake / dbt Layer (`dbt_snowflake/`)
| Model | Layer | Description |
|-------|-------|-------------|
| `staging/stg_transactions.sql` | Staging | Clean raw transactions from Snowflake raw schema |
| `staging/stg_customers.sql` | Staging | Customer dimension base |
| `intermediate/int_customer_metrics.sql` | Intermediate | Customer-level aggregation logic |
| `marts/mart_transaction_summary.sql` | Mart | Final presentation table — transaction KPIs by customer segment |
| `marts/mart_customer_360.sql` | Mart | Customer 360 view — lifetime value, activity, risk signals |

### CI/CD (`azure_devops/`)
| File | Description |
|------|-------------|
| `pipeline_deploy.yml` | Azure DevOps pipeline: lint → test → deploy to Databricks + Snowflake |
| `databricks_deploy.sh` | Databricks CLI deploy script for notebooks and job configs |
| `snowflake_deploy.sh` | dbt run + test script for Snowflake deployment |

---

## Quick Start

### Prerequisites
```bash
pip install -r requirements.txt
```

### Run tests
```bash
pytest tests/ -v --tb=short
```

### Run pipeline locally (mock mode)
```bash
python databricks_pipeline/ingest/bronze_ingestion.py --mode mock
python databricks_pipeline/transform/silver_cleanse.py --mode mock
python databricks_pipeline/transform/gold_aggregation.py --mode mock
```

### Run dbt transformations
```bash
cd dbt_snowflake
dbt deps
dbt run --profiles-dir .
dbt test --profiles-dir .
```

---

## Test Coverage

```
tests/
├── test_bronze_ingestion.py     (15 tests)
├── test_silver_cleanse.py       (18 tests)
├── test_gold_aggregation.py     (16 tests)
├── test_delta_utils.py          (12 tests)
├── test_drift_detection.py      (14 tests)
├── test_dbt_models.py           (10 tests)
└── test_pipeline_config.py      (7 tests)

Total: 92 tests
```

---

## Key Technical Decisions

1. **Delta Lake ACID guarantees** — all Bronze/Silver/Gold tables use Delta format with merge-based upserts for exactly-once processing
2. **Schema evolution** — Silver layer handles upstream schema changes gracefully using `mergeSchema` option
3. **Incremental processing** — Gold aggregations use watermarked incremental logic to avoid full reprocessing
4. **PSI drift detection** — Population Stability Index computed at Silver→Gold boundary; alerts fire when PSI > 0.2
5. **dbt data quality** — Every mart model has not-null, unique, and referential integrity tests
6. **Azure DevOps CI/CD** — PRs trigger full test suite; merges to main auto-deploy to Databricks + Snowflake staging

---

## Stack

| Layer | Technology |
|-------|-----------|
| Compute | Azure Databricks (simulated locally with PySpark) |
| Storage | Delta Lake (local filesystem mock) |
| Warehouse | Snowflake (mocked with DuckDB in tests) |
| Transformation | dbt |
| Orchestration | Azure Data Factory (config only) |
| CI/CD | Azure DevOps YAML pipelines |
| Testing | pytest, pyspark (local mode), duckdb |
| Drift detection | PSI (custom implementation) |
