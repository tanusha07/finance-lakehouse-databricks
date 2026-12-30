# Finance Lakehouse on Databricks

The upgraded version of my [Personal Finance Analytics Pipeline](https://github.com/tanusha07/personal-finance-analytics-pipeline), rebuilt as a lakehouse: 500 fake users and about 227,000 raw rows, instead of one user and 437 rows. All data is synthetic.

```
CSV files in a volume -> bronze -> silver -> gold_monthly_summary, gold_category_spend
                          (raw)    (clean) -> gold_anomalies (Isolation Forest, MLflow)
                                      |
                                      +----> quarantine_transactions (bad rows and the reason)
```

| Original version | Databricks version |
|---|---|
| PostgreSQL tables | Delta tables in Unity Catalog |
| Clear the table, then reload everything | Auto Loader reads new files only; `MERGE` prevents duplicates |
| Airflow DAG in Docker | Databricks job (`databricks.yml`) |
| pandas cleaning | PySpark cleaning, quality checks, quarantine table |
| Anomalies from amount only | Amount compared with the user's normal spend, tracked in MLflow |

## Run it

1. In Databricks, choose **Workspace > Create > Git folder** and paste this repository's URL.
2. Open `notebooks` and run the notebooks in order, 00 to 04, on serverless compute.

Or deploy it as a job with the Databricks CLI, from this folder: `databricks bundle deploy`, then `databricks bundle run finance_lakehouse`.

## Tests

The data generator (`src/generate_data.py`) comes from the original project. The new logic is in `src/lakehouse.py`, so it can be tested without Databricks (needs Java 17 or newer):

```bash
pip install -r requirements-dev.txt
pytest
```

## Anomaly results

Spending spikes (4 to 8 times the normal amount) are added to the fake data on purpose, so the model can be scored:

| Model input | Precision | Recall |
|---|---|---|
| Amount only | 0.92 | 0.89 |
| Amount / user's typical spend | 1.00 | 0.95 |

These are artificial spikes, and the model is told roughly how many to expect. Real spending would be harder.
