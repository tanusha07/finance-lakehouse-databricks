# Databricks notebook source
# MAGIC %md
# MAGIC # 4. Find unusual spending, tracked with MLflow
# MAGIC Compares two versions of the model: amount only (the original project) and amount compared with what that user normally spends in that category.

# COMMAND ----------

# MAGIC %pip install -q scikit-learn mlflow

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import os, sys
sys.path.insert(0, os.path.abspath("../src"))
import lakehouse as lh

dbutils.widgets.text("catalog", "workspace")
dbutils.widgets.text("schema", "finance_lakehouse")
catalog, schema = dbutils.widgets.get("catalog"), dbutils.widgets.get("schema")
base = f"{catalog}.{schema}"
volume = f"/Volumes/{catalog}/{schema}/raw"

# COMMAND ----------

import mlflow

expenses = spark.sql(f"""
    SELECT transaction_id, user_id, txn_date, category, description, amount
    FROM {base}.silver_transactions WHERE txn_type = 'Expense'
""").toPandas()
true_ids = [r[0] for r in spark.table(f"{base}.injected_spikes").collect()]
features = lh.add_features(expenses)

results = {}
for name, columns in {"amount_only": ["amount"], "ratio_to_typical": ["ratio_to_typical"]}.items():
    with mlflow.start_run(run_name=name):
        flags = lh.detect_anomalies(features, columns)
        metrics = lh.score(flags, features["transaction_id"], true_ids)
        mlflow.log_params({"features": ",".join(columns), "contamination": 0.005, "model": "IsolationForest"})
        mlflow.log_metrics(metrics)
        results[name] = (flags, metrics)
        print(name, metrics)

# COMMAND ----------

flagged = features[results["ratio_to_typical"][0]]
spark.createDataFrame(flagged).write.mode("overwrite").saveAsTable(f"{base}.gold_anomalies")
display(spark.sql(f"SELECT * FROM {base}.gold_anomalies ORDER BY ratio_to_typical DESC LIMIT 20"))
