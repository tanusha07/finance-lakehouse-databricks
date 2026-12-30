# Databricks notebook source
# MAGIC %md
# MAGIC # 0. Generate raw data
# MAGIC Creates fake transactions for 500 users, with duplicates, broken values and spending spikes added on purpose. One CSV per month lands in a Unity Catalog volume.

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

spark.sql(f"CREATE SCHEMA IF NOT EXISTS {base}")
spark.sql(f"CREATE VOLUME IF NOT EXISTS {base}.raw")

# COMMAND ----------

from generate_data import generate_rows

raw, truth = lh.build_raw_data(generate_rows)
os.makedirs(f"{volume}/transactions", exist_ok=True)

# Rows with a broken date go in their own file
for month, part in raw.groupby(raw["date"].where(raw["date"] != "not-a-date", "unknown").str[:7]):
    part.to_csv(f"{volume}/transactions/{month}.csv", index=False)

# The answer key, used only to score the anomaly model
spark.createDataFrame(truth).write.mode("overwrite").saveAsTable(f"{base}.injected_spikes")
print(f"{len(raw):,} raw rows, {len(truth):,} injected spikes")
