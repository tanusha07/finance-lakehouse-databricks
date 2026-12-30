# Databricks notebook source
# MAGIC %md
# MAGIC # 1. Bronze: load the files as they are
# MAGIC Auto Loader remembers which files it has already read, so each run only picks up new ones. Everything stays as text here.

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

from pyspark.sql import functions as F

(
    spark.readStream.format("cloudFiles")
    .option("cloudFiles.format", "csv")
    .option("header", True)
    .schema(lh.RAW_SCHEMA)
    .load(f"{volume}/transactions")
    .withColumn("source_file", F.col("_metadata.file_name"))
    .withColumn("ingested_at", F.current_timestamp())
    .writeStream
    .option("checkpointLocation", f"{volume}/_checkpoints/bronze")
    .trigger(availableNow=True)
    .toTable(f"{base}.bronze_transactions")
    .awaitTermination()
)

# COMMAND ----------

display(spark.sql(f"SELECT source_file, COUNT(*) AS n FROM {base}.bronze_transactions GROUP BY source_file ORDER BY source_file"))
