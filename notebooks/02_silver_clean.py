# Databricks notebook source
# MAGIC %md
# MAGIC # 2. Silver: clean, remove duplicates, quarantine bad rows
# MAGIC Good rows are merged on `transaction_id`. Bad rows are kept in a separate table with the reason.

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

valid, invalid = lh.split_valid_invalid(spark.table(f"{base}.bronze_transactions"))
invalid.write.mode("overwrite").saveAsTable(f"{base}.quarantine_transactions")

clean = lh.clean_transactions(valid)
clean.limit(0).write.mode("ignore").saveAsTable(f"{base}.silver_transactions")
clean.createOrReplaceTempView("clean_updates")
display(spark.sql(lh.merge_sql(f"{base}.silver_transactions", "clean_updates")))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Quality checks
# MAGIC The job stops here if any check fails, so bad data never reaches the gold tables.

# COMMAND ----------

checks = spark.sql(lh.quality_sql(f"{base}.silver_transactions")).first().asDict()
print(checks)
failed = {name: n for name, n in checks.items() if n}
if failed:
    raise ValueError(f"Quality checks failed: {failed}")

# COMMAND ----------

display(spark.sql(f"SELECT reject_reason, COUNT(*) AS n FROM {base}.quarantine_transactions GROUP BY reject_reason"))
