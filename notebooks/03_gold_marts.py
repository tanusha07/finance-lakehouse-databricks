# Databricks notebook source
# MAGIC %md
# MAGIC # 3. Gold: tables ready for a dashboard
# MAGIC Monthly summary per user and spending by category, using SQL window functions (`LAG`, running `SUM`, `RANK`).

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

for name, query in lh.gold_sql(f"{base}.silver_transactions").items():
    spark.sql(f"CREATE OR REPLACE TABLE {base}.{name} AS {query}")
    print(name, spark.table(f"{base}.{name}").count())

# COMMAND ----------

display(spark.sql(f"SELECT * FROM {base}.gold_monthly_summary WHERE user_id = 'U0001' ORDER BY month"))

# COMMAND ----------

display(spark.sql(f"SELECT * FROM {base}.gold_category_spend ORDER BY month, spend_rank"))
