"""Transformation logic for the Databricks version of the finance pipeline.

Everything here takes and returns DataFrames (or SQL text), so it can be tested
without a Databricks workspace. The notebooks only handle reading and writing tables.
"""
import random

import pandas as pd
from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

RAW_COLUMNS = ["transaction_id", "user_id", "date", "category", "description", "amount"]
RAW_SCHEMA = ", ".join(f"{c} STRING" for c in RAW_COLUMNS)

# Large fixed payments are expected, so they are not checked for anomalies.
EXCLUDED_CATEGORIES = ["Rent", "Debt"]


# ---------- Synthetic data ----------

def build_raw_data(generate_rows, n_users=500, seed=7, dup_rate=0.01, bad_rate=0.005, spike_rate=0.005):
    """Create transactions for many fake users, with realistic problems added on purpose.

    generate_rows is the generator from the original project (one user per seed).
    Returns (raw, truth): the raw rows as text, and the ids of the injected spending spikes.
    """
    rng = random.Random(seed)
    rows, spikes = [], []
    for u in range(1, n_users + 1):
        user_id = f"U{u:04d}"
        for i, (day, category, description, amount) in enumerate(generate_rows(seed=u)):
            txn_id = f"{user_id}-{i:05d}"
            excluded = category.title() in EXCLUDED_CATEGORIES
            if amount < 0 and not excluded and rng.random() < spike_rate:
                amount = round(amount * rng.uniform(4, 8), 2)
                spikes.append(txn_id)
            row = [txn_id, user_id, day, f" {category} " if rng.random() < 0.1 else category,
                   description, str(amount)]
            if txn_id not in spikes[-1:] and rng.random() < bad_rate:
                column, value = rng.choice([(2, "not-a-date"), (5, "N/A"), (5, None)])
                row[column] = value
            rows.append(row)
            if rng.random() < dup_rate:
                rows.append(list(row))
    return pd.DataFrame(rows, columns=RAW_COLUMNS), pd.DataFrame({"transaction_id": spikes})


# ---------- Silver ----------

def split_valid_invalid(bronze: DataFrame):
    """Convert text to proper types. Rows that cannot be converted go to quarantine with a reason."""
    typed = (
        bronze
        .withColumn("txn_date", F.expr("try_cast(date AS DATE)"))
        .withColumn("signed_amount", F.expr("try_cast(amount AS DECIMAL(12,2))"))
        .withColumn(
            "reject_reason",
            F.when(F.col("transaction_id").isNull(), "missing transaction_id")
             .when(F.col("user_id").isNull(), "missing user_id")
             .when(F.col("txn_date").isNull(), "invalid date")
             .when(F.col("signed_amount").isNull(), "invalid amount")
             .when(F.col("signed_amount") == 0, "zero amount"),
        )
    )
    invalid = typed.where("reject_reason IS NOT NULL").drop("txn_date", "signed_amount")
    valid = typed.where("reject_reason IS NULL").drop("reject_reason")
    return valid, invalid


def clean_transactions(valid: DataFrame) -> DataFrame:
    """Same rules as clean_data.py (trim, title case, Income/Expense), plus one row per transaction_id."""
    newest_first = Window.partitionBy("transaction_id").orderBy(F.col("ingested_at").desc(), F.col("source_file"))
    return (
        valid
        .withColumn("rn", F.row_number().over(newest_first))
        .where("rn = 1")
        .select(
            "transaction_id",
            "user_id",
            "txn_date",
            F.initcap(F.regexp_replace(F.trim("category"), "_", " ")).alias("category"),
            F.initcap(F.trim("description")).alias("description"),
            F.abs("signed_amount").cast("decimal(12,2)").alias("amount"),
            F.when(F.col("signed_amount") > 0, "Income").otherwise("Expense").alias("txn_type"),
            "ingested_at",
        )
    )


def merge_sql(target: str, source_view: str) -> str:
    """Upsert on transaction_id, so running the job twice never creates duplicate rows."""
    return f"""
        MERGE INTO {target} AS t
        USING {source_view} AS s
        ON t.transaction_id = s.transaction_id
        WHEN MATCHED AND s.ingested_at > t.ingested_at THEN UPDATE SET *
        WHEN NOT MATCHED THEN INSERT *
    """


# ---------- Quality checks ----------

def quality_sql(silver: str) -> str:
    """Each column counts the rows that break a rule, so every value should be 0."""
    return f"""
        SELECT
            COUNT(*) - COUNT(DISTINCT transaction_id)                             AS duplicate_ids,
            COUNT_IF(txn_date IS NULL OR amount IS NULL OR user_id IS NULL)       AS missing_values,
            COUNT_IF(amount <= 0)                                                 AS non_positive_amounts,
            COUNT_IF(txn_type NOT IN ('Income', 'Expense'))                       AS unknown_types,
            IF(COUNT(*) = 0, 1, 0)                                                AS table_is_empty
        FROM {silver}
    """


# ---------- Gold ----------

def gold_sql(silver: str) -> dict:
    return {
        # Month-over-month change and running savings per user (window functions)
        "gold_monthly_summary": f"""
            WITH monthly AS (
                SELECT
                    user_id,
                    CAST(DATE_TRUNC('MONTH', txn_date) AS DATE)          AS month,
                    SUM(IF(txn_type = 'Income',  amount, 0))             AS income,
                    SUM(IF(txn_type = 'Expense', amount, 0))             AS expenses
                FROM {silver}
                GROUP BY user_id, CAST(DATE_TRUNC('MONTH', txn_date) AS DATE)
            )
            SELECT
                user_id,
                month,
                income,
                expenses,
                income - expenses                                        AS net_savings,
                ROUND(100 * (income - expenses) / NULLIF(income, 0), 1)  AS savings_rate_pct,
                expenses - LAG(expenses) OVER (PARTITION BY user_id ORDER BY month)
                                                                         AS expense_change_vs_prev_month,
                SUM(income - expenses) OVER (
                    PARTITION BY user_id ORDER BY month
                    ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)    AS running_savings
            FROM monthly
        """,
        # Which categories take the most money each month
        "gold_category_spend": f"""
            WITH totals AS (
                SELECT
                    CAST(DATE_TRUNC('MONTH', txn_date) AS DATE)          AS month,
                    category,
                    COUNT(*)                                             AS transactions,
                    SUM(amount)                                          AS total_spend
                FROM {silver}
                WHERE txn_type = 'Expense'
                GROUP BY CAST(DATE_TRUNC('MONTH', txn_date) AS DATE), category
            )
            SELECT
                *,
                ROUND(100 * total_spend / SUM(total_spend) OVER (PARTITION BY month), 1) AS pct_of_month,
                RANK() OVER (PARTITION BY month ORDER BY total_spend DESC)               AS spend_rank
            FROM totals
        """,
    }


# ---------- Anomaly detection ----------

def add_features(expenses: pd.DataFrame) -> pd.DataFrame:
    """Compare each purchase with what that user normally spends in that category."""
    df = expenses[~expenses["category"].isin(EXCLUDED_CATEGORIES)].copy()
    df["amount"] = df["amount"].astype(float)
    typical = df.groupby(["user_id", "category"])["amount"].transform("median")
    df["ratio_to_typical"] = df["amount"] / typical
    return df


def detect_anomalies(features: pd.DataFrame, columns, contamination=0.005) -> pd.Series:
    from sklearn.ensemble import IsolationForest

    model = IsolationForest(n_estimators=200, contamination=contamination, random_state=42)
    return pd.Series(model.fit_predict(features[list(columns)]) == -1, index=features.index)


def score(flags: pd.Series, ids: pd.Series, true_ids) -> dict:
    """Precision: how many flags were right. Recall: how many real spikes were found."""
    truth = ids.isin(set(true_ids))
    hits = int((flags & truth).sum())
    return {
        "precision": round(hits / max(int(flags.sum()), 1), 3),
        "recall": round(hits / max(int(truth.sum()), 1), 3),
        "flagged": int(flags.sum()),
        "true_spikes": int(truth.sum()),
    }
