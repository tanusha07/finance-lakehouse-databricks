import sys
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("pyspark")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import lakehouse as lh  # noqa: E402
from generate_data import generate_rows  # noqa: E402
from pyspark.sql import SparkSession, functions as F  # noqa: E402


@pytest.fixture(scope="module")
def spark():
    s = (SparkSession.builder.master("local[2]").config("spark.sql.shuffle.partitions", 4)
         .config("spark.ui.enabled", False).config("spark.sql.ansi.enabled", True).getOrCreate())
    yield s
    s.stop()


@pytest.fixture(scope="module")
def data(spark, tmp_path_factory):
    raw, truth = lh.build_raw_data(generate_rows, n_users=60)
    path = str(tmp_path_factory.mktemp("raw") / "raw.csv")
    raw.to_csv(path, index=False)
    bronze = (spark.read.schema(lh.RAW_SCHEMA).option("header", True).csv(path)
              .withColumn("source_file", F.lit("raw.csv"))
              .withColumn("ingested_at", F.current_timestamp()))
    valid, invalid = lh.split_valid_invalid(bronze)
    silver = lh.clean_transactions(valid)
    silver.createOrReplaceTempView("silver")
    return raw, truth, invalid, silver


def test_no_row_is_lost(data):
    raw, _, invalid, silver = data
    bad_ids = {r[0] for r in invalid.select("transaction_id").collect()}
    good_ids = {r[0] for r in silver.select("transaction_id").collect()}
    assert bad_ids and not bad_ids & good_ids
    assert bad_ids | good_ids == set(raw["transaction_id"])


def test_duplicates_are_removed(data):
    raw, _, _, silver = data
    assert raw["transaction_id"].duplicated().any()
    assert silver.count() == silver.select("transaction_id").distinct().count()


def test_categories_are_clean(data):
    names = {r[0] for r in data[3].select("category").distinct().collect()}
    assert names == {"Income", "Gig Income", "Rent", "Utilities", "Groceries", "Transport", "Dining", "Debt"}


def test_quality_checks_pass_on_silver_and_catch_bad_data(spark, data):
    assert set(spark.sql(lh.quality_sql("silver")).first().asDict().values()) == {0}
    data[3].union(data[3].limit(1)).createOrReplaceTempView("broken")
    assert spark.sql(lh.quality_sql("broken")).first()["duplicate_ids"] == 1


def test_gold_totals_match_silver(spark, data):
    gold = lh.gold_sql("silver")
    expected = spark.sql("SELECT SUM(amount) FROM silver WHERE txn_type='Expense'").first()[0]
    for name, column in [("gold_monthly_summary", "expenses"), ("gold_category_spend", "total_spend")]:
        assert spark.sql(gold[name]).agg(F.sum(column)).first()[0] == expected


def test_running_savings_ends_at_total_savings(spark, data):
    monthly = spark.sql(lh.gold_sql("silver")["gold_monthly_summary"]).toPandas()
    one = monthly[monthly["user_id"] == "U0001"].sort_values("month")
    assert one["running_savings"].iloc[-1] == one["net_savings"].sum()
    assert pd.isna(one["expense_change_vs_prev_month"].iloc[0])


def test_personal_ratio_beats_amount_alone(data):
    _, truth, _, silver = data
    features = lh.add_features(silver.where("txn_type='Expense'").toPandas())
    assert not set(features["category"]) & set(lh.EXCLUDED_CATEGORIES)
    f1 = {}
    for name, cols in {"amount": ["amount"], "ratio": ["ratio_to_typical"]}.items():
        s = lh.score(lh.detect_anomalies(features, cols), features["transaction_id"], truth["transaction_id"])
        f1[name] = s["precision"] + s["recall"]
    assert f1["ratio"] > f1["amount"]
