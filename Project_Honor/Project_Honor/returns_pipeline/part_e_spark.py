"""Part E-2 (Unit V / CO4): PySpark DataFrame + RDD + Catalyst plan inspection."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd

from .config import OUTPUT_DIR


def run(out_dir: Path = OUTPUT_DIR) -> dict:
    # Make Spark workers use the same interpreter/venv as this script
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    from pyspark.sql import SparkSession
    from pyspark.sql import functions as F

    out_dir = Path(out_dir)
    spark = (SparkSession.builder.appName("returns23").master("local[*]")
             .config("spark.sql.shuffle.partitions", "4")
             .config("spark.ui.showConsoleProgress", "false").getOrCreate())
    spark.sparkContext.setLogLevel("WARN")
    try:
        parquet_path = out_dir / "returns.parquet"
        pd.read_csv(out_dir / "merged.csv").to_parquet(parquet_path, index=False)
        sdf = spark.read.parquet(str(parquet_path))
        sdf.printSchema()

        summary = (sdf.groupBy("category")
                   .agg(F.count("*").alias("n_returns"),
                        F.avg("worn_flag").alias("worn_rate"),
                        F.avg("amount").alias("avg_amount"))
                   .orderBy(F.desc("worn_rate")))
        summary.show()
        print("--- Catalyst plans (parsed / analysed / optimised / physical) ---")
        summary.explain(True)

        # Same aggregation with the low-level RDD API, as a cross-check
        rdd_rates = dict(
            sdf.rdd.map(lambda r: (r["category"], (1, int(r["worn_flag"]))))
               .reduceByKey(lambda a, b: (a[0] + b[0], a[1] + b[1]))
               .mapValues(lambda v: v[1] / v[0])
               .collect())
        df_rates = {r["category"]: r["worn_rate"] for r in summary.collect()}
        for cat, rate in rdd_rates.items():
            assert abs(rate - df_rates[cat]) < 1e-9, f"RDD/DataFrame mismatch: {cat}"
        print("RDD and DataFrame worn rates agree:", {k: round(v, 3) for k, v in rdd_rates.items()})

        def score_batch(batches):
            for pdf in batches:
                pdf["risk"] = (pdf["days_since_purchase"] / 45.0) * 0.5 + \
                              (pdf["amount"] / 5000.0) * 0.5
                yield pdf[["order_id", "risk"]]

        scored = sdf.mapInPandas(score_batch, schema="order_id long, risk double")
        scored.show(5)
        return {"categories": len(df_rates), "rows": sdf.count()}
    finally:
        spark.stop()
