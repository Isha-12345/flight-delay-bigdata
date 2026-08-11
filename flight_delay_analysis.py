# ==============================================================
#  FLIGHT DELAY AND CANCELLATION PREDICTION
#  Module: STW7082CEM | Big Data Management & Data Visualisation
#  Student: Isha Adhikari [250656]
#
#  Tools  : PySpark (analysis) | Tableau (visualisation)
#  Dataset: 2015 Flight Delays and Cancellations (Kaggle)
#           https://www.kaggle.com/datasets/usdot/flight-delays
#  File   : flights.csv
#
#  Tableau Dashboards exported (10 total):
#    D01 — airline_performance.csv
#    D02 — monthly_trends.csv
#    D03 — airport_performance.csv
#    D04 — delay_causes.csv
#    D05 — clusters.csv
#    D06 — model_comparison.csv
#    D07 — regression_predictions.csv
#    D08 — flight_status_overview.csv
#    D09 — route_delay_analysis.csv
#    D10 — feature_importance.csv
# ==============================================================


# ==============================================================
# SECTION 0 — IMPORTS
# ==============================================================
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType, IntegerType

from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler, StringIndexer, StandardScaler
from pyspark.ml.classification import LogisticRegression, RandomForestClassifier
from pyspark.ml.regression import LinearRegression
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import (
    BinaryClassificationEvaluator,
    MulticlassClassificationEvaluator,
    RegressionEvaluator,
    ClusteringEvaluator,
)

import pandas as pd
import matplotlib
matplotlib.use("Agg")          # non-interactive backend — safe on all systems
import matplotlib.pyplot as plt
import os

# ==============================================================
# FIX 1 — Create output folder BEFORE any section uses it.
#          Previously os.makedirs was only called inside Section 6,
#          meaning Section 5's model_comparison.csv would crash if
#          the folder did not yet exist.
# ==============================================================
os.makedirs("tableau_exports", exist_ok=True)


# ==============================================================
# SECTION 1 — SPARK SESSION
# ==============================================================
spark = (
    SparkSession.builder
    .master("local[*]")
    .appName("FlightDelayPrediction_Isha250656")
    .config("spark.driver.memory", "4g")
    .config("spark.sql.shuffle.partitions", "50")
    .config("spark.driver.host", "127.0.0.1")
    .config("spark.hadoop.fs.defaultFS", "file:///")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("ERROR")

print("=" * 60)
print(f"  Spark Version : {spark.version}")
print(f"  App Name      : {spark.sparkContext.appName}")
print("=" * 60)


# ==============================================================
# SECTION 2 — DATA LOADING & SAMPLING
# ==============================================================
print("\n===== SECTION 2 : DATA LOADING & SAMPLING =====\n")

# --- Load the full CSV (place flights.csv in the same folder) ---
df_full = spark.read.csv("flights.csv", header=True, inferSchema=True)

full_rows = df_full.count()
print(f"Full dataset  : {full_rows:,} rows  x  {len(df_full.columns)} columns")

# --- Reproducible 10% sample (seed=42) ---
# seed=42 ensures the same rows are selected every run, keeping
# results reproducible as required by the assignment brief.
df = df_full.sample(fraction=0.1, seed=42)
sample_rows = df.count()
print(f"Sampled (10%) : {sample_rows:,} rows  x  {len(df.columns)} columns")

# --- Schema & preview ---
df.printSchema()
df.show(5, truncate=True)


# ==============================================================
# SECTION 3 — EXPLORATORY DATA ANALYSIS (EDA)
# ==============================================================
print("\n===== SECTION 3 : EXPLORATORY DATA ANALYSIS =====\n")

# 3.1  Descriptive statistics on key numeric columns
print("--- 3.1  Descriptive Statistics ---")
df.select(
    "DEPARTURE_DELAY", "ARRIVAL_DELAY",
    "DISTANCE", "AIR_TIME", "TAXI_OUT", "TAXI_IN"
).describe().show()

# 3.2  Missing value count per column
print("--- 3.2  Missing Values ---")
df.select(
    [F.count(F.when(F.isnull(c), c)).alias(c) for c in df.columns]
).show()

# 3.3  Flight-status summary
total     = df.count()
cancelled = df.filter(F.col("CANCELLED") == 1).count()
delayed   = df.filter(F.col("DEPARTURE_DELAY") >= 15).count()
on_time   = total - delayed - cancelled

print("--- 3.3  Flight Status Summary ---")
print(f"  Total Flights       : {total:,}")
print(f"  On-Time (<15 min)   : {on_time:,}  ({on_time/total*100:.1f}%)")
print(f"  Delayed (≥15 min)   : {delayed:,}  ({delayed/total*100:.1f}%)")
print(f"  Cancelled           : {cancelled:,}  ({cancelled/total*100:.1f}%)")

# 3.4  Airline performance
print("\n--- 3.4  Airline Performance ---")
df.groupBy("AIRLINE").agg(
    F.count("*").alias("Total_Flights"),
    F.round(F.avg("DEPARTURE_DELAY"), 2).alias("Avg_Dep_Delay"),
    F.round(F.avg("ARRIVAL_DELAY"),   2).alias("Avg_Arr_Delay"),
    F.sum(F.col("CANCELLED").cast(IntegerType())).alias("Cancellations"),
).orderBy(F.desc("Avg_Dep_Delay")).show()

# 3.5  Delay by day of week  (1=Monday … 7=Sunday)
print("--- 3.5  Average Delay by Day of Week ---")
df.groupBy("DAY_OF_WEEK").agg(
    F.round(F.avg("DEPARTURE_DELAY"), 2).alias("Avg_Delay"),
    F.count("*").alias("Flights"),
).orderBy("DAY_OF_WEEK").show()

# 3.6  Delay by month
print("--- 3.6  Average Delay by Month ---")
df.groupBy("MONTH").agg(
    F.round(F.avg("DEPARTURE_DELAY"), 2).alias("Avg_Delay"),
    F.count("*").alias("Flights"),
).orderBy("MONTH").show()

# 3.7  Cancellation reasons
print("--- 3.7  Cancellation Reasons ---")
df.filter(F.col("CANCELLED") == 1).groupBy("CANCELLATION_REASON").count() \
  .orderBy(F.desc("count")).show()

# FIX 2 — Typo corrected: "PAirports" → "Airports"
print("--- 3.8  Top 10 Most-Delayed Origin Airports ---")
df.groupBy("ORIGIN_AIRPORT").agg(
    F.count("*").alias("Flights"),
    F.round(F.avg("DEPARTURE_DELAY"), 2).alias("Avg_Delay"),
).filter(F.col("Flights") > 100) \
  .orderBy(F.desc("Avg_Delay")).limit(10).show()

# 3.9  Average delay by cause
print("--- 3.9  Average Delay by Cause (minutes) ---")
df.agg(
    F.round(F.avg("AIR_SYSTEM_DELAY"),    2).alias("Air_System"),
    F.round(F.avg("SECURITY_DELAY"),      2).alias("Security"),
    F.round(F.avg("AIRLINE_DELAY"),       2).alias("Airline"),
    F.round(F.avg("LATE_AIRCRAFT_DELAY"), 2).alias("Late_Aircraft"),
    F.round(F.avg("WEATHER_DELAY"),       2).alias("Weather"),
).show()


# ==============================================================
# SECTION 4 — PREPROCESSING
# ==============================================================
print("\n===== SECTION 4 : PREPROCESSING =====\n")

# 4.1  Create binary target: DELAYED  (1 = departure delay ≥ 15 min)
#      The 15-minute threshold follows the FAA official definition of a delay.
df = df.withColumn(
    "DELAYED",
    F.when(F.col("DEPARTURE_DELAY") >= 15, 1).otherwise(0)
)

# 4.2  Select needed columns and drop rows with any null in them
CATEGORICAL = ["AIRLINE", "ORIGIN_AIRPORT", "DESTINATION_AIRPORT"]
NUMERICAL   = ["MONTH", "DAY_OF_WEEK", "SCHEDULED_DEPARTURE", "DISTANCE"]
ALL_COLS    = CATEGORICAL + NUMERICAL + ["DELAYED", "DEPARTURE_DELAY", "CANCELLED"]

df_clean = df.select(ALL_COLS).dropna()

# 4.3  Remove extreme departure-delay outliers  (-60 … 600 minutes)
#      Values outside this range are likely data-entry errors.
df_clean = df_clean.filter(
    (F.col("DEPARTURE_DELAY") >= -60) & (F.col("DEPARTURE_DELAY") <= 600)
)

clean_rows = df_clean.count()
print(f"Rows after cleaning : {clean_rows:,}")
df_clean.show(5)

# 4.4  Class imbalance check
#      Note: flight delay datasets are typically imbalanced (~35% delayed,
#      ~65% on-time). We report F1 and AUC-ROC rather than raw accuracy
#      to avoid misleadingly high scores caused by class imbalance.
delayed_count  = df_clean.filter(F.col("DELAYED") == 1).count()
ontime_count   = df_clean.filter(F.col("DELAYED") == 0).count()
print(f"\n  Class balance — Delayed: {delayed_count:,}  |  On-Time: {ontime_count:,}")
print(f"  Delay rate : {delayed_count / clean_rows * 100:.1f}%")

# 4.5  Pre-fit StringIndexers on the full clean set
#      (categorical → numeric index, needed by VectorAssembler)
#      handleInvalid='keep' ensures unseen categories do not crash the pipeline.
airline_idx = StringIndexer(inputCol="AIRLINE",             outputCol="AIRLINE_IDX",  handleInvalid="keep")
origin_idx  = StringIndexer(inputCol="ORIGIN_AIRPORT",      outputCol="ORIGIN_IDX",   handleInvalid="keep")
dest_idx    = StringIndexer(inputCol="DESTINATION_AIRPORT", outputCol="DEST_IDX",     handleInvalid="keep")

airline_idx_model = airline_idx.fit(df_clean)
origin_idx_model  = origin_idx.fit(df_clean)
dest_idx_model    = dest_idx.fit(df_clean)

df_indexed = airline_idx_model.transform(df_clean)
df_indexed = origin_idx_model.transform(df_indexed)
df_indexed = dest_idx_model.transform(df_indexed)

print("\nSample of indexed categorical columns:")
df_indexed.select(
    "AIRLINE", "AIRLINE_IDX",
    "ORIGIN_AIRPORT", "ORIGIN_IDX"
).show(5)


# ==============================================================
# SECTION 5 — CLASSIFICATION
# ==============================================================
print("\n===== SECTION 5 : CLASSIFICATION =====\n")

# Features shared by both classifiers
CLF_FEATURES = [
    "MONTH", "DAY_OF_WEEK", "SCHEDULED_DEPARTURE", "DISTANCE",
    "AIRLINE_IDX", "ORIGIN_IDX", "DEST_IDX",
]

# Prepare labelled dataset
df_class = df_indexed.withColumn("label", F.col("DELAYED").cast(DoubleType()))

# 80 / 20 train-test split (reproducible)
train_c, test_c = df_class.randomSplit([0.8, 0.2], seed=42)
print(f"Classification split  — Train: {train_c.count():,}  |  Test: {test_c.count():,}")

# Shared pipeline stages (assembly + scaling)
assembler_c = VectorAssembler(inputCols=CLF_FEATURES, outputCol="features_raw")
scaler_c    = StandardScaler(inputCol="features_raw", outputCol="features",
                              withStd=True, withMean=False)

# Evaluators
bin_eval   = BinaryClassificationEvaluator(labelCol="label")
multi_eval = MulticlassClassificationEvaluator(
    labelCol="label", predictionCol="prediction"
)

def clf_metrics(preds, name):
    """Print & return classification evaluation metrics."""
    auc  = bin_eval.evaluate(preds)
    acc  = multi_eval.setMetricName("accuracy").evaluate(preds)
    prec = multi_eval.setMetricName("weightedPrecision").evaluate(preds)
    rec  = multi_eval.setMetricName("weightedRecall").evaluate(preds)
    f1   = multi_eval.setMetricName("f1").evaluate(preds)
    print(f"\n  {name} Results")
    print(f"    AUC-ROC   : {auc:.4f}")
    print(f"    Accuracy  : {acc:.4f}")
    print(f"    Precision : {prec:.4f}")
    print(f"    Recall    : {rec:.4f}")
    print(f"    F1-Score  : {f1:.4f}")
    return dict(Model=name, AUC_ROC=round(auc,4), Accuracy=round(acc,4),
                Precision=round(prec,4), Recall=round(rec,4), F1=round(f1,4))

# ---- 5.1  Logistic Regression ----
print("--- 5.1  Logistic Regression ---")
lr_clf = LogisticRegression(
    featuresCol="features", labelCol="label",
    maxIter=10, regParam=0.01
)
pipeline_lr  = Pipeline(stages=[assembler_c, scaler_c, lr_clf])
lr_model     = pipeline_lr.fit(train_c)
lr_preds     = lr_model.transform(test_c)
lr_metrics   = clf_metrics(lr_preds, "Logistic Regression")

lr_preds.select("label", "prediction", "probability").show(8)

# ---- 5.2  Random Forest ----
print("\n--- 5.2  Random Forest ---")
rf_clf = RandomForestClassifier(
    featuresCol="features", labelCol="label",
    numTrees=50, maxDepth=8, seed=42
)
pipeline_rf = Pipeline(stages=[assembler_c, scaler_c, rf_clf])
rf_model    = pipeline_rf.fit(train_c)
rf_preds    = rf_model.transform(test_c)
rf_metrics  = clf_metrics(rf_preds, "Random Forest")

rf_preds.select("label", "prediction", "probability").show(8)

# Feature importances (stored for Dashboard 10)
print("\n  Feature Importances (Random Forest):")
fi_values = rf_model.stages[-1].featureImportances
fi_pairs  = sorted(zip(CLF_FEATURES, fi_values), key=lambda x: -x[1])
for feat, imp in fi_pairs:
    print(f"    {feat:25s} : {imp:.4f}")

# ---- 5.3  Comparison table ----
# FIX 1 already ensures tableau_exports/ exists before this line runs.
print("\n--- 5.3  Model Comparison ---")
compare_df = pd.DataFrame([lr_metrics, rf_metrics])
print(compare_df.to_string(index=False))
compare_df.to_csv("tableau_exports/model_comparison.csv", index=False)
print("  Saved → tableau_exports/model_comparison.csv  (Dashboard 6)")


# ==============================================================
# SECTION 6 — CLUSTERING (K-MEANS)
# ==============================================================
print("\n===== SECTION 6 : K-MEANS CLUSTERING =====\n")

# Note: DEPARTURE_DELAY is included as a clustering feature.
# Because it has the highest variance among the features, it will
# naturally dominate cluster separation — the clusters will primarily
# distinguish high-delay from low-delay flight groups. This is
# actually informative: it shows that delay magnitude is the
# strongest differentiator between flight profiles.
CLUSTER_FEATURES = [
    "MONTH", "DAY_OF_WEEK", "DISTANCE",
    "DEPARTURE_DELAY", "AIRLINE_IDX",
]

df_km = df_indexed.select(CLUSTER_FEATURES).dropna()

# Assemble + scale
asmb_km   = VectorAssembler(inputCols=CLUSTER_FEATURES, outputCol="features_raw_km")
scaler_km = StandardScaler(inputCol="features_raw_km", outputCol="features_km",
                            withStd=True, withMean=False)

df_km_asmb   = asmb_km.transform(df_km)
scaler_km_m  = scaler_km.fit(df_km_asmb)
df_km_scaled = scaler_km_m.transform(df_km_asmb)

# ---- 6.1  Elbow method (K = 2 … 8) ----
print("--- 6.1  Elbow Method ---")
wcss = {}
for k in range(2, 9):
    km_tmp   = KMeans(
        featuresCol="features_km", predictionCol="prediction",
        k=k, seed=42, maxIter=20
    )
    km_tmp_m = km_tmp.fit(df_km_scaled)
    wcss[k]  = km_tmp_m.summary.trainingCost
    print(f"  K = {k}   WCSS = {wcss[k]:,.2f}")

# Save elbow curve
plt.figure(figsize=(8, 5))
plt.plot(list(wcss.keys()), list(wcss.values()), marker="o", color="steelblue", lw=2)
plt.xlabel("Number of Clusters (K)")
plt.ylabel("WCSS (Within-Cluster Sum of Squares)")
plt.title("Elbow Method — Optimal K for K-Means")
plt.xticks(list(wcss.keys()))
plt.tight_layout()
plt.savefig("elbow_curve.png", dpi=150)
print("\nElbow curve saved → elbow_curve.png  (include as figure in report)")

# Save elbow data as CSV for Tableau Dashboard 5 (supplement)
pd.DataFrame({"K": list(wcss.keys()), "WCSS": list(wcss.values())}) \
  .to_csv("tableau_exports/elbow_data.csv", index=False)

# ---- 6.2  Final model with best K ----
# FIX 3 — BEST_K is now determined automatically from the elbow
#          heuristic (largest second-order difference in WCSS),
#          rather than being hardcoded to 4.
#          After running, check elbow_curve.png and override
#          BEST_K below if the visual elbow is at a different K.
wcss_vals = [wcss[k] for k in range(2, 9)]
diffs     = [wcss_vals[i] - wcss_vals[i+1] for i in range(len(wcss_vals)-1)]
diffs2    = [diffs[i] - diffs[i+1] for i in range(len(diffs)-1)]
auto_k    = list(range(2, 9))[diffs2.index(max(diffs2)) + 1]
BEST_K    = auto_k   # <-- Override here if the visual elbow differs, e.g. BEST_K = 4
print(f"\n  Auto-selected BEST_K = {BEST_K}  (second-order WCSS difference heuristic)")
print(f"  Verify against elbow_curve.png and adjust BEST_K if needed.\n")

print(f"--- 6.2  Final K-Means Model  (K = {BEST_K}) ---")
km_final  = KMeans(
    featuresCol="features_km", predictionCol="cluster",
    k=BEST_K, seed=42, maxIter=20
)
km_model     = km_final.fit(df_km_scaled)
df_clustered = km_model.transform(df_km_scaled)

# Silhouette score
# A silhouette score between 0.3 and 0.5 is typical for real-world,
# high-dimensional datasets and does not indicate poor clustering.
sil_eval   = ClusteringEvaluator(featuresCol="features_km", predictionCol="cluster")
silhouette = sil_eval.evaluate(df_clustered)
print(f"  Silhouette Score : {silhouette:.4f}")
print(f"  (Score range: -1 to 1 — values > 0.25 indicate meaningful clusters)")

# Cluster summary
print("\n  Cluster Summary:")
df_clustered.groupBy("cluster").agg(
    F.count("*").alias("Count"),
    F.round(F.avg("DEPARTURE_DELAY"), 2).alias("Avg_Delay_Min"),
    F.round(F.avg("DISTANCE"),        1).alias("Avg_Distance_Mi"),
    F.round(F.avg("MONTH"),           1).alias("Avg_Month"),
    F.round(F.avg("DAY_OF_WEEK"),     1).alias("Avg_DOW"),
).orderBy("cluster").show()


# ==============================================================
# SECTION 7 — REGRESSION (LINEAR REGRESSION)
# ==============================================================
print("\n===== SECTION 7 : LINEAR REGRESSION =====\n")

# Note on expected R²: Linear Regression on flight delay data typically
# produces a low R² (0.05–0.25). This is not a coding error — it reflects
# the inherently random and weather-driven nature of delays. Schedule-based
# features (time, airline, route) explain only a portion of variance.
# The model is still useful for identifying directional predictors.

REG_FEATURES = [
    "MONTH", "DAY_OF_WEEK", "SCHEDULED_DEPARTURE", "DISTANCE",
    "AIRLINE_IDX", "ORIGIN_IDX", "DEST_IDX",
]

df_reg = df_indexed.withColumn("label", F.col("DEPARTURE_DELAY").cast(DoubleType()))

train_r, test_r = df_reg.randomSplit([0.8, 0.2], seed=42)
print(f"Regression split  — Train: {train_r.count():,}  |  Test: {test_r.count():,}")

asmb_r  = VectorAssembler(inputCols=REG_FEATURES, outputCol="features_raw_r")
scaler_r = StandardScaler(inputCol="features_raw_r", outputCol="features",
                           withStd=True, withMean=False)
lr_reg   = LinearRegression(
    featuresCol="features", labelCol="label",
    maxIter=10, regParam=0.01, elasticNetParam=0.0
)

pipeline_r   = Pipeline(stages=[asmb_r, scaler_r, lr_reg])
lr_reg_model = pipeline_r.fit(train_r)
reg_preds    = lr_reg_model.transform(test_r)

reg_eval = RegressionEvaluator(labelCol="label", predictionCol="prediction")
rmse = reg_eval.setMetricName("rmse").evaluate(reg_preds)
mae  = reg_eval.setMetricName("mae").evaluate(reg_preds)
r2   = reg_eval.setMetricName("r2").evaluate(reg_preds)

print(f"  RMSE : {rmse:.4f}  minutes")
print(f"  MAE  : {mae:.4f}  minutes")
print(f"  R²   : {r2:.4f}")

lrr_m = lr_reg_model.stages[-1]
print(f"\n  Intercept : {lrr_m.intercept:.4f}")
print("\n  Coefficients (sorted by absolute magnitude):")
for feat, coef in sorted(zip(REG_FEATURES, lrr_m.coefficients), key=lambda x: -abs(x[1])):
    print(f"    {feat:25s} : {coef:.4f}")

reg_preds.select("label", "prediction").show(10)


# ==============================================================
# SECTION 8 — EXPORT CSVs FOR TABLEAU  (10 dashboards)
# ==============================================================
print("\n===== SECTION 8 : EXPORT FOR TABLEAU (10 Dashboards) =====\n")

def save(spark_df, filename, dashboard_label):
    """Save a Spark DataFrame to tableau_exports/ as CSV."""
    path = f"tableau_exports/{filename}"
    spark_df.toPandas().to_csv(path, index=False)
    print(f"  Saved → {path}  ({dashboard_label})")

# ------------------------------------------------------------------
# Dashboard 1 — Airline Performance Overview
#   Recommended chart: Bar chart — Avg Dep Delay per Airline
#   Columns needed: AIRLINE, Total_Flights, Avg_Dep_Delay,
#                   Avg_Arr_Delay, Cancellations, Cancel_Rate_Pct
# ------------------------------------------------------------------
save(
    df.groupBy("AIRLINE").agg(
        F.count("*").alias("Total_Flights"),
        F.round(F.avg("DEPARTURE_DELAY"), 2).alias("Avg_Dep_Delay"),
        F.round(F.avg("ARRIVAL_DELAY"),   2).alias("Avg_Arr_Delay"),
        F.sum(F.col("CANCELLED").cast(IntegerType())).alias("Cancellations"),
        F.round(
            F.sum(F.col("CANCELLED").cast(IntegerType())) / F.count("*") * 100, 2
        ).alias("Cancel_Rate_Pct"),
    ).orderBy(F.desc("Avg_Dep_Delay")),
    "D01_airline_performance.csv",
    "Dashboard 1 — Airline Performance Overview"
)

# ------------------------------------------------------------------
# Dashboard 2 — Monthly & Day-of-Week Delay Trends
#   Recommended chart: Heat map — Month (row) × Day_of_Week (col),
#                       colour = Avg_Delay
#   Columns: MONTH, DAY_OF_WEEK, Avg_Delay, Flight_Count, Cancellations
# ------------------------------------------------------------------
save(
    df.groupBy("MONTH", "DAY_OF_WEEK").agg(
        F.round(F.avg("DEPARTURE_DELAY"), 2).alias("Avg_Delay"),
        F.count("*").alias("Flight_Count"),
        F.sum(F.col("CANCELLED").cast(IntegerType())).alias("Cancellations"),
    ).orderBy("MONTH", "DAY_OF_WEEK"),
    "D02_monthly_trends.csv",
    "Dashboard 2 — Monthly & Day-of-Week Trends"
)

# ------------------------------------------------------------------
# Dashboard 3 — Airport Performance (Top 50 by Volume)
#   Recommended chart: Symbol map — plot airports by Avg_Delay,
#                       size = Total_Flights
#   Columns: ORIGIN_AIRPORT, Total_Flights, Avg_Delay, Cancellations,
#            On_Time_Rate_Pct
# ------------------------------------------------------------------
airport_df = df.groupBy("ORIGIN_AIRPORT").agg(
    F.count("*").alias("Total_Flights"),
    F.round(F.avg("DEPARTURE_DELAY"), 2).alias("Avg_Delay"),
    F.sum(F.col("CANCELLED").cast(IntegerType())).alias("Cancellations"),
    F.round(
        F.sum(F.when(F.col("DEPARTURE_DELAY") < 15, 1).otherwise(0)) /
        F.count("*") * 100, 2
    ).alias("On_Time_Rate_Pct"),
).orderBy(F.desc("Total_Flights")).limit(50)

save(airport_df,
     "D03_airport_performance.csv",
     "Dashboard 3 — Airport Performance")

# ------------------------------------------------------------------
# Dashboard 4 — Delay Causes Breakdown
#   Recommended chart: Stacked bar — Delay cause share per Airline
#   Columns: AIRLINE, MONTH, AIR_SYSTEM_DELAY, SECURITY_DELAY,
#            AIRLINE_DELAY, LATE_AIRCRAFT_DELAY, WEATHER_DELAY
# ------------------------------------------------------------------
save(
    df.select(
        "AIRLINE", "MONTH",
        "AIR_SYSTEM_DELAY", "SECURITY_DELAY",
        "AIRLINE_DELAY", "LATE_AIRCRAFT_DELAY", "WEATHER_DELAY"
    ).dropna(),
    "D04_delay_causes.csv",
    "Dashboard 4 — Delay Causes Breakdown"
)

# ------------------------------------------------------------------
# Dashboard 5 — K-Means Cluster Profiles
#   Recommended chart: Scatter plot — DISTANCE vs DEPARTURE_DELAY,
#                       colour = cluster label
#   Columns: MONTH, DAY_OF_WEEK, DISTANCE, DEPARTURE_DELAY, cluster
#   Also includes elbow_data.csv for the elbow-method sub-chart.
# ------------------------------------------------------------------
save(
    df_clustered.select(
        "MONTH", "DAY_OF_WEEK", "DISTANCE", "DEPARTURE_DELAY", "cluster"
    ).limit(50_000),
    "D05_clusters.csv",
    "Dashboard 5 — K-Means Cluster Profiles"
)
# elbow_data.csv already saved in Section 6 above
print(f"  Saved → tableau_exports/elbow_data.csv  (Dashboard 5 supplement — Elbow Curve)")

# ------------------------------------------------------------------
# Dashboard 6 — Classification Model Comparison
#   Recommended chart: Grouped bar — Metric (AUC, Acc, F1) per Model
#   Columns: Model, AUC_ROC, Accuracy, Precision, Recall, F1
#   (Already saved in Section 5.3 — just acknowledge here)
# ------------------------------------------------------------------
print(f"  Saved → tableau_exports/model_comparison.csv  (Dashboard 6 — Classification Comparison)")

# ------------------------------------------------------------------
# Dashboard 7 — Linear Regression: Actual vs Predicted Delay
#   Recommended chart: Scatter plot — Actual_Delay vs Predicted_Delay
#                       with reference line y=x
#   Columns: Actual_Delay, Predicted_Delay, Error_Min
# ------------------------------------------------------------------
save(
    reg_preds.select(
        F.col("label").alias("Actual_Delay"),
        F.round(F.col("prediction"), 2).alias("Predicted_Delay"),
        F.round(F.col("label") - F.col("prediction"), 2).alias("Error_Min"),
    ).limit(10_000),
    "D07_regression_predictions.csv",
    "Dashboard 7 — Regression: Actual vs Predicted"
)

# ------------------------------------------------------------------
# Dashboard 8 — Flight Status Overview (Overall Distribution)
#   Recommended chart: Pie / donut — On-Time vs Delayed vs Cancelled
#                       + KPI cards for each count
#   Columns: Status, Count, Percentage
# ------------------------------------------------------------------
status_data = pd.DataFrame([
    {"Status": "On-Time",   "Count": on_time,   "Percentage": round(on_time   / total * 100, 2)},
    {"Status": "Delayed",   "Count": delayed,   "Percentage": round(delayed   / total * 100, 2)},
    {"Status": "Cancelled", "Count": cancelled, "Percentage": round(cancelled / total * 100, 2)},
])
status_data.to_csv("tableau_exports/D08_flight_status_overview.csv", index=False)
print(f"  Saved → tableau_exports/D08_flight_status_overview.csv  (Dashboard 8 — Flight Status Overview)")

# ------------------------------------------------------------------
# Dashboard 9 — Top 20 Busiest Routes by Delay
#   Recommended chart: Horizontal bar — Route (ORIGIN→DEST) ranked
#                       by Avg_Delay; bubble size = Flight_Count
#   Columns: Route, ORIGIN_AIRPORT, DESTINATION_AIRPORT,
#            Flight_Count, Avg_Delay, Avg_Distance
# ------------------------------------------------------------------
route_df = df.groupBy("ORIGIN_AIRPORT", "DESTINATION_AIRPORT").agg(
    F.count("*").alias("Flight_Count"),
    F.round(F.avg("DEPARTURE_DELAY"), 2).alias("Avg_Delay"),
    F.round(F.avg("DISTANCE"),        1).alias("Avg_Distance"),
).filter(F.col("Flight_Count") >= 50) \
 .orderBy(F.desc("Avg_Delay")).limit(20)

route_df = route_df.withColumn(
    "Route",
    F.concat(F.col("ORIGIN_AIRPORT"), F.lit(" → "), F.col("DESTINATION_AIRPORT"))
)

save(route_df, "D09_route_delay_analysis.csv",
     "Dashboard 9 — Top 20 Routes by Delay")

# ------------------------------------------------------------------
# Dashboard 10 — Random Forest Feature Importance
#   Recommended chart: Horizontal bar — Feature ranked by Importance
#   Columns: Feature, Importance, Rank
# ------------------------------------------------------------------
fi_df = pd.DataFrame(
    [{"Rank": i+1, "Feature": feat, "Importance": round(float(imp), 6)}
     for i, (feat, imp) in enumerate(fi_pairs)]
)
fi_df.to_csv("tableau_exports/D10_feature_importance.csv", index=False)
print(f"  Saved → tableau_exports/D10_feature_importance.csv  (Dashboard 10 — Feature Importance)")

print("\n" + "-" * 60)
print("  All 10 Tableau export files saved to ./tableau_exports/")
print("-" * 60)


# ==============================================================
# SECTION 9 — FULL RESULTS SUMMARY
# ==============================================================
print("\n" + "=" * 60)
print("  RESULTS SUMMARY")
print("=" * 60)

print("\n  [EDA]")
print(f"    Total Flights (sample) : {total:,}")
print(f"    Delayed (≥15 min)      : {delayed:,}  ({delayed/total*100:.1f}%)")
print(f"    Cancelled              : {cancelled:,}  ({cancelled/total*100:.1f}%)")

print("\n  [Classification]")
print(f"    Logistic Regression — Accuracy: {lr_metrics['Accuracy']:.4f}  "
      f"F1: {lr_metrics['F1']:.4f}  AUC: {lr_metrics['AUC_ROC']:.4f}")
print(f"    Random Forest       — Accuracy: {rf_metrics['Accuracy']:.4f}  "
      f"F1: {rf_metrics['F1']:.4f}  AUC: {rf_metrics['AUC_ROC']:.4f}")

print("\n  [Clustering]")
print(f"    K-Means  K={BEST_K}  — Silhouette: {silhouette:.4f}")

print("\n  [Regression]")
print(f"    Linear Regression   — RMSE: {rmse:.2f} min  "
      f"MAE: {mae:.2f} min  R²: {r2:.4f}")
print(f"    Note: Low R² is expected for delay prediction — see report discussion.")

print("\n  [Tableau Exports]")
print("    D01 airline_performance.csv")
print("    D02 monthly_trends.csv")
print("    D03 airport_performance.csv")
print("    D04 delay_causes.csv")
print("    D05 clusters.csv  +  elbow_data.csv")
print("    D06 model_comparison.csv")
print("    D07 regression_predictions.csv")
print("    D08 flight_status_overview.csv")
print("    D09 route_delay_analysis.csv")
print("    D10 feature_importance.csv")

print("\n" + "=" * 60)
print("  DONE — Spark session stopping …")
print("=" * 60)

spark.stop()
