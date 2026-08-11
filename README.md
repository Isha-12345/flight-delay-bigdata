# Flight Delay Analysis at Scale (Big Data)

A distributed flight-delay analysis and prediction pipeline built with **PySpark** and **Spark MLlib**, with results exported to interactive **Tableau** dashboards.

> MSc Data Science — Big Data project. Author: Isha Adhikari.

## Overview

Flight delays are a large-scale, multi-factor problem. This project processes a large flights dataset with Apache Spark to analyze delay patterns and build predictive models, then visualizes the findings in Tableau. Spark is used so the same pipeline scales beyond what fits comfortably in memory on a single machine.

## Key features

- **Distributed data processing** with PySpark — aggregations by airline, day of week, month, origin airport, and cancellation reason.
- **Classification** — Logistic Regression and Random Forest to predict whether a flight is delayed.
- **Regression** — Linear Regression to predict delay magnitude.
- **Clustering** — K-Means to segment flights/routes, with an elbow analysis to choose *k*.
- **Reproducible ML pipelines** using Spark `Pipeline`, `VectorAssembler`, `StringIndexer`, and `StandardScaler`.
- **Tableau dashboards** — model outputs and aggregates exported as CSVs and packaged into a Tableau workbook for airline, route, and delay-cause analysis.

## Tech stack

PySpark · Spark MLlib · pandas · Matplotlib · Tableau

## Repository contents

| Path | Description |
|------|-------------|
| `assignment/flight_delay_analysis.py` | Full PySpark pipeline (EDA, classification, regression, clustering) |
| `assignment/tableau_exports/` | Aggregated + model-output CSVs feeding the dashboards |
| `assignment/Book1.twbx` | Tableau workbook |
| `assignment/elbow_curve.png` | K-Means elbow analysis |

> **Note on the dataset:** the raw `flights.csv` (~592 MB) is **not** included in this repository because it exceeds GitHub's file-size limit. Download the flights dataset separately and place it at `assignment/flights.csv` before running. The small aggregated CSVs in `tableau_exports/` are included so the dashboards work without the raw file.

## How to run

```bash
# Java 8/11 and Spark are required for PySpark
pip install pyspark pandas matplotlib

cd assignment
# place flights.csv here first
python flight_delay_analysis.py
```

The script runs the full analysis and writes updated CSVs to `tableau_exports/`, which the Tableau workbook reads.

## Results

The pipeline produces airline/airport/route delay aggregates, classification and regression model metrics (compared in `tableau_exports/model_comparison.csv`), route clusters, and feature-importance rankings — all surfaced in the Tableau dashboards.
