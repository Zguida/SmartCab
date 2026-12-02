# SmartCab: Geospatial & Temporal Taxi Revenue Pipeline

An end-to-end **PySpark** pipeline for processing large-scale taxi trip records, enriching trips with **geospatial zone boundaries** and **time-based features**, and **predicting taxi revenue** across locations.

## Why This Project Is Interesting

Urban mobility data combines high volume with strong spatial and temporal structure. Rather than treating trip records as flat tabular rows, this pipeline pairs distributed Spark processing with zone-level geospatial context (`taxi_zones` shapefiles and lookup tables) and timeline feature generation to support location-aware revenue modeling and accuracy evaluation.

## Architecture & Pipeline Stages

1. **Ingestion & Schema Enforcement** (`pull_data.py`, `taxi_schema.py`, `misc/filelist*.txt`)
   - Loads dataset manifests and enforces structured schemas in PySpark for reliable downstream transformations.
2. **Spatial & Temporal Enrichment** (`extract_geo.py`, `time_line_creator.py`, `misc/taxi_zones/`, `misc/taxi_zone_lookup.csv`)
   - Maps trip data to taxi zones using polygon shapefiles and zone lookup metadata, alongside timeline construction for time-dependent patterns[cite: 1].
3. **Distributed Processing & EDA** (`spark_taxi.py`, `spark_taxi_analysis.py`)
   - Runs scalable Spark transformations and analytical queries across taxi trip datasets[cite: 1].
4. **Revenue Modeling & Evaluation** (`run_ml.sh`, `run_prediction.sh`, `predict_taxi_revenue.py`, `output/`)
   - Executes ML training and revenue prediction workflows, outputting partitioned evaluation metrics such as `accuracy_by_location_split.csv`[cite: 1].

## Repository Layout

- `CabAnalysis/scripts/` — Core Python & PySpark modules for ingestion, schemas, geospatial/timeline processing, Spark analysis, and revenue prediction[cite: 1].
- `CabAnalysis/run_ml.sh` & `CabAnalysis/run_prediction.sh` — Entry-point shell scripts for running the ML and prediction stages[cite: 1].
- `CabAnalysis/misc/` — Input file lists (`filelist.txt`, `filelist_ml.txt`), `taxi_zone_lookup.csv`, and ESRI shapefile assets in `taxi_zones/`[cite: 1].
- `CabAnalysis/output/` — Generated pipeline outputs, including Spark-partitioned location accuracy results[cite: 1].

## Quick Start

```bash
cd CabAnalysis

# 1. Check input manifests and script paths
cat misc/filelist.txt misc/filelist_ml.txt

# 2. Run the ML and prediction workflows
bash run_ml.sh
bash run_prediction.sh
