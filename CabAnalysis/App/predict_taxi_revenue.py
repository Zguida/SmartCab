from pyspark.sql import SparkSession
from pyspark.sql.functions import *
from pyspark.ml import PipelineModel
from pyspark.sql import DataFrame
from pyspark.ml.feature import StringIndexerModel
import argparse
import datetime


MODEL_PATH = "hdfs:///user/C836238656/taxi_out/taxi_ml_model"
INDEXER_PATH = "hdfs:///user/C836238656/taxi_out/taxi_ml_model_indexer"
FEATURE_COLS = [
    "month","day_of_week","hour","is_weekend","is_holiday",
    "trip_distance_avg", "pickup_location_id_idx"
]
spark = SparkSession.builder.appName("taxi_predict").getOrCreate()
spark.sparkContext.setLogLevel("ERROR")
MODEL = PipelineModel.load(MODEL_PATH)
indexer_model = StringIndexerModel.load(INDEXER_PATH)

def create_input_df(month:int, day_of_week:int, hour:int, is_weekend:int, is_holiday:int, trip_distance_avg:float, pickup_location_id:int)->DataFrame:
    data = [(month, day_of_week, hour, is_weekend, is_holiday, trip_distance_avg, pickup_location_id)]
    return spark.createDataFrame(data, FEATURE_COLS)

def predict_revenue(month:int, day_of_week:int, hour:int, is_weekend:int, is_holiday:int, trip_distance_avg:float, pickup_location_id:int)->DataFrame:
    input_df = create_input_df(month, day_of_week, hour, is_weekend, is_holiday, trip_distance_avg, pickup_location_id)
    indexed_df = indexer_model.transform(input_df)
    indexed_df = indexed_df.withColumn("pickup_location_id_idx", col("pickup_location_id_idx").cast("double"))

    predictions = MODEL.transform(indexed_df)
    revenue_pred = predictions.select(expm1(col("prediction"))).collect()[0][0]
    return revenue_pred

def main():
    parser = argparse.ArgumentParser(description="Predict average taxi revenue per trip")
    parser.add_argument("-year", type=int, required=True, help="Calendar year for day-of-week calculation")
    parser.add_argument("-month", type=int, required=True)
    parser.add_argument("-day", type=int, required=True)
    parser.add_argument("-hour", type=int, required=True)
    parser.add_argument("-pickup_location_id", type=int, required=True)
    parser.add_argument("-is_holiday", type=int, default=0)
    parser.add_argument("-trip_distance_avg", type=float, required=True, help="Expected average trip distance for this context")

    args = parser.parse_args()

    dt = datetime.date(args.year, args.month, args.day)
    # Spark's dayofweek: Sunday=1, Monday=2, ..., Saturday=7
    day_of_week = ((dt.weekday() + 1) % 7) + 1
    is_weekend = 1 if day_of_week in [1, 7] else 0

    revenue = predict_revenue(args.month, day_of_week, args.hour, is_weekend, args.is_holiday, args.trip_distance_avg, args.pickup_location_id)
    print(f"Predicted revenue per trip: {revenue:.2f}")

    spark.stop()

if __name__ == "__main__":
    main()

