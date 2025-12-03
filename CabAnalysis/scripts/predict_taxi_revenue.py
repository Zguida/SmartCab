from pyspark.sql import SparkSession
from pyspark.sql.functions import *
from pyspark.ml import PipelineModel
from pyspark.sql import DataFrame
import argparse
import datetime


MODEL_PATH = "hdfs:///user/C836003295/taxi_out/taxi_ml_model_2023"
FEATURE_COLS = ["year", "month", "day_of_week", "hour", "is_weekend", "is_holiday", "pickup_location_id",]
spark = SparkSession.builder.appName("taxi_predict").getOrCreate()
spark.sparkContext.setLogLevel("ERROR")
MODEL = PipelineModel.load(MODEL_PATH)

def create_input_df(year:int, month:int, day_of_week:int, hour:int, is_weekend:int, is_holiday:int, pickup_location_id:int)->DataFrame:
    data = [(year, month, day_of_week, hour, is_weekend, is_holiday, pickup_location_id)]
    return spark.createDataFrame(data, FEATURE_COLS)

def predict_revenue(year:int, month:int, day_of_week:int, hour:int, is_weekend:int, is_holiday:int, pickup_location_id:int)->DataFrame:
    input_df = create_input_df(year, month, day_of_week, hour, is_weekend, is_holiday, pickup_location_id)
    predictions = MODEL.transform(input_df)
    revenue_pred = predictions.select(expm1(col("prediction"))).collect()[0][0]
    return revenue_pred

def main():
    parser = argparse.ArgumentParser(description="Predict taxi revenue per mile")
    parser.add_argument("-year", type=int, required=True)
    parser.add_argument("-month", type=int, required=True)
    parser.add_argument("-day", type=int, required=True)
    parser.add_argument("-hour", type=int, required=True)
    parser.add_argument("-pickup_location_id", type=int, required=True)
    parser.add_argument("-is_holiday", type=int, default=0)

    args = parser.parse_args()

    dt = datetime.date(args.year, args.month, args.day)
    day_of_week = dt.isoweekday() % 7 + 1
    is_weekend = 1 if day_of_week in [1, 7] else 0

    revenue = predict_revenue(args.year, args.month, day_of_week, args.hour, is_weekend, args.is_holiday, args.pickup_location_id)
    print(f"Predicted revenue per trip: {revenue:.2f}")

    spark.stop()

if __name__ == "__main__":
    main()



