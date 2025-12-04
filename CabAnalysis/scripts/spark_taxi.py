from pyspark.sql import SparkSession
from pyspark.sql.types import IntegerType
from pyspark.sql.functions import *
from pyspark.sql.window import Window
import taxi_schema as ts
from functools import reduce
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import RandomForestRegressor
from pyspark.ml import Pipeline
from pyspark.ml.evaluation import RegressionEvaluator

TRAIN_FRACTION = 0.8
SPLIT_SEED = 67

FEATURE_COLS = [
    "month",
    "day_of_week",
    "hour",
    "is_weekend",
    "is_holiday",
    "pickup_location_id",
    "revenue_per_distance",
]
OUTPUT_PATH = "/user/C836003295/taxi_out/taxi_ml_model_2023"
EVAL_PATH = "/user/C836003295/taxi_out/accuracy_by_location_split.csv"

spark = SparkSession.builder.appName('taxi_ml').master('yarn').getOrCreate()

holiday_dates = [(d, 1) for d in ts.US_HOLIDAYS]
holiday_dates_df = spark.createDataFrame(holiday_dates, ["pickup_date", "is_holiday"])

df = None
for path in ts.file_paths_ml:
    temp_df = ts.enforce_schema(ts.filter_df(ts.standardize(spark.read.parquet(path))))
    if df is None:
        df = temp_df
    else:
        df = df.unionByName(temp_df)

df = df.withColumn("month", month(col("tpep_pickup_datetime")))\
       .withColumn("day_of_week", dayofweek(col("tpep_pickup_datetime")))\
       .withColumn("hour", hour(col("tpep_pickup_datetime")))\
       .withColumn("is_weekend", when(col("day_of_week").isin(1, 7), 1).otherwise(0))\
       .withColumn("pickup_date", to_date("tpep_pickup_datetime"))
df = df.join(holiday_dates_df, "pickup_date", "left").fillna(0, subset=["is_holiday"])
df = df.drop("pickup_date")

df = df.withColumn("revenue", col("total_amount"))
df = df.withColumn("revenue_log", log1p(col("revenue")))
df = df.withColumn(
    "revenue_per_distance",
    when(col("trip_distance") > 0, col("revenue") / col("trip_distance")).otherwise(lit(None))
)

agg_df = df.groupBy("pickup_location_id", "hour", "day_of_week", "month", "is_holiday", "is_weekend").agg(
    avg("revenue").alias("revenue"),
    avg("revenue_log").alias("revenue_log"),
    avg("revenue_per_distance").alias("revenue_per_distance"),
)

agg_df = agg_df.filter(
    col("revenue_log").isNotNull()
    & ~isnan(col("revenue_log"))
    & col("revenue_per_distance").isNotNull()
    & ~isnan(col("revenue_per_distance"))
)

loc_split = agg_df.select("pickup_location_id").distinct().withColumn("split_rand", rand(SPLIT_SEED))
train_locs = loc_split.filter(col("split_rand") <= TRAIN_FRACTION).select("pickup_location_id")
test_locs = loc_split.filter(col("split_rand") > TRAIN_FRACTION).select("pickup_location_id")

train_df = agg_df.join(train_locs, "pickup_location_id", "inner")
test_df = agg_df.join(test_locs, "pickup_location_id", "inner")

vector_assembler = VectorAssembler(inputCols=FEATURE_COLS, outputCol="features")
rf = RandomForestRegressor(featuresCol="features", labelCol="revenue_log", numTrees=500, maxDepth=12, seed=67)
pipeline = Pipeline(stages=[vector_assembler, rf])

model = pipeline.fit(train_df)
predictions = model.transform(test_df)
predictions = predictions.withColumn("revenue_pred", expm1(col("prediction")))

#log transform scale
log_rmse = RegressionEvaluator(labelCol="revenue_log", predictionCol="prediction", metricName="rmse").evaluate(predictions)
log_mae = RegressionEvaluator(labelCol="revenue_log", predictionCol="prediction", metricName="mae").evaluate(predictions)
log_r2 = RegressionEvaluator(labelCol="revenue_log", predictionCol="prediction", metricName="r2").evaluate(predictions)

#origional scale
og_rmse = RegressionEvaluator(labelCol="revenue", predictionCol="revenue_pred", metricName="rmse").evaluate(predictions)
og_mae = RegressionEvaluator(labelCol="revenue", predictionCol="revenue_pred", metricName="mae").evaluate(predictions)
og_r2 = RegressionEvaluator(labelCol="revenue", predictionCol="revenue_pred", metricName="r2").evaluate(predictions)

spark.createDataFrame([(log_rmse, log_mae, log_r2, og_rmse, og_mae, og_r2)], ["LOG_RMSE", "LOG_MAE", "LOG_R2", "RMSE", "MAE", "R2"]).write.mode("overwrite").option("header", "true").csv(EVAL_PATH)

predictions.groupBy("pickup_location_id").agg(avg("revenue_pred").alias("avg_pred_revenue")).orderBy(desc("avg_pred_revenue")).show(10)

model.write().overwrite().save(OUTPUT_PATH)

spark.stop()
