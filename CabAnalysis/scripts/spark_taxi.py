from pyspark.sql import SparkSession
from pyspark.sql.types import IntegerType
from pyspark.sql.functions import *
from pyspark.sql.window import Window
import taxi_schema as ts
from functools import reduce
from pyspark.ml.feature import VectorAssembler, OneHotEncoder, StringIndexer
from pyspark.ml.regression import RandomForestRegressor
from pyspark.ml import Pipeline
from pyspark.ml.evaluation import RegressionEvaluator

TRAIN_FRACTION = 0.8
SPLIT_SEED = 67

FEATURE_COLS = [
    "month","day_of_week","hour","is_weekend","is_holiday",
    "trip_distance_avg", "pickup_location_id_idx"
]
OUTPUT_PATH = "hdfs:///user/C836238656/taxi_out/taxi_ml_model"
EVAL_PATH = "hdfs:///user/C836238656/taxi_out/accuracy_by_location_split.csv"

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

agg_df = df.groupBy("pickup_location_id", "hour", "day_of_week", "month", "is_holiday", "is_weekend").agg(
    avg("revenue").alias("revenue"),
    avg("trip_distance").alias("trip_distance_avg"),
)

agg_df = agg_df.withColumn("revenue_log", log1p(col("revenue")))

agg_df = agg_df.filter(
    col("revenue").isNotNull()
    & ~isnan(col("revenue"))
    & col("revenue_log").isNotNull()
    & ~isnan(col("revenue_log"))
    & col("trip_distance_avg").isNotNull()
    & ~isnan(col("trip_distance_avg"))
)

loc_split = agg_df.select("pickup_location_id").distinct().withColumn("split_rand", rand(SPLIT_SEED))

pickup_indexer = StringIndexer(
    inputCol="pickup_location_id",
    outputCol="pickup_location_id_idx",
    handleInvalid="keep"
)

indexer_model = pickup_indexer.fit(agg_df)
indexer_model.write().overwrite().save(OUTPUT_PATH + "_indexer")

train_locs = loc_split.filter(col("split_rand") <= TRAIN_FRACTION).select("pickup_location_id")
test_locs = loc_split.filter(col("split_rand") > TRAIN_FRACTION).select("pickup_location_id")

train_df = agg_df.join(train_locs, "pickup_location_id", "inner")
test_df = agg_df.join(test_locs, "pickup_location_id", "inner")

train_df = indexer_model.transform(train_df)
test_df = indexer_model.transform(test_df)

encoder = OneHotEncoder(
    inputCols=["pickup_location_id_idx"],
    outputCols=["pickup_location_ohe"],
    handleInvalid="keep"
)

vector_assembler = VectorAssembler(
    inputCols=[
        "month","day_of_week","hour","is_weekend",
        "is_holiday","trip_distance_avg","pickup_location_ohe"
    ],
    outputCol="features"
)

rf = RandomForestRegressor(
    featuresCol="features",
    labelCol="revenue_log",
    numTrees=80,
    maxDepth=10,
    maxBins=64,           # safe
    featureSubsetStrategy="auto",
    seed=67
)

pipeline = Pipeline(stages=[encoder, vector_assembler, rf])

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
