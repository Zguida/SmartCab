from pyspark.sql import SparkSession
from pyspark.sql.functions import *
from functools import reduce
import scripts.taxi_schema as ts

LOOKUP_PATH = "hdfs:///user/C836003295/taxi_data/taxi_zone_lookup.csv";
OUTPUT_PATH = "/user/C836003295/taxi_out/taxi_impact.csv"

PRE_RIDE_SHARE = (2011, 2014)
POST_RIDE_SHARE = (2014, 2020)
COVID = (2020, 2023)
RECOVERY = (2023, 2024)

spark = SparkSession.builder.appName('taxi_impact').master('yarn').getOrCreate()

df = None
for path in ts.file_paths:
    temp_df = ts.enforce_schema(ts.filter_df(ts.standardize(spark.read.parquet(path))))
    if df is None:
        df = temp_df
    else:
        df = df.unionByName(temp_df)

df = df.withColumn("year", year("tpep_pickup_datetime"))
df = df.groupBy("pickup_location_id", "year").agg(
    count("*").alias("num_trips")
)

pre_share = df.filter((col("year") >= PRE_RIDE_SHARE[0]) & (col("year") < PRE_RIDE_SHARE[1]))\
              .groupBy("pickup_location_id").agg(
                  round(avg("num_trips"), 2).alias("pre_ride_share_avg_num_trips")
              )

post_share = df.filter((col("year") >= POST_RIDE_SHARE[0]) & (col("year") < POST_RIDE_SHARE[1]))\
              .groupBy("pickup_location_id").agg(
                  round(avg("num_trips"), 2).alias("post_ride_share_avg_num_trips")
              )

covid = df.filter((col("year") >= COVID[0]) & (col("year") < COVID[1]))\
              .groupBy("pickup_location_id").agg(
                  round(avg("num_trips"), 2).alias("covid_avg_num_trips")
              )

recovery = df.filter((col("year") >= RECOVERY[0]) & (col("year") <= RECOVERY[1]))\
              .groupBy("pickup_location_id").agg(
                  round(avg("num_trips"), 2).alias("recovery_avg_num_trips")
              )

joined = pre_share.join(post_share, "pickup_location_id")\
                  .join(covid, "pickup_location_id")\
                  .join(recovery, "pickup_location_id")

joined = joined.withColumn("ride_share_impact",
    round((col("pre_ride_share_avg_num_trips") - col("post_ride_share_avg_num_trips")) / (col("pre_ride_share_avg_num_trips")), 2)
)

joined = joined.withColumn("covid_impact",
    round((col("post_ride_share_avg_num_trips") - col("covid_avg_num_trips")) / (col("post_ride_share_avg_num_trips")), 2)
)

joined = joined.withColumn("total_impact",
    round((col("pre_ride_share_avg_num_trips") - col("recovery_avg_num_trips")) / (col("pre_ride_share_avg_num_trips")), 2)
)

zones_df = spark.read.option("header", "true").csv(LOOKUP_PATH)\
                .withColumn("LocationID", col("LocationID").cast("int"))\
                .drop("service_zone")
joined = joined.join(zones_df, col("pickup_location_id") == col("LocationID"), how="left").drop("LocationID")

joined = joined.select(
    "pickup_location_id", "Borough", "Zone", "pre_ride_share_avg_num_trips",
    "post_ride_share_avg_num_trips", "covid_avg_num_trips", "recovery_avg_num_trips",
    "ride_share_impact", "covid_impact", "total_impact"
)
joined = joined.orderBy(col("total_impact").desc())
joined.write.mode("overwrite").option("header", "true").csv(OUTPUT_PATH)
joined.show(20)

spark.stop()
