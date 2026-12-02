from pyspark.sql import SparkSession
from pyspark.sql import DataFrame
import datetime
from pyspark.sql.functions import *

def create_year(spark, year_in=2026) -> DataFrame:
    start = datetime.datetime(year_in, 1, 1)
    end = datetime.datetime(year_in, 12, 31, 23, 0)

    df_year = spark.createDataFrame([(start, end)], ["start", "end"])
    df_year = df_year.select(
        explode(sequence(col("start"), col("end"), expr("interval 1 hour"))).alias("interval_hour")
    )

    return df_year.withColumn("year", year(col("interval_hour")))\
                  .withColumn("month", month(col("interval_hour")))\
                  .withColumn("day", dayofweek(col("interval_hour")))\
                  .withColumn("hour", hour(col("interval_hour")))
