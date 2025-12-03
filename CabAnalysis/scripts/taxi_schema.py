from functools import reduce
from pyspark.sql.types import *
from pyspark.sql import DataFrame
from pyspark.sql.functions import *
import holidays
US_HOLIDAYS = holidays.US(years=range(2011, 2024))

NEEDED_COLS = ["pickup_location_id", "tpep_pickup_datetime", "trip_distance", "passenger_count", "payment_type", "fare_amount", "total_amount"]
MIN_TRIP_DISTANCE = 0.001
MAX_TRIP_DISTANCE = 100
MIN_PASSENGER_COUNT = 1
MAX_PASSENGER_COUNT = 5
VOIDED_TRIP = 6
UNKNOWN = 5
NULL = 99
UNKNOWN_LOC= 264
NA_LOC = 265

trip_schema = StructType([
    StructField("vendor_id",IntegerType(), True),
    StructField("tpep_pickup_datetime", TimestampType(), True),
    StructField("tpep_dropoff_datetime", TimestampType(), True),
    StructField("passenger_count", DoubleType(), True),
    StructField("trip_distance", DoubleType(), True),
    StructField("rate_code_id", IntegerType(), True),
    StructField("store_and_fwd_flag", StringType(), True),
    StructField("pickup_location_id", ShortType(), True),
    StructField("dropoff_location_id", ShortType(), True),
    StructField("payment_type", IntegerType(), True),
    StructField("fare_amount", DoubleType(), True),
    StructField("extra", DoubleType(), True),
    StructField("mta_tax", DoubleType(), True),
    StructField("tip_amount", DoubleType(), True),
    StructField("tolls_amount", DoubleType(), True),
    StructField("improvement_surcharge", DoubleType(), True),
    StructField("total_amount", DoubleType(), True),
])

with open("misc/filelist.txt", "r") as f:
    file_paths = [line.strip() for line in f if line.strip()]

with open("misc/filelist_ml.txt", "r") as f:
    file_paths_ml = [line.strip() for line in f if line.strip()]

def fix_names(df: DataFrame) -> DataFrame:
    return (df
        .withColumnRenamed("VendorID", "vendor_id")
        .withColumnRenamed("PULocationID", "pickup_location_id")
        .withColumnRenamed("DOLocationID", "dropoff_location_id")
        .withColumnRenamed("RatecodeID", "rate_code_id")
    )


def filter_df(df: DataFrame) -> DataFrame:
    filter_conditions = []

    filter_conditions.append(col("payment_type") != VOIDED_TRIP)
    filter_conditions.append(col("payment_type") != UNKNOWN)
    filter_conditions.append(col("rate_code_id") != NULL)
    filter_conditions.append(col("passenger_count") >= MIN_PASSENGER_COUNT)
    filter_conditions.append(col("passenger_count") < MAX_PASSENGER_COUNT)

    filter_conditions.append(col("trip_distance") >= MIN_TRIP_DISTANCE) 
    filter_conditions.append(col("trip_distance") <= MAX_TRIP_DISTANCE)
    
    filter_conditions.append(col("pickup_location_id") != UNKNOWN_LOC)
    filter_conditions.append(col("pickup_location_id") != NA_LOC)

    for condition in filter_conditions:
        df = df.filter(condition)
    
    return df

def standardize(df:DataFrame):
    df = fix_names(df)
    df = df.select(NEEDED_COLS)

    for field in trip_schema.fields:
        col_name = field.name
        target_type = field.dataType

        if col_name in df.columns and target_type != df.schema[col_name].dataType:
            df = df.withColumn(col_name, df[col_name].cast(target_type))
    
    return df

def enforce_schema(df: DataFrame) -> DataFrame:
    normal_col = [field.name for field in trip_schema.fields]
    to_drop = [c for c in df.columns if c not in normal_col]

    for c in to_drop:
        df = df.drop(c)
    
    for c in normal_col:
        if c not in df.columns:
            df = df.withColumn(c, lit(None).cast(trip_schema[c].dataType))

    return df

'''
col: [
 'vendor_id',
 'tpep_pickup_datetime',
 'tpep_dropoff_datetime',
 'passenger_count',
 'trip_distance',
 'rate_code_id',
 'store_and_fwd_flag',
 'pickup_location_id',
 'dropoff_location_id',
 'payment_type',
 'fare_amount',
 'extra',
 'mta_tax',
 'tip_amount',
 'tolls_amount',
 'improvement_surcharge',
 'total_amount',
 'congestion_surcharge',
 'airport_fee'
 ]

 print(f"number of unknown fares {df.filter(col('rate_code_ID') == 99).count()}") = 0
 print(f"num rows: {df.count()}") = 1297899602 after filter
'''

'''
+---------+--------------------+---------------------+---------------+-------------+------------+------------------+------------------+-------------------+------------+-----------+-----+-------+----------+------------+---------------------+------------+-------------------+
|vendor_id|tpep_pickup_datetime|tpep_dropoff_datetime|passenger_count|trip_distance|rate_code_id|store_and_fwd_flag|pickup_location_id|dropoff_location_id|payment_type|fare_amount|extra|mta_tax|tip_amount|tolls_amount|improvement_surcharge|total_amount|    interval_15_min|
+---------+--------------------+---------------------+---------------+-------------+------------+------------------+------------------+-------------------+------------+-----------+-----+-------+----------+------------+---------------------+------------+-------------------+
|        1| 2011-01-01 00:58:10|  2011-01-01 01:15:35|            1.0|          8.0|           1|                 N|               138|                256|           2|       20.1|  0.5|    0.5|       0.0|         0.0|                  0.0|        21.1|2011-01-01 00:45:00|
|        1| 2011-01-01 00:23:27|  2011-01-01 00:39:39|            1.0|          1.6|           1|                 N|               170|                237|           2|        9.3|  0.5|    0.5|       0.0|         0.0|                  0.0|        10.3|2011-01-01 00:15:00|
|        1| 2011-01-01 00:42:08|  2011-01-01 00:51:50|            4.0|          2.5|           1|                 N|               237|                170|           2|        8.1|  0.5|    0.5|       0.0|         0.0|                  0.0|         9.1|2011-01-01 00:30:00|
|        1| 2011-01-01 00:53:36|  2011-01-01 01:17:43|            2.0|          3.9|           1|                 N|               170|                239|           1|       14.9|  0.5|    0.5|      2.38|         0.0|                  0.0|       18.28|2011-01-01 00:45:00|
|        1| 2011-01-01 00:37:47|  2011-01-01 00:41:20|            2.0|          0.6|           1|                 N|                90|                 90|           2|        4.1|  0.5|    0.5|       0.0|         0.0|                  0.0|         5.1|2011-01-01 00:30:00|
+---------+--------------------+---------------------+---------------+-------------+------------+------------------+------------------+-------------------+------------+-----------+-----+-------+----------+------------+---------------------+------------+-------------------+
'''



'''
+------------------+-------------------+---------+------------------+------------------+------------------+-------------------+
|pickup_location_id|    interval_15_min|num_trips| total_amounts_sum| total_amounts_avg| avg_trip_distance|           avg_tips|
+------------------+-------------------+---------+------------------+------------------+------------------+-------------------+
|                74|2011-01-01 00:15:00|       16|130.98000000000002| 8.186250000000001|1.6312499999999996|0.13624999999999998|
|               146|2011-01-01 00:45:00|        1|              35.1|              35.1|              11.8|                0.0|
|               226|2011-01-01 00:15:00|        4|              67.8|             16.95|4.8500000000000005|               1.25|
|               106|2011-01-01 01:45:00|        4|              69.6|              17.4|               4.7|                1.0|
|               132|2011-01-01 01:30:00|       11|             376.1|34.190909090909095|              13.1| 0.9090909090909091|
+------------------+-------------------+---------+------------------+------------------+------------------+-------------------+
only showing top 5 rows
'''



