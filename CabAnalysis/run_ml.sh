spark-submit --master yarn --deploy-mode client \
  --num-executors 5 \
  --executor-cores 2 \
  --executor-memory 5G \
  --conf spark.executor.memoryOverhead=1024 \
  --conf spark.yarn.executor.memoryOverhead=1024 \
  --conf spark.network.timeout=600s \
  --conf spark.shuffle.io.maxRetries=10 \
  --conf spark.shuffle.io.retryWait=10s \
  --conf spark.sql.shuffle.partitions=200 \
  --conf spark.blacklist.enabled=true \
  --conf spark.blacklist.application.maxFailedExecutorsPerNode=2 \
  --conf spark.blacklist.enabled=true \
  --conf spark.blacklist.application.maxFailedTasksPerExecutor=1 \
  --conf spark.blacklist.application.maxFailedExecutorsPerNode=1 \
  --py-files ./scripts/taxi_schema.py ./scripts/spark_taxi.py


