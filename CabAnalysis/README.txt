Order of execution:
 - Create a yarn managed spark cluster following instructions posted
 - Download desired Taxi data from https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page
 - Put them all into HDFS and make a txt file (fileslist_ml.txt) holding all paths in HDFS
 - Execute the script 'run_ml.sh'
 - Customize and execute the script 'run_prediction.sh' to desired revenue perdiction date:time

 Taxi Impact:
  - Shows how almost all locations in New York have been on a constant decline in the number of taxi trips since 2014.

  Accuracy:
 - Shows our models stastical accuracy.
  