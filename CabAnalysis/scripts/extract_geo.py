import geopandas as gpd
import pandas as pd


zones = gpd.read_file("CabAnalysis/misc/taxi_zones/taxi_zones.shp")

zones["centroid"] = zones.geometry.centroid
zones["lat"] = zones.centroid.y
zones["lon"] = zones.centroid.x

df = pd.read_csv("predictions_2026_hour.csv")

df["pickup_location_id"] = df["pickup_location_id"].astype(str)
zones["LocationID"] = zones["LocationID"].astype(str)

df = df.merge(zones[["LocationID", "lat", "lon"]], left_on="pickup_location_id", right_on="LocationID", how="left")

df.to_csv("predictions_2026_hourly_kepler.csv", index=False)