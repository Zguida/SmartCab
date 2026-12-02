import os
import requests
import subprocess
import pandas as pd
import random

APP_TOKEN = "PIVzvyjUoz9jnEKdclmcCaR8T"
DATASET_ID = "t29m-gskq"
QUERY_URL = f"https://data.cityofnewyork.us/api/v3/views/{DATASET_ID}/query.json"
HDFS_PATH = "taxi_data"

CHUNK_SIZE = 100_000       # Fetch size
TARGET_ROWS = 1_000_000    # Randomly sampled per month


def month_range(year, month):
    start = f"{year}-{month:02d}-01T00:00:00"
    if month == 12:
        end = f"{year+1}-01-01T00:00:00"
    else:
        end = f"{year}-{month+1:02d}-01T00:00:00"
    return start, end


def fetch_chunk(year, month, offset):
    start, end = month_range(year, month)

    soql = f"""
        SELECT tpep_pickup_datetime, tpep_dropoff_datetime,
               trip_distance, pulocationid, dolocationid,
               fare_amount, tip_amount, total_amount
        WHERE tpep_pickup_datetime >= '{start}'
          AND tpep_pickup_datetime < '{end}'
        ORDER BY tpep_pickup_datetime
        LIMIT {CHUNK_SIZE}
        OFFSET {offset}
    """

    url = f"{QUERY_URL}?app_token={APP_TOKEN}"
    response = requests.post(url, json={"query": soql})

    if response.status_code != 200:
        print(f"❌ Error {response.status_code}")
        print(response.text)
        return None

    return response.json() or None


def upload_to_hdfs(path):
    subprocess.run(["hdfs", "dfs", "-put", "-f", "./" + path, HDFS_PATH], check=True)
    print(f"⬆ Uploaded to HDFS: {path}")


def process_month(year, month):
    print(f"\n=== Processing {year}-{month:02d} ===")

    # Reservoir sampling buffer
    reservoir_df = None
    total_seen = 0
    offset = 0

    while total_seen < TARGET_ROWS * 3:   # reasonable safety ceiling
        print(f"Fetching rows {offset} – {offset + CHUNK_SIZE}...")

        rows = fetch_chunk(year, month, offset)
        if not rows:
            print("No more rows in API for this month.")
            break

        chunk_df = pd.DataFrame(rows)
        chunk_size = len(chunk_df)
        total_seen += chunk_size

        # First chunk → reservoir takes entire chunk
        if reservoir_df is None:
            reservoir_df = chunk_df.copy()
        else:
            # Probabilistically replace rows (reservoir sampling)
            combined = pd.concat([reservoir_df, chunk_df], ignore_index=True)
            reservoir_df = combined.sample(
                n=min(TARGET_ROWS, len(combined)),
                random_state=random.randint(1, 999999)
            )

        print(f"   → Total rows seen: {total_seen}, reservoir size: {len(reservoir_df)}")

        # Stop once we can guarantee a good random sample
        if len(reservoir_df) >= TARGET_ROWS:
            break

        offset += CHUNK_SIZE

    # Final trimming
    if reservoir_df is None:
        print("No data for this month.")
        return

    reservoir_df = reservoir_df.sample(
        n=min(TARGET_ROWS, len(reservoir_df)),
        random_state=random.randint(1, 999999)
    )

    print(f"✔ Final sample size {len(reservoir_df)} rows")

    # Save Parquet
    out_file = f"yellow_{year}-{month:02d}.parquet"
    reservoir_df.to_parquet(out_file, index=False)
    print(f"✔ Wrote {out_file}")

    upload_to_hdfs(out_file)
    os.remove(out_file)


def main():
    for year in range(2018, 2019):
        for month in range(1, 13):
            process_month(year, month)


if __name__ == "__main__":
    main()
