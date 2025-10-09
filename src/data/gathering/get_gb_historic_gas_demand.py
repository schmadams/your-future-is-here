import requests
import pandas as pd
import pickle
import warnings
import time
import os

warnings.filterwarnings("ignore")

# -----------------------------
# CONFIG
# -----------------------------
BASE_URL = "https://api.nationalgas.com/operationaldata/v1/publications/gasday"
HEADERS = {
    "Accept": "application/json",
    "Content-Type": "application/json",
    "User-Agent": "NTSGasDemandApp/1.1"
}
OUTPUT_PICKLE = r"../data_files/nts_actual_demand.pkl"
PUBLICATION_IDS = ["PUBOB28"]  # NTS Actual Demand (Actual D+1)
SLEEP_SECONDS = 3

def fetch_gasday_data(from_date: str, to_date: str) -> dict:
    """Fetch gas day data from National Gas API for the given date range."""
    payload = {
        "fromDate": from_date,
        "toDate": to_date,
        "publicationIds": PUBLICATION_IDS,
        "latestValue": "Y"
    }

    response = requests.post(BASE_URL, json=payload, headers=HEADERS)
    if response.status_code != 200:
        raise RuntimeError(f"API request failed ({response.status_code}): {response.text}")

    return response.json()

def extract_actual_demand(data) -> pd.DataFrame:
    """Extract and flatten NTS Actual Demand records."""
    records = []
    for pub in data:
        for p in pub.get('publications', []):
            records.append({
                'publicationId': pub['publicationId'],
                'publicationName': pub['publicationName'],
                'applicableFor': p['applicableFor'],
                'applicableAt': p['applicableAt'],
                'value': float(p['value']),
                'generatedTimeStamp': p['generatedTimeStamp'],
                'qualityIndicator': p['qualityIndicator'],
                'substituted': p['substituted'],
                'createdDate': p['createdDate']
            })

    df = pd.DataFrame(records)
    if not df.empty:
        df['applicableFor'] = pd.to_datetime(df['applicableFor'])
        df['applicableAt'] = pd.to_datetime(df['applicableAt'])
        df['generatedTimeStamp'] = pd.to_datetime(df['generatedTimeStamp'])
        df['createdDate'] = pd.to_datetime(df['createdDate'])

    return df

def load_existing_pickle(output_file: str) -> pd.DataFrame:
    """Load existing pickle data, or return empty DataFrame if none."""
    if os.path.exists(output_file):
        try:

            print(f"📂 Loaded {len(df)} existing records from {output_file}")
            return df
        except Exception as e:
            print(f"⚠️ Failed to load existing pickle: {e}")
    return pd.DataFrame()

def save_to_pickle(df: pd.DataFrame, output_file: str):
    """Save DataFrame to pickle."""
    df.to_pickle(output_file)
    print(f"💾 Saved {len(df)} total records to {output_file}")

def fetch_and_append_range(start_date, end_date, output_file):
    """
    Fetch NTS Actual Demand for a range of gas days,
    append new data to the pickle, and remove duplicates by date.
    """
    existing_df = load_existing_pickle(output_file)

    for date in pd.date_range(start_date, end_date, freq='D'):
        day_str = date.strftime("%Y-%m-%d")

        try:
            time.sleep(SLEEP_SECONDS)
            data = fetch_gasday_data(day_str, day_str)
            new_df = extract_actual_demand(data)

            if new_df.empty:
                print(f"⚠️ No records for {day_str}")
                continue
            existing_df = pd.read_pickle(output_file)
            # Combine and deduplicate
            combined_df = pd.concat([existing_df, new_df], ignore_index=True)
            combined_df.drop_duplicates(subset=["applicableFor"], keep="last", inplace=True)
            combined_df.sort_values("applicableFor", inplace=True)

            # Save after each successful day
            save_to_pickle(combined_df, output_file)

            print(f"✅ Added {len(new_df)} records for {day_str}")

        except Exception as e:
            print(f"❌ Error fetching {day_str}: {e}")

# -----------------------------
# MAIN
# -----------------------------
if __name__ == "__main__":
    start = pd.Timestamp("2024-01-01")
    end = pd.Timestamp("2025-10-05")
    fetch_and_append_range(start, end, OUTPUT_PICKLE)
