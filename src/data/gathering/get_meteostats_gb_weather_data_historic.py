from datetime import datetime
from typing import List, Dict
import pandas as pd
import matplotlib.pyplot as plt
from meteostat import Stations, Hourly


def fetch_stations(region: str, target_names: List[str]) -> pd.DataFrame:
    """
    Fetch weather stations for a given region and filter by target names.

    Args:
        region (str): Region code (e.g., 'GB' for Great Britain).
        target_names (List[str]): List of substrings to match station names.

    Returns:
        pd.DataFrame: Filtered station metadata.
    """
    stations = Stations().region(region).fetch()
    mask = stations['name'].str.contains('|'.join(target_names), case=False, na=False)
    stations_filtered = stations[mask]
    print(stations_filtered[['name', 'icao', 'latitude', 'longitude', 'elevation']])
    return stations_filtered


def fetch_hourly_data(stations_df: pd.DataFrame, start: datetime, end: datetime) -> pd.DataFrame:
    """
    Fetch hourly Meteostat data for each station.

    Args:
        stations_df (pd.DataFrame): DataFrame containing station info.
        start (datetime): Start date.
        end (datetime): End date.

    Returns:
        pd.DataFrame: Combined hourly data for all stations.
    """
    data = {}
    for _, row in stations_df.iterrows():
        station_id = row.name
        df = Hourly(station_id, start, end).fetch()
        df["station"] = row["name"]
        data[row["name"]] = df
        print(f"✅ Loaded {row['name']}: {df.shape[0]} rows")

    combined = pd.concat(data.values()).reset_index().rename(columns={"time": "datetime"})
    return combined


def main():
    # Configuration
    region = "GB"
    target_names = ["Heathrow", "Manchester", "Aberdeen"]
    start = datetime(2024, 1, 1)
    end = datetime(2025, 12, 31)

    # Workflow
    stations = fetch_stations(region, target_names)
    combined = fetch_hourly_data(stations, start, end)
    print("Columns:", combined.columns.tolist())

    combined.to_pickle(r'../data_files/meteostats_gb_weather_raw.pkl')


if __name__ == "__main__":
    main()
