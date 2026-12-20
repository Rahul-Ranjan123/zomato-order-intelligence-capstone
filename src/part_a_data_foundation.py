"""Part A: Data Foundation for Zomato Order Intelligence Platform.
Run from the repository root:  python src/part_a_data_foundation.py
"""
import os
import numpy as np
import pandas as pd


def parse_mixed_dates(series: pd.Series) -> pd.Series:
    """Parse mixed '%Y-%m-%d %H:%M' and '%d/%m/%Y %H:%M' timestamps."""
    s = series.astype(str).str.strip()
    parsed = pd.to_datetime(s, format="%Y-%m-%d %H:%M", errors="coerce")
    mask = parsed.isna()
    if mask.any():
        parsed.loc[mask] = pd.to_datetime(s.loc[mask], format="%d/%m/%Y %H:%M", errors="coerce")
    return parsed


def clean_currency(series: pd.Series) -> pd.Series:
    """Convert numeric or formatted strings like 'INR 1,250' into float INR values."""
    if pd.api.types.is_numeric_dtype(series):
        return series.astype(float)
    cleaned = (
        series.astype(str)
        .str.replace("INR", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
    )
    return pd.to_numeric(cleaned, errors="coerce")


def clean_city(series: pd.Series) -> pd.Series:
    """Normalize casing, extra spaces, and 'Bangalore' -> 'Bengaluru'."""
    norm = series.astype(str).str.strip().str.title()
    return norm.replace({"Bangalore": "Bengaluru"})


def main() -> None:
    os.makedirs("data", exist_ok=True)

    orders = pd.read_csv("data/orders.csv")
    restaurants = pd.read_csv("data/restaurants.csv")
    customers = pd.read_csv("data/customers.csv")
    anomaly_truth = pd.read_csv("data/anomaly_truth.csv")

    raw_rows = len(orders)
    orders = orders.drop_duplicates().copy()

    orders["order_ts"] = parse_mixed_dates(orders["order_ts"])
    orders["city"] = clean_city(orders["city"])
    orders["order_value_inr"] = clean_currency(orders["order_value_inr"])

    weather_clean = orders["weather"].astype(str).str.strip().str.lower()
    orders["weather"] = np.where(weather_clean.isin(["", "na", "nan", "none"]), np.nan, weather_clean)

    # Flag or handle impossible values before numeric imputation
    orders.loc[orders["items"] <= 0, "items"] = np.nan
    orders.loc[orders["distance_km"] < 0, "distance_km"] = np.nan

    for col in ["distance_km", "rider_load", "prep_time_min"]:
        orders[col] = pd.to_numeric(orders[col], errors="coerce")
        orders[col] = orders[col].fillna(orders[col].median())

    orders["items"] = pd.to_numeric(orders["items"], errors="coerce")
    orders["items"] = orders["items"].fillna(orders["items"].median()).round().astype(int)

    orders["weather"] = orders["weather"].fillna(orders["weather"].mode()[0])

    # Drop any row where order_id or order_ts is missing, then sort chronologically
    orders = orders.dropna(subset=["order_id", "order_ts"]).sort_values("order_ts").reset_index(drop=True)

    assert orders["order_id"].nunique() == len(orders), "Expected unique order_id after deduplication"
    assert (orders["items"] > 0).all(), "Expected positive item counts"
    assert (orders["distance_km"] > 0).all(), "Expected positive distance_km"

    clean_path = "data/orders_clean.csv"
    orders.to_csv(clean_path, index=False)

    print(f"Raw rows: {raw_rows} -> Deduplicated & cleaned rows: {len(orders)}")
    print(f"Restaurants: {len(restaurants)} | Customers: {len(customers)} | Anomaly truth IDs: {len(anomaly_truth)}")
    print(f"Saved clean dataset to: {clean_path}")


if __name__ == "__main__":
    main()
