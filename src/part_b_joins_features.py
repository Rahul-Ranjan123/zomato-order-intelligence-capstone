"""Part B: Joins & Modeling Dataset for Zomato Order Intelligence Platform.
Run from the repository root:  python src/part_b_joins_features.py
"""
import os
import pandas as pd


def main() -> None:
    os.makedirs("data", exist_ok=True)

    orders = pd.read_csv("data/orders_clean.csv", parse_dates=["order_ts"])
    restaurants = pd.read_csv("data/restaurants.csv")
    customers = pd.read_csv("data/customers.csv")
    anomaly_truth = pd.read_csv("data/anomaly_truth.csv")

    # Join orders with restaurants and customers on their respective IDs
    df = orders.merge(restaurants, on="restaurant_id", how="left", suffixes=("", "_rest"))
    df = df.merge(customers, on="customer_id", how="left", suffixes=("", "_cust"))

    # Resolve city cleanly (prefer order city, fallback to customer city)
    if "city_cust" in df.columns:
        df["city"] = df["city"].fillna(df["city_cust"])

    # Mark ground-truth anomaly orders for later evaluation
    anomaly_ids = set(anomaly_truth["order_id"].tolist())
    df["is_anomaly_truth"] = df["order_id"].isin(anomaly_ids).astype(int)

    # Basic time features from order_ts
    df["order_hour"] = df["order_ts"].dt.hour
    df["order_dayofweek"] = df["order_ts"].dt.dayofweek
    df["is_peak_hour"] = df["order_hour"].between(19, 21).astype(int)

    assert len(df) == len(orders), "Row count changed after left joins"

    out_path = "data/orders_joined.csv"
    df.to_csv(out_path, index=False)

    print(f"Joined rows: {len(df)} | Columns: {len(df.columns)}")
    print(f"Anomaly truth flagged in joined data: {int(df['is_anomaly_truth'].sum())}")
    print(f"Saved joined dataset to: {out_path}")


if __name__ == "__main__":
    main()
