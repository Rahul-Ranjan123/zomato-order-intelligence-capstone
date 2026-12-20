"""Part C: Predictive & Anomaly Modeling for Zomato Order Intelligence Platform.
Run from the repository root:  python src/part_c_modeling.py
"""
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest, RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier, XGBRegressor


def main() -> None:
    os.makedirs("models", exist_ok=True)
    os.makedirs("data", exist_ok=True)

    df = pd.read_csv("data/orders_joined.csv", parse_dates=["order_ts"])
    df = df.sort_values("order_ts").reset_index(drop=True)

    # Time-aware 80/20 split (chronological, no random leakage)
    split_idx = int(len(df) * 0.8)
    train_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()

    num_cols = [
        "items",
        "order_value_inr",
        "distance_km",
        "prep_time_min",
        "rider_load",
        "promo_used",
        "rating",
        "avg_prep_min",
        "price_tier",
        "monthly_orders",
        "avg_order_value_inr",
        "promo_share",
        "late_night_share",
        "order_hour",
        "order_day_of_week" if "order_day_of_week" in df.columns else "order_dayofweek",
        "is_peak_hour",
    ]
    cat_cols = ["city", "weather", "payment_mode", "cuisine"]

    num_cols = [c for c in num_cols if c in df.columns]
    cat_cols = [c for c in cat_cols if c in df.columns]
    feature_cols = num_cols + cat_cols

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ]
    )

    # 1. Delivery time regression (delivery_time_min)
    y_eta_train = train_df["delivery_time_min"]
    y_eta_test = test_df["delivery_time_min"]

    rf_eta = Pipeline([
        ("prep", preprocessor),
        ("model", RandomForestRegressor(n_estimators=120, random_state=2026, n_jobs=-1)),
    ])
    xgb_eta = Pipeline([
        ("prep", preprocessor),
        ("model", XGBRegressor(n_estimators=150, learning_rate=0.08, max_depth=6, random_state=2026, n_jobs=-1)),
    ])

    rf_eta.fit(train_df[feature_cols], y_eta_train)
    xgb_eta.fit(train_df[feature_cols], y_eta_train)

    eta_pred = xgb_eta.predict(test_df[feature_cols])
    eta_mae = mean_absolute_error(y_eta_test, eta_pred)
    eta_r2 = r2_score(y_eta_test, eta_pred)

    # 2. Cancellation classification (cancelled) — avoid leaky refund_issued feature
    y_can_train = train_df["cancelled"].astype(int)
    y_can_test = test_df["cancelled"].astype(int)

    pos_count = max(1, int((y_can_train == 1).sum()))
    neg_count = max(1, int((y_can_train == 0).sum()))
    scale_pos_weight = neg_count / pos_count

    rf_can = Pipeline([
        ("prep", preprocessor),
        ("model", RandomForestClassifier(n_estimators=120, class_weight="balanced", random_state=2026, n_jobs=-1)),
    ])
    xgb_can = Pipeline([
        ("prep", preprocessor),
        (
            "model",
            XGBClassifier(
                n_estimators=150,
                learning_rate=0.08,
                max_depth=5,
                scale_pos_weight=scale_pos_weight,
                eval_metric="logloss",
                random_state=2026,
                n_jobs=-1,
            ),
        ),
    ])

    rf_can.fit(train_df[feature_cols], y_can_train)
    xgb_can.fit(train_df[feature_cols], y_can_train)

    can_prob = xgb_can.predict_proba(test_df[feature_cols])[:, 1]
    can_pred = (can_prob >= 0.5).astype(int)
    can_auc = roc_auc_score(y_can_test, can_prob)
    can_f1 = f1_score(y_can_test, can_pred, zero_division=0)

    # 3. Anomaly detection (Isolation Forest evaluated against is_anomaly_truth)
    anom_features = [c for c in ["items", "order_value_inr", "distance_km", "delivery_time_min"] if c in df.columns]
    scaler_anom = StandardScaler()
    X_anom_train = scaler_anom.fit_transform(train_df[anom_features])
    X_anom_test = scaler_anom.transform(test_df[anom_features])

    iso = IsolationForest(n_estimators=150, contamination=0.01, random_state=2026)
    iso.fit(X_anom_train)
    anom_pred_test = (iso.predict(X_anom_test) == -1).astype(int)
    y_anom_test = test_df["is_anomaly_truth"].astype(int)

    anom_prec = precision_score(y_anom_test, anom_pred_test, zero_division=0)
    anom_rec = recall_score(y_anom_test, anom_pred_test, zero_division=0)
    anom_f1 = f1_score(y_anom_test, anom_pred_test, zero_division=0)

    joblib.dump(rf_eta, "models/rf_delivery_time.joblib")
    joblib.dump(xgb_eta, "models/xgb_delivery_time.joblib")
    joblib.dump(rf_can, "models/rf_cancellation.joblib")
    joblib.dump(xgb_can, "models/xgb_cancellation.joblib")
    joblib.dump({"scaler": scaler_anom, "model": iso, "features": anom_features}, "models/isolation_forest_anomaly.joblib")

    print(f"Train rows: {len(train_df)} | Test rows: {len(test_df)}")
    print(f"ETA (XGBoost Test) -> MAE: {eta_mae:.2f} min | R2: {eta_r2:.3f}")
    print(f"Cancellation (XGBoost Test) -> ROC-AUC: {can_auc:.3f} | F1: {can_f1:.3f}")
    print(f"Anomaly (IsolationForest Test) -> Precision: {anom_prec:.3f} | Recall: {anom_rec:.3f} | F1: {anom_f1:.3f}")
    print("Saved trained models to: models/")


if __name__ == "__main__":
    main()
