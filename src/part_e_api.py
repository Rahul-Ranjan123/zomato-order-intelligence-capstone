"""Part E: FastAPI Service for Zomato Order Intelligence Platform.
Run from the repository root:  uvicorn src.part_e_api:app --reload --port 8000
"""
import json
import re
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

app = FastAPI(title="Zomato Order Intelligence API", version="1.0.0")

DATA_DIR = Path("data")
MODELS_DIR = Path("models")

xgb_eta = joblib.load(MODELS_DIR / "xgb_delivery_time.joblib")
xgb_can = joblib.load(MODELS_DIR / "xgb_cancellation.joblib")
anom_bundle = joblib.load(MODELS_DIR / "isolation_forest_anomaly.joblib")

restaurants_df = pd.read_csv(DATA_DIR / "restaurants.csv")
customers_df = pd.read_csv(DATA_DIR / "customers.csv")
interactions_df = pd.read_csv(DATA_DIR / "interactions.csv")
tickets_df = pd.read_csv(DATA_DIR / "tickets.csv")

with open(DATA_DIR / "help_center.json", "r", encoding="utf-8") as f:
    help_docs = json.load(f)


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())


bm25 = BM25Okapi([tokenize(d["text"]) for d in help_docs])

# Build item-item cosine similarity matrix for restaurant recommendations
users = sorted(interactions_df["user_id"].unique())
items = sorted(interactions_df["restaurant_id"].unique())
u_idx = {u: i for i, u in enumerate(users)}
i_idx = {it: i for i, it in enumerate(items)}

R_mat = np.zeros((len(users), len(items)), dtype=float)
for row in interactions_df.itertuples(index=False):
    R_mat[u_idx[row.user_id], i_idx[row.restaurant_id]] = float(row.rating)

norms = np.linalg.norm(R_mat, axis=0, keepdims=True)
norms[norms == 0] = 1.0
item_sim = (R_mat / norms).T @ (R_mat / norms)
rest_lookup = restaurants_df.set_index("restaurant_id").to_dict(orient="index")

# Fit TF-IDF + Logistic Regression ticket classifier on tickets.csv
ticket_vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
X_tickets = ticket_vec.fit_transform(tickets_df["text"].astype(str))
ticket_clf = LogisticRegression(max_iter=1000, random_state=2026)
ticket_clf.fit(X_tickets, tickets_df["category"].astype(str))


class OrderRequest(BaseModel):
    customer_id: int = 1
    restaurant_id: int = 1
    city: str = "Bengaluru"
    items: int = 2
    order_value_inr: float = 450.0
    distance_km: float = 3.5
    prep_time_min: float = 18.0
    rider_load: float = 2.0
    weather: str = "clear"
    payment_mode: str = "upi"
    promo_used: int = 0
    order_hour: int = 20
    order_dayofweek: int = 4


class PolicyQuery(BaseModel):
    question: str
    top_k: int = 3


class RecommendationRequest(BaseModel):
    user_id: int = 1
    top_k: int = 5


class TicketRequest(BaseModel):
    text: str


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "service": "zomato-order-intelligence"}


@app.post("/predict-order")
def predict_order(req: OrderRequest) -> dict:
    rest_row = restaurants_df[restaurants_df["restaurant_id"] == req.restaurant_id]
    cust_row = customers_df[customers_df["customer_id"] == req.customer_id]

    rating = float(rest_row["rating"].iloc[0]) if not rest_row.empty else 4.1
    avg_prep_min = float(rest_row["avg_prep_min"].iloc[0]) if not rest_row.empty else 18.0
    price_tier = int(rest_row["price_tier"].iloc[0]) if not rest_row.empty else 2
    cuisine = str(rest_row["cuisine"].iloc[0]) if not rest_row.empty else "Biryani"

    monthly_orders = float(cust_row["monthly_orders"].iloc[0]) if not cust_row.empty else 4.0
    avg_order_value_inr = float(cust_row["avg_order_value_inr"].iloc[0]) if not cust_row.empty else 400.0
    promo_share = float(cust_row["promo_share"].iloc[0]) if not cust_row.empty else 0.2
    late_night_share = float(cust_row["late_night_share"].iloc[0]) if not cust_row.empty else 0.1

    is_peak_hour = int(19 <= req.order_hour <= 21)

    row = pd.DataFrame([{
        "items": req.items,
        "order_value_inr": req.order_value_inr,
        "distance_km": req.distance_km,
        "prep_time_min": req.prep_time_min,
        "rider_load": req.rider_load,
        "promo_used": req.promo_used,
        "rating": rating,
        "avg_prep_min": avg_prep_min,
        "price_tier": price_tier,
        "monthly_orders": monthly_orders,
        "avg_order_value_inr": avg_order_value_inr,
        "promo_share": promo_share,
        "late_night_share": late_night_share,
        "order_hour": req.order_hour,
        "order_dayofweek": req.order_dayofweek,
        "is_peak_hour": is_peak_hour,
        "city": req.city,
        "weather": req.weather,
        "payment_mode": req.payment_mode,
        "cuisine": cuisine,
    }])

    pred_eta = float(xgb_eta.predict(row)[0])
    cancel_prob = float(xgb_can.predict_proba(row)[0, 1])

    anom_feats = anom_bundle["features"]
    anom_row = pd.DataFrame([{
        "items": req.items,
        "order_value_inr": req.order_value_inr,
        "distance_km": req.distance_km,
        "delivery_time_min": pred_eta,
    }])[anom_feats]
    X_anom = anom_bundle["scaler"].transform(anom_row)
    is_anomaly = bool(anom_bundle["model"].predict(X_anom)[0] == -1)

    return {
        "predicted_delivery_time_min": round(pred_eta, 2),
        "cancellation_probability": round(cancel_prob, 4),
        "is_anomalous_order": is_anomaly,
    }


@app.post("/retrieve-policy")
def retrieve_policy(q: PolicyQuery) -> dict:
    scores = bm25.get_scores(tokenize(q.question))
    top_idx = np.argsort(scores)[::-1][: max(1, q.top_k)]
    matches = [
        {
            "doc_id": help_docs[int(i)]["doc_id"],
            "score": round(float(scores[int(i)]), 4),
            "text": help_docs[int(i)]["text"],
        }
        for i in top_idx
    ]
    return {"question": q.question, "matches": matches}


@app.post("/recommend-restaurants")
def recommend_restaurants(req: RecommendationRequest) -> dict:
    k = max(1, min(req.top_k, len(items)))
    if req.user_id in u_idx:
        user_ratings = R_mat[u_idx[req.user_id]]
        scores = user_ratings @ item_sim
        scores[user_ratings > 0] = -np.inf
        top_indices = np.argsort(scores)[::-1][:k]
    else:
        avg_ratings = np.where(R_mat > 0, R_mat, np.nan)
        mean_scores = np.nanmean(avg_ratings, axis=0)
        mean_scores = np.nan_to_num(mean_scores, nan=0.0)
        top_indices = np.argsort(mean_scores)[::-1][:k]

    recs = []
    for idx in top_indices:
        rest_id = int(items[int(idx)])
        meta = rest_lookup.get(rest_id, {})
        recs.append({
            "restaurant_id": rest_id,
            "cuisine": meta.get("cuisine"),
            "city": meta.get("city"),
            "rating": meta.get("rating"),
        })

    return {"user_id": req.user_id, "recommendations": recs}


@app.post("/classify-ticket")
def classify_ticket(req: TicketRequest) -> dict:
    vec_q = ticket_vec.transform([req.text])
    pred_cat = str(ticket_clf.predict(vec_q)[0])
    probs = ticket_clf.predict_proba(vec_q)[0]
    confidence = float(np.max(probs))
    return {
        "text": req.text,
        "predicted_category": pred_cat,
        "confidence": round(confidence, 4),
    }
