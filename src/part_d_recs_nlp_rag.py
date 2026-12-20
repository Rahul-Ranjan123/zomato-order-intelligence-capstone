"""Part D: Recommendations, Ticket Classification & Help-Center Retrieval.
Run from the repository root:  python src/part_d_recs_nlp_rag.py
"""
import json
import os
import re
import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())


def main() -> None:
    os.makedirs("data", exist_ok=True)

    # 1. Restaurant Recommendations (user-item matrix + cosine similarity on interactions.csv)
    interactions = pd.read_csv("data/interactions.csv")
    restaurants = pd.read_csv("data/restaurants.csv")

    users = sorted(interactions["user_id"].unique())
    items = sorted(interactions["restaurant_id"].unique())
    u_idx = {u: i for i, u in enumerate(users)}
    i_idx = {it: i for i, it in enumerate(items)}

    R_mat = np.zeros((len(users), len(items)), dtype=float)
    for row in interactions.itertuples(index=False):
        R_mat[u_idx[row.user_id], i_idx[row.restaurant_id]] = float(row.rating)

    # Item-item cosine similarity on centered ratings
    norms = np.linalg.norm(R_mat, axis=0, keepdims=True)
    norms[norms == 0] = 1.0
    R_norm = R_mat / norms
    item_sim = R_norm.T @ R_norm

    sample_user_id = users[0]
    u0 = u_idx[sample_user_id]
    user_ratings = R_mat[u0]
    scores = user_ratings @ item_sim
    # Exclude already rated items
    scores[user_ratings > 0] = -np.inf
    top_item_indices = np.argsort(scores)[::-1][:5]
    rec_rest_ids = [items[idx] for idx in top_item_indices]
    rec_names = restaurants.set_index("restaurant_id").reindex(rec_rest_ids)["cuisine"].tolist()

    # 2. Support Ticket Classification (tickets.csv)
    tickets = pd.read_csv("data/tickets.csv")
    X_train, X_test, y_train, y_test = train_test_split(
        tickets["text"].astype(str),
        tickets["category"].astype(str),
        test_size=0.2,
        random_state=2026,
        stratify=tickets["category"],
    )
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
    X_tr_vec = vec.fit_transform(X_train)
    X_te_vec = vec.transform(X_test)

    clf = LogisticRegression(max_iter=1000, random_state=2026)
    clf.fit(X_tr_vec, y_train)
    y_pred = clf.predict(X_te_vec)
    ticket_acc = accuracy_score(y_test, y_pred)
    ticket_f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)

    # 3. Help-Center Retrieval over golden_set.json using BM25
    with open("data/help_center.json", "r", encoding="utf-8") as f:
        docs = json.load(f)
    with open("data/golden_set.json", "r", encoding="utf-8") as f:
        golden = json.load(f)

    doc_ids = [d["doc_id"] for d in docs]
    corpus_tokens = [tokenize(d["text"]) for d in docs]
    bm25 = BM25Okapi(corpus_tokens)

    hits_at_1 = 0
    hits_at_3 = 0
    reciprocal_ranks = []

    for item in golden:
        q_tokens = tokenize(item["question"])
        ranked_indices = np.argsort(bm25.get_scores(q_tokens))[::-1]
        ranked_ids = [doc_ids[idx] for idx in ranked_indices]
        expected = item["expected_doc_id"]

        if ranked_ids[0] == expected:
            hits_at_1 += 1
        if expected in ranked_ids[:3]:
            hits_at_3 += 1
        if expected in ranked_ids:
            rank = ranked_ids.index(expected) + 1
            reciprocal_ranks.append(1.0 / rank)
        else:
            reciprocal_ranks.append(0.0)

    n_q = max(1, len(golden))
    recall_at_1 = hits_at_1 / n_q
    recall_at_3 = hits_at_3 / n_q
    mrr_at_3 = float(np.mean([1.0 / (ranked_ids.index(item["expected_doc_id"]) + 1) if item["expected_doc_id"] in [doc_ids[i] for i in np.argsort(bm25.get_scores(tokenize(item["question"])))[::-1][:3]] else 0.0 for item in golden]))

    summary = {
        "sample_user_id": int(sample_user_id),
        "top_5_recommended_restaurant_ids": [int(x) for x in rec_rest_ids],
        "top_5_recommended_cuisines": rec_names,
        "ticket_test_accuracy": round(float(ticket_acc), 4),
        "ticket_test_macro_f1": round(float(ticket_f1), 4),
        "golden_recall_at_1": round(float(recall_at_1), 4),
        "golden_recall_at_3": round(float(recall_at_3), 4),
        "golden_mrr_at_3": round(float(mrr_at_3), 4),
    }
    with open("data/part_d_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Sample user {sample_user_id} top-5 recs -> IDs: {rec_rest_ids} | Cuisines: {rec_names}")
    print(f"Ticket Classifier -> Accuracy: {ticket_acc:.3f} | Macro-F1: {ticket_f1:.3f}")
    print(f"Help-Center BM25 -> Recall@1: {recall_at_1:.3f} | Recall@3: {recall_at_3:.3f} | MRR@3: {mrr_at_3:.3f}")
    print("Saved summary to: data/part_d_metrics.json")


if __name__ == "__main__":
    main()
