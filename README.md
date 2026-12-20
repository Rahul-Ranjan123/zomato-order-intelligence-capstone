# Zomato Order Intelligence Capstone

An end-to-end food delivery analytics, machine learning, NLP/retrieval, and API project covering Parts A through E using a synthetic dataset (seed `2026`).

## Project Structure

```text
zomato-order-intelligence-capstone/
├── data/
│   ├── generate_data.py
│   ├── orders_clean.csv
│   ├── orders_joined.csv
│   ├── restaurants.csv
│   ├── customers.csv
│   ├── interactions.csv
│   ├── tickets.csv
│   ├── help_center.json
│   └── part_d_metrics.json
├── models/
│   ├── xgb_delivery_time.joblib
│   ├── xgb_cancellation.joblib
│   └── isolation_forest_anomaly.joblib
├── src/
│   ├── part_a_data_foundation.py
│   ├── part_b_joins_features.py
│   ├── part_c_modeling.py
│   ├── part_d_recs_nlp_rag.py
│   └── part_e_api.py
├── requirements.txt
├── .gitignore
├── .dockerignore
├── VERIFICATION_LOG.md
└── README.md
