# Verification Log — Zomato Order Intelligence Capstone

**Date:** 2026-12-20  
**Environment:** Windows, Python `.venv`, FastAPI + Uvicorn (`http://127.0.0.1:8000`)

## Pipeline & Server Setup
* Executed data generation and pipeline scripts across Parts A–D (`data/`, `src/`, `models/`).
* Started FastAPI server with: `uvicorn src.part_e_api:app --reload --port 8000`
* Verified clean startup (`Application startup complete.`) and automatic reload (`StatReload`) after adding `/recommend-restaurants` and `/classify-ticket`.

## Swagger UI Endpoint Verification (`http://127.0.0.1:8000/docs`)
* **`GET /health`:** Verified service health and OpenAPI schema.
* **`POST /predict-order`:** Verified HTTP `200` response returning `predicted_delivery_time_min`, `cancellation_probability`, and `is_anomalous_order`.
* **`POST /retrieve-policy`:** Verified HTTP `200` response returning ranked BM25 policy matches (`ZPOL-PY-01`, `ZPOL-RF-03`, `ZPOL-RF-02`).
* **`POST /recommend-restaurants`:** Verified HTTP `200` response returning top-5 recommended restaurants (`restaurant_id`s `42`, `46`, `5`, `59`, `74`).
* **`POST /classify-ticket`:** Verified HTTP `200` response for `"My food arrived cold and the seal was broken"` (`predicted_category: "food_quality"`, `confidence: 0.665`).

## Clean Shutdown
* Stopped Uvicorn cleanly in Command Prompt with `Ctrl + C` (`Finished server process`, `Stopping reloader process`).
