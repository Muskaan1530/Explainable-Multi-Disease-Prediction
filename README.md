# Explainable Multi-Disease Prediction System (MediSight AI)

An explainable clinical decision support dashboard for Heart Disease, Diabetes, and Chronic Kidney Disease (CKD) risk prediction using Machine Learning, SHAP, and LIME, with a FastAPI backend, Docker support, and session audit logging.

Live UI: https://medisight-ai.streamlit.app
Repository: https://github.com/Muskaan1530/Explainable-Multi-Disease-Prediction

Features:
- Multi-disease risk inference (app.py, inference.py) with confidence scoring and model benchmarks.
- SHAP and LIME feature-level explainability.
- Patient ingestion and audit logs (audit_logs_dr_muskan.csv, audit_logs_dr_saloni.csv) with CSV export.
- FastAPI backend (api/main.py) and container setup (Dockerfile, docker-compose.yml, .dockerignore).

Deployment Note:
- Streamlit Cloud (medisight-ai.streamlit.app) runs the frontend UI and uses Local Fallback when no public API_BASE_URL is set.
- Hosting api/main.py publicly (e.g., Render) and adding API_BASE_URL in Streamlit Secrets enables live online inference.

Local Setup:
1. pip install -r requirements.txt
2. uvicorn api.main:app --reload --port 8000
3. streamlit run app.py

Docker Setup:
docker compose up --build
