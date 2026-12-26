# Progress Tracker

- [x] M0: Repo init, folders, .gitignore, pyproject.toml
- [x] M1: Centralized config (`src/config.py`) and smoke test
- [x] M2: Data preprocessing, XGBoost baseline, MLflow tracking & registry
- [ ] M3: FastAPI serving (`/predict`, `/health`) + Pydantic schemas
- [ ] M4: Traffic simulator with injectable covariate shift
- [ ] M5: Evidently AI drift detection & alerting
- [ ] M6: Automated retraining + champion/challenger promotion loop
- [ ] M7: Docker, docker-compose, GitHub Actions CI, benchmarks, README

## Last Session Notes
- Current status: M1 and M2 built. `python -m src.models.train` prepares data, trains, registers `fraud-detector` and assigns `champion`.
- Synthetic data is used until `data/raw/creditcard.csv` exists.
- Every training run moves `champion` to the new version without a comparison; M6 must add the champion/challenger check.
- Next step: Build M3 (FastAPI serving). Load with `mlflow.xgboost.load_model` to get `predict_proba`; the pyfunc flavor returns class labels only.