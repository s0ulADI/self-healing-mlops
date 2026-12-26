# Progress Tracker

- [x] M0: Repo init, folders, .gitignore, pyproject.toml
- [x] M1: Centralized config (`src/config.py`) and smoke test
- [x] M2: Data preprocessing, XGBoost baseline, MLflow tracking & registry
- [x] M3: FastAPI serving (`/predict`, `/health`, `/reload`) + Pydantic schemas
- [ ] M4: Traffic simulator with injectable covariate shift
- [ ] M5: Evidently AI drift detection & alerting
- [ ] M6: Automated retraining + champion/challenger promotion loop
- [ ] M7: Docker, docker-compose, GitHub Actions CI, benchmarks, README

## Last Session Notes
- Current status: M1 to M3 built. `python -m src.models.train` prepares data, trains, registers `fraud-detector` and assigns `champion`.
- Synthetic data is used until `data/raw/creditcard.csv` exists.
- Every training run moves `champion` to the new version without a comparison; M6 must add the champion/challenger check.
- Serve with `uvicorn src.api.main:app`. The alias is resolved to a version, and that exact version is loaded, so logged versions are always correct.
- Predictions are appended to `PREDICTIONS_LOG_PATH` as JSON lines; the inputs are nested under `features`, so M5 must flatten them before the drift check.
- M6 must call `POST /reload` after moving `champion`. A failed reload returns 503 and keeps the old model.
- `/reload` has no authentication, and the log lock covers one process only: restrict the endpoint and run a single worker in M7, or revisit both.
- Next step: Build M4 (traffic simulator). The API rejects negative `Time` and `Amount`, so injected shifts must keep them at 0 or above.
