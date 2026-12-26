# Progress Tracker

- [x] M0: Repo init, folders, .gitignore, pyproject.toml
- [x] M1: Centralized config (`src/config.py`) and smoke test
- [x] M2: Data preprocessing, XGBoost baseline, MLflow tracking & registry
- [x] M3: FastAPI serving (`/predict`, `/health`, `/reload`) + Pydantic schemas
- [x] M4: Traffic simulator with injectable covariate shift
- [x] M5: Evidently AI drift detection & alerting
- [ ] M6: Automated retraining + champion/challenger promotion loop
- [ ] M7: Docker, docker-compose, GitHub Actions CI, benchmarks, README

## Last Session Notes
- Current status: M1 to M5 built. `python -m src.models.train` prepares data, trains, registers `fraud-detector` and assigns `champion`.
- Synthetic data is used until `data/raw/creditcard.csv` exists.
- Every training run moves `champion` to the new version without a comparison; M6 must add the champion/challenger check.
- Serve with `uvicorn src.api.main:app`. The alias is resolved to a version, and that exact version is loaded, so logged versions are always correct.
- Predictions are appended to `PREDICTIONS_LOG_PATH` as JSON lines, with the inputs nested under `features`.
- M6 must call `POST /reload` after moving `champion`. A failed reload returns 503 and keeps the old model.
- `/reload` has no authentication, and the log lock covers one process only: restrict the endpoint and run a single worker in M7, or revisit both.
- Simulate traffic with `python -m src.monitoring.simulator --mode normal|drifted --clear-log`. Without `--clear-log`, runs mix in one log and dilute the drift.
- Accepted rows and their labels are saved to `LABELED_BATCH_PATH`, overwriting the previous batch. Drifted batches have 10% fraud, with a signal the first model does not know.
- Check drift with `python -m src.monitoring.drift`: exit 0 healthy, 2 drift, 1 could not run. It uses the KS test because Evidently's default gives false alarms on small batches.
- pandas is pinned below 3: Evidently 0.7.23 cannot be imported with pandas 3.
- Next step: Build M6 (retraining + promotion). Retrain on reference plus labeled batch, and compare champion and challenger on held-out labeled rows. Simulated normal rows come from the training split, so scores on them are optimistic.
