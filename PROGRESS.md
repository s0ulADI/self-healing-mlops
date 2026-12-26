# Progress Tracker

- [x] M0: Repo init, folders, .gitignore, pyproject.toml
- [x] M1: Centralized config (`src/config.py`) and smoke test
- [x] M2: Data preprocessing, XGBoost baseline, MLflow tracking & registry
- [x] M3: FastAPI serving (`/predict`, `/health`, `/reload`) + Pydantic schemas
- [x] M4: Traffic simulator with injectable covariate shift
- [x] M5: Evidently AI drift detection & alerting
- [x] M6: Automated retraining + champion/challenger promotion loop
- [x] M7: Docker, docker-compose, GitHub Actions CI, benchmarks, README
- [x] M8: Healer service (scheduled drift check, retraining, promotion and API reload)
- [x] M9: Real Kaggle data (deduplicated train/test/replay splits, realistic simulator, real benchmarks)

## Last Session Notes
- Current status: M1 to M9 built. `python -m src.models.train` prepares data, trains, registers `fraud-detector` and assigns `champion`.
- Synthetic data is used until `data/raw/creditcard.csv` exists. `bootstrap` then trains a new baseline, as `source.txt` records where the current one came from. The CSV is not in Git, so CI always uses synthetic data.
- `src.models.train` creates a fresh baseline: it moves `champion` without a comparison, resets the reference and deletes the training history. Use `src.models.retrain` for everything after that.
- Serve with `uvicorn src.api.main:app`. The alias is resolved to a version, and that exact version is loaded, so logged versions are always correct.
- Predictions are appended to `PREDICTIONS_LOG_PATH` as JSON lines, with the inputs nested under `features`.
- `python -m src.models.retrain [--force] [--notify-api]`: exit 0 completed (including skipped or rejected), 1 could not run. A failed `/reload` keeps the promotion; the API then serves the old model until it is reloaded.
- `/reload` has no authentication, and the log lock covers one process only: Compose publishes ports on localhost only and runs one API worker. Revisit both before a real deployment.
- Simulate traffic with `python -m src.monitoring.simulator --mode normal|drifted --clear-log`. Without `--clear-log`, runs mix in one log and dilute the drift.
- Accepted rows and their labels are saved to `LABELED_BATCH_PATH`, overwriting the previous batch. Drifted batches are shifted legitimate rows, 10% of them turned into fraud in the V columns that say least about known fraud.
- Check drift with `python -m src.monitoring.drift`: exit 0 healthy, 2 drift, 1 could not run. It uses the KS test because Evidently's default gives false alarms on small batches.
- pandas is pinned below 3: Evidently 0.7.23 cannot be imported with pandas 3.
- The baseline has three splits: train (the first reference), test, and replay, which only the simulator and Locust use. The retraining holdout is the test split plus 40% of the labeled batch.
- On promotion, the labeled batch becomes `reference.parquet` (so drift clears) and the accumulated training rows go to `training_history.parquet`.
- With `PROMOTION_MIN_F1_DELTA` at 0, a tie promotes the challenger, so a forced rerun on the same batch can overwrite `previous-champion`.
- Small batches make the promotion gate noisy; use `--n-samples 2000` with the simulator. After a promotion, `--mode normal` traffic counts as drift.
- Docker: `docker compose up --build` starts `mlflow`, then `bootstrap` (`src.models.bootstrap`, trains only if the champion or reference is missing), then `api`. `API_PORT` and `MLFLOW_PORT` change the host ports.
- In Docker, the prediction log is in the `prediction_logs` volume, not in `data/`: appends to a bind mount capped the API at about 35 requests per second. Run the simulator, drift check and retraining inside the `api` container so that they use it.
- MLflow rejects unknown host names with a 403 that its `/health` does not show; new clients must be added to `--allowed-hosts`.
- Docker and local runs share `data/` but have separate MLflow registries. Use one or the other: after switching, retrain a baseline with `src.models.train`.
- Dependencies are not locked, so image builds are not exactly reproducible.
- `/predict` scores a NumPy row with one XGBoost thread. The array has no column names, so it is built in `FEATURE_COLUMNS` order. It handles about 230 requests per second with a P95 of 64 ms (20 users); one CPU core is the limit.
- `python -m src.monitoring.healer [--once]` runs the loop (`healer` in Compose, every `HEAL_INTERVAL_SECONDS`). It also reloads the API whenever its version differs from `champion`. Do not retrain by hand while it runs.
- Without `--force`, retraining is skipped if the labeled batch itself has not drifted, or if a challenger trained on it was already rejected (MLflow run tag `rejected_batch`).
- The drift check reads only the last `DRIFT_WINDOW_ROWS` predictions.
- Next step: Suggested upgrades are automatic rollback to `previous-champion`, a Grafana dashboard and locked dependencies.
