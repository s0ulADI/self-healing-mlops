# Self-Healing MLOps: Fraud Detection

[![CI](https://github.com/s0ulADI/self-healing-mlops/actions/workflows/ci.yml/badge.svg)](https://github.com/s0ulADI/self-healing-mlops/actions/workflows/ci.yml)

Fraud patterns change, and a model that was accurate at launch quietly stops catching fraud. This pipeline detects the shift in live traffic, retrains, and swaps in the new model without downtime, but only if it scores at least as well as the current one on data neither has seen.

## Architecture

```mermaid
flowchart LR
    SIM[Traffic simulator] -->|transactions| API[FastAPI /predict]
    API -->|features and scores| LOG[(JSONL log)]
    SIM -->|labeled batch| GATE
    LOG --> DRIFT{Evidently drift check}
    DRIFT -->|healthy| STOP[Keep champion]
    DRIFT -->|drift| GATE{Retrain, then champion vs. challenger}
    GATE -->|challenger loses| STOP
    GATE -->|challenger wins| REG[(MLflow Registry)]
    REG -->|champion alias| RELOAD[FastAPI /reload]
    RELOAD -->|hot swap| API
```

## Engineering highlights

- **Metrics for imbalanced data:** models are judged on F1, precision, recall and PR-AUC, never on accuracy, which looks excellent for a model that catches no fraud.
- **Fair promotion gate:** champion and challenger are scored on the same holdout, which contains drifted rows and nothing either model was trained on.
- **Zero-downtime hot reload:** `/reload` swaps the model in memory. If loading fails, the current model keeps serving.
- **One-step rollback:** each promotion saves the old version under `@previous-champion`.
- **Drift that clears:** after a promotion, the new traffic becomes the drift reference, so the same shift does not trigger retraining forever.
- **One-command stack:** Docker Compose starts MLflow, trains the first model if there is none, and then starts the API.

**Stack:** Python 3.11, XGBoost, FastAPI, MLflow, Evidently AI, Docker Compose, GitHub Actions, Locust

## Performance and recovery

Measured on synthetic data with the Docker stack and the demo below (2,000 drifted transactions). The old champion caught 0 of the 200 drifted frauds.

| Stage | F1 | PR-AUC | Evaluated on |
|---|---|---|---|
| Baseline | 0.607 | 0.688 | Original test split |
| Drifted (old champion) | 0.246 | 0.244 | Shared holdout: original test split + 40% of the drifted batch |
| Self-healed (new champion) | 0.900 | 0.950 | Same shared holdout |

| Load test (`/predict`) | Result |
|---|---|
| Requests per second | 232 |
| P95 latency | 64 ms |
| Setup | 20 Locust users for 25 s, one API worker, Docker Desktop on a laptop (Intel i5-13420H) that also ran Locust |

The self-healed score is not directly comparable to the baseline, because the holdouts differ. Simulated batches are random, so a rerun gives slightly different scores. Baseline scores are in the `bootstrap` log; the other two are in the `retrain` run in MLflow. Without `data/raw/creditcard.csv` ([Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)), the pipeline uses synthetic data, and the drift is always simulated.

## Quickstart

Requires Docker with Compose.

```bash
docker compose up --build
```

- API docs: http://localhost:8000/docs
- MLflow: http://localhost:5000

If a port is taken, set `API_PORT` or `MLFLOW_PORT`. The stack shares `data/` with your local checkout, and its first start trains a new baseline there. The prediction log is kept in a Docker volume, because appending to a bind mount is slow on Docker Desktop.

## Watch it heal

With the stack running, open a second terminal:

```bash
# 1. Send drifted traffic with a fraud pattern the model has never seen
docker compose exec api python -m src.monitoring.simulator --mode drifted --n-samples 2000 --clear-log

# 2. Detect the drift, retrain, promote the winner and hot-swap the API
docker compose exec api python -m src.models.retrain --notify-api

# 3. Check that the new version is live and the drift has cleared
curl http://localhost:8000/health
docker compose exec api python -m src.monitoring.drift
```

## Load test

```bash
pip install -e ".[dev]"
locust --headless -u 20 -r 10 -t 30s --host http://127.0.0.1:8000
```

Load-test requests are logged like real traffic. Run the demo with `--clear-log` afterwards, as above.

## Development

```bash
pip install -e ".[dev]"
ruff check .
ruff format --check .
pytest -v
```

## Limitations

- Neither the API nor MLflow has authentication, so Compose publishes both on localhost only.
- The API runs one worker, because the prediction log and the loaded model belong to one process.
- Retraining is started by a command; a scheduler such as cron or Airflow would run it in production.
