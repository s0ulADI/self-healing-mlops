# Self-Healing MLOps: Fraud Detection

[![CI](https://github.com/s0ulADI/self-healing-mlops/actions/workflows/ci.yml/badge.svg)](https://github.com/s0ulADI/self-healing-mlops/actions/workflows/ci.yml)

Fraud patterns change, and a model that was accurate at launch quietly stops catching fraud. This pipeline detects the shift in live traffic, retrains, and swaps in the new model by itself and without downtime, but only if it scores at least as well as the current one on data neither has seen.

## Architecture

```mermaid
flowchart LR
    SIM[Traffic simulator] -->|transactions| API[FastAPI /predict]
    API -->|features and scores| LOG[(JSONL log)]
    SIM -->|labeled batch| GATE
    LOG --> DRIFT{Evidently drift check}
    TIMER[Healer service] -->|every 5 minutes| DRIFT
    TIMER -->|new labels| CHECK{Champion worse than previous?}
    CHECK -->|yes: roll back| REG
    DRIFT -->|healthy| STOP[Keep champion]
    DRIFT -->|drift| GATE{Retrain, then champion vs. challenger}
    GATE -->|challenger loses| STOP
    GATE -->|challenger wins| REG[(MLflow Registry)]
    REG -->|champion alias| RELOAD[FastAPI /reload]
    RELOAD -->|hot swap| API
```

## Engineering highlights

- **Heals without manual steps:** a healer service checks recent traffic at an interval. It waits for labels that contain the drift, does not retry a rejected batch, and repeats a reload the API missed.
- **Metrics for imbalanced data:** models are judged on F1, precision, recall and PR-AUC, never on accuracy, which looks excellent for a model that catches no fraud.
- **Fair promotion gate:** champion and challenger are scored on the same holdout, which contains drifted rows and nothing either model was trained on. Duplicates are removed before splitting, and simulated traffic comes from rows set aside for it.
- **Zero-downtime hot reload:** `/reload` swaps the model in memory. If loading fails, the current model keeps serving.
- **Automatic rollback:** when new labels arrive, the champion is compared with `@previous-champion`. If it is clearly worse, the alias, drift reference and training history all go back, and the API reloads at once. An interrupted rollback is finished at the next check.
- **Drift that clears:** after a promotion, the new traffic becomes the drift reference, so the same shift does not trigger retraining forever.
- **One-command stack:** Docker Compose starts MLflow, trains the first model if there is none, and then starts the API, the healer and the dashboard.

**Stack:** Python 3.11, XGBoost, FastAPI, Streamlit, MLflow, Evidently AI, Docker Compose, GitHub Actions, Locust

## Performance and recovery

Measured on the [Kaggle credit card dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud): 284,807 real transactions, 492 of them fraud. The drift is simulated: 2,000 real legitimate transactions are shifted, and 200 of them become a new kind of fraud. The old model caught none of the 200.

| Model | Evaluated on | F1 | Precision | Recall | PR-AUC |
|---|---|---|---|---|---|
| Old champion | Original transactions | 0.832 | 0.911 | 0.766 | 0.795 |
| Old champion | Drifted transactions | 0.000 | 0.000 | 0.000 | 0.087 |
| Self-healed | Drifted transactions | 0.961 | 1.000 | 0.925 | 0.971 |
| Self-healed | Original transactions | 0.830 | 0.890 | 0.777 | 0.790 |

The new model learned the new fraud and still catches the old kind. The promotion gate scores both parts together: F1 rose from 0.569 to 0.891. All scores are on held-out rows, 94 original and 80 drifted frauds, so small differences are not meaningful. The simulated fraud is a clear pattern; real new fraud would be harder to learn.

The healed model was live 112 seconds after the drifted traffic ended, with a check every 30 seconds.

| Load test (`/predict`) | Result |
|---|---|
| Requests per second | 231 |
| P95 latency | 62 ms |
| Setup | 20 Locust users for 25 s, real transactions, one API worker, healer stopped, Docker Desktop on a laptop (Intel i5-13420H) that also ran Locust |

## Quickstart

Requires Docker with Compose.

For real data, download `creditcard.csv` from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (free account) into `data/raw/`. Without it, the pipeline uses synthetic data. If you add it later, the next start trains a new baseline on it.

```bash
docker compose up --build
```

- Dashboard: http://127.0.0.1:8501
- API docs: http://localhost:8000/docs
- MLflow: http://localhost:5000

If a port is taken, set `API_PORT`, `MLFLOW_PORT` or `UI_PORT`. The stack shares `data/` with your local checkout, and its first start trains a new baseline there. The prediction log is kept in a Docker volume, because appending to a bind mount is slow on Docker Desktop.

## Dashboard

The Streamlit dashboard at http://127.0.0.1:8501 runs the demos below without a terminal:

- **Overview:** what the API is serving, and how each model version compared with the champion at the time. Rolled-back versions are marked.
- **Upload & Predict:** score up to 5,000 transactions from a CSV or Parquet file, see what was flagged, and download the results.
- **Drift Report:** the latest drift check and the full Evidently report.
- **Demo Controls:** send normal, drifted or wrongly labeled traffic, and request a rollback.

A rollback button that acts by itself could collide with the healer. It leaves a request in MLflow instead, and the healer carries it out, usually within seconds.

## Watch it heal

Start the stack with a short check interval (the default is 5 minutes):

```bash
HEAL_INTERVAL_SECONDS=30 docker compose up --build -d
```

In PowerShell, run `$env:HEAL_INTERVAL_SECONDS=30` first, then `docker compose up --build -d`.

```bash
# 1. Send drifted traffic with a fraud pattern the model has never seen
docker compose exec api python -m src.monitoring.simulator --mode drifted --n-samples 2000 --clear-log

# 2. Watch the healer detect it, retrain, promote the winner and reload the API (Ctrl+C to exit)
docker compose logs -f healer

# 3. Check that the new version is live
curl http://localhost:8000/health
```

After healing, the drifted traffic is the new normal, so sending `--mode normal` traffic counts as drift. To repeat the demo from the start, train a fresh baseline with `docker compose exec api python -m src.models.train`, and wait for the healer's next check to load it.

## Watch it roll back

A labeling bug can get a bad model through any gate that trusts the labels. `--swap-labels` simulates one, by saving fraud as legitimate and the reverse. Start from a fresh baseline with the healer running, as above:

```bash
# 1. The healer promotes a model trained on swapped labels (wait for "Promoted version")
docker compose exec api python -m src.monitoring.simulator --mode drifted --n-samples 2000 --clear-log --swap-labels
docker compose logs -f healer

# 2. Correct labels expose it: the healer rolls back, then retrains on them
docker compose exec api python -m src.monitoring.simulator --mode drifted --n-samples 2000
docker compose logs -f healer
```

In a test run on the Kaggle data, with a check every 30 seconds:

| Step | F1 | Compared with |
|---|---|---|
| Bad model is promoted, judged by swapped labels | 0.967 | 0.161 (old model) |
| Correct labels arrive | 0.078 | 0.386 (old model) |
| Healed model, after the rollback | 0.898 | 0.569 (old model) |

The API stopped serving the bad model 15 seconds after the correct traffic ended, and served the healed one after 84 seconds. To roll back by hand, use the dashboard, or stop the healer and run `docker compose exec api python -m src.models.rollback --force --notify-api`.

## Load test

```bash
pip install -e ".[dev]"
docker compose stop healer
locust --headless -u 20 -r 10 -t 30s --host http://127.0.0.1:8000
```

Load-test requests are logged like real traffic, so the healer is stopped to keep it from reacting to them. Start it again with `docker compose start healer`, and run the demo with `--clear-log` afterwards, as above.

## Development

```bash
pip install -e ".[dev]"
ruff check .
ruff format --check .
pytest -v
```

## Limitations

- The transactions are real, but the drift and the new fraud pattern are simulated.
- The API, MLflow and the dashboard have no authentication, so Compose publishes them on localhost only.
- The API runs one worker, because the prediction log and the loaded model belong to one process.
- Labels are simulated and arrive with the traffic. Real fraud labels can take weeks, and the healer waits for them.
- Rollback goes back one version, and only correct labels can trigger it. While a labeling bug lasts, a bad model looks good.
- Do not run `src.models.retrain` or `src.models.rollback` by hand while the healer is running: two runs at once could overwrite each other's aliases and files.
