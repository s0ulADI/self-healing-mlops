"""FastAPI service for fraud predictions.

Run with ``uvicorn src.api.main:app``.
"""

import json
import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock
from typing import Any

import mlflow
import mlflow.xgboost
import numpy as np
from fastapi import BackgroundTasks, FastAPI, HTTPException, Request, status
from fastapi.concurrency import run_in_threadpool
from mlflow import MlflowClient
from xgboost import XGBClassifier

from src.api.schemas import (
    HealthResponse,
    PredictionResponse,
    ReloadResponse,
    TransactionRequest,
)
from src.config import Settings, get_settings
from src.data.preprocess import FEATURE_COLUMNS

logger = logging.getLogger(__name__)

_log_lock = Lock()
_reload_lock = Lock()


@dataclass(frozen=True)
class LoadedModel:
    """A model and its registry version, kept together so that they are swapped as one."""

    model: XGBClassifier
    version: str


def load_model(settings: Settings) -> LoadedModel:
    """Load the registry version that the configured alias points to.

    The alias is resolved first and that exact version is loaded, so the reported version
    is correct even if the alias moves in the meantime.
    """
    mlflow.set_tracking_uri(settings.MLFLOW_TRACKING_URI)
    model_version = MlflowClient().get_model_version_by_alias(
        settings.MODEL_NAME, settings.MODEL_ALIAS
    )
    version = str(model_version.version)
    # The pyfunc flavor returns class labels only; the native one provides predict_proba.
    model = mlflow.xgboost.load_model(f"models:/{settings.MODEL_NAME}/{version}")
    model.get_booster().set_param({"nthread": settings.SERVING_N_THREADS})
    logger.info("Loaded %s@%s, version %s", settings.MODEL_NAME, settings.MODEL_ALIAS, version)
    return LoadedModel(model=model, version=version)


def append_prediction(path: Path, record: dict[str, Any]) -> None:
    """Append a record to the JSONL prediction log.

    Runs after the response is sent, so a write error is logged rather than raised.
    """
    line = json.dumps(record) + "\n"
    try:
        with _log_lock:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as file:
                file.write(line)
    except OSError:
        logger.exception("Could not write prediction to %s", path)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load the model at startup; start degraded if it cannot be loaded."""
    settings = get_settings()
    app.state.settings = settings
    app.state.loaded_model = None
    try:
        app.state.loaded_model = await run_in_threadpool(load_model, settings)
    except Exception:
        logger.exception("No model loaded at startup; serving in degraded mode")
    yield


app = FastAPI(title="Fraud Detection API", lifespan=lifespan)


@app.get("/health")
def health(request: Request) -> HealthResponse:
    """Report the service status and the model being served."""
    settings: Settings = request.app.state.settings
    loaded: LoadedModel | None = request.app.state.loaded_model
    return HealthResponse(
        status="ok" if loaded else "degraded",
        model_name=settings.MODEL_NAME,
        model_alias=settings.MODEL_ALIAS,
        model_version=loaded.version if loaded else None,
    )


@app.post("/predict")
def predict(
    transaction: TransactionRequest,  # type: ignore[valid-type]
    request: Request,
    background_tasks: BackgroundTasks,
) -> PredictionResponse:
    """Score a transaction and log it for drift monitoring."""
    start = time.perf_counter()
    settings: Settings = request.app.state.settings
    # Read once: a concurrent reload must not change the model mid-request.
    loaded: LoadedModel | None = request.app.state.loaded_model
    if loaded is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "No model is loaded")

    features: dict[str, float] = transaction.model_dump()
    # An array, not a DataFrame, which takes several times longer to build and score. It has
    # no column names, so the order must match the training data.
    row = np.array([[features[column] for column in FEATURE_COLUMNS]])
    probability = float(loaded.model.predict_proba(row)[0, 1])
    # Strictly greater, as in XGBClassifier.predict.
    is_fraud = probability > settings.FRAUD_THRESHOLD
    latency_ms = (time.perf_counter() - start) * 1000

    background_tasks.add_task(
        append_prediction,
        settings.PREDICTIONS_LOG_PATH,
        {
            "timestamp": datetime.now(UTC).isoformat(),
            "model_version": loaded.version,
            "is_fraud": is_fraud,
            "fraud_probability": probability,
            "features": features,
        },
    )
    return PredictionResponse(
        is_fraud=is_fraud,
        fraud_probability=probability,
        model_version=loaded.version,
        latency_ms=latency_ms,
    )


@app.post("/reload")
def reload_model(request: Request) -> ReloadResponse:
    """Swap in the version the alias points to now; keep the current model on failure."""
    state = request.app.state
    settings: Settings = state.settings
    # Serialized so that a slow, older reload cannot overwrite a newer one.
    with _reload_lock:
        previous: LoadedModel | None = state.loaded_model
        try:
            loaded = load_model(settings)
        except Exception as error:
            logger.exception("Model reload failed; keeping the current model")
            raise HTTPException(
                status.HTTP_503_SERVICE_UNAVAILABLE, "Model reload failed"
            ) from error
        state.loaded_model = loaded
    return ReloadResponse(
        model_name=settings.MODEL_NAME,
        model_alias=settings.MODEL_ALIAS,
        previous_version=previous.version if previous else None,
        model_version=loaded.version,
    )
