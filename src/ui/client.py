"""Everything the dashboard needs from the API, MLflow and uploaded files.

Kept apart from the page, so that it can be tested without rendering anything.
"""

import io
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from mlflow import MlflowClient
from mlflow.entities.model_registry import ModelVersion
from mlflow.exceptions import MlflowException

from src.api.schemas import NON_NEGATIVE_FEATURES
from src.config import Settings
from src.data.preprocess import FEATURE_COLUMNS, TARGET_COLUMN
from src.models.rollback import ROLLED_BACK_TAG
from src.monitoring.simulator import load_source_rows

# How many problems of one kind an error message lists.
_MAX_LISTED = 5


class ServiceError(RuntimeError):
    """The API or MLflow is unavailable or answered with an error."""


class UploadError(ValueError):
    """An uploaded file cannot be scored."""


@dataclass(frozen=True)
class Upload:
    """Validated rows of a file. ``notes`` says what was left out."""

    features: pd.DataFrame
    labels: pd.Series | None
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class BatchResult:
    """The scored rows, with ``is_fraud`` and ``fraud_probability`` in front."""

    rows: pd.DataFrame
    model_version: str


def _call_api(method: str, path: str, settings: Settings, **kwargs: Any) -> dict[str, Any]:
    url = f"{settings.API_URL.rstrip('/')}{path}"
    try:
        response = requests.request(method, url, timeout=settings.API_TIMEOUT_SECONDS, **kwargs)
    except requests.RequestException as error:
        raise ServiceError(f"The API at {settings.API_URL} is not reachable") from error
    if not response.ok:
        raise ServiceError(f"The API answered {response.status_code}: {response.text[:300]}")
    return response.json()


def get_health(settings: Settings) -> dict[str, Any]:
    """Return the answer of /health."""
    return _call_api("GET", "/health", settings)


def predict_batch(upload: Upload, settings: Settings) -> BatchResult:
    """Score validated rows with /predict/batch."""
    body = {"transactions": upload.features.to_dict(orient="records")}
    answer = _call_api("POST", "/predict/batch", settings, json=body)
    predictions = pd.DataFrame(answer["predictions"], index=upload.features.index)
    rows = pd.concat([predictions, upload.features], axis=1)
    if upload.labels is not None:
        rows[TARGET_COLUMN] = upload.labels
    return BatchResult(rows=rows, model_version=answer["model_version"])


def _describe_version(version: ModelVersion, aliases: dict[str, str], settings: Settings) -> str:
    number = str(version.version)
    if ROLLED_BACK_TAG in version.tags:
        return "Rolled back"
    if aliases.get(settings.MODEL_ALIAS) == number:
        return "Champion"
    if aliases.get(settings.PREVIOUS_CHAMPION_ALIAS) == number:
        return "Previous champion"
    return ""


def list_versions(settings: Settings) -> pd.DataFrame:
    """Return the latest model versions, oldest first, with status and holdout metrics.

    ``compared_f1`` is the F1 of ``compared_with``, the champion at the time, on the same rows.
    Both are missing for baselines, which are trained without a comparison.
    """
    client = MlflowClient(tracking_uri=settings.MLFLOW_TRACKING_URI)
    try:
        aliases = {
            alias: str(version)
            for alias, version in client.get_registered_model(settings.MODEL_NAME).aliases.items()
        }
        versions = client.search_model_versions(f"name='{settings.MODEL_NAME}'")
        versions = sorted(versions, key=lambda version: int(version.version))
        rows = []
        for version in versions[-settings.UI_MAX_VERSIONS :]:
            run = client.get_run(version.run_id).data
            rows.append(
                {
                    "version": int(version.version),
                    "status": _describe_version(version, aliases, settings),
                    "created": pd.Timestamp(version.creation_timestamp, unit="ms", tz="UTC"),
                    "f1": run.metrics.get("f1_score"),
                    "precision": run.metrics.get("precision"),
                    "recall": run.metrics.get("recall"),
                    "pr_auc": run.metrics.get("pr_auc"),
                    "compared_with": run.params.get("champion_version"),
                    "compared_f1": run.metrics.get("champion_f1_score"),
                }
            )
    except MlflowException as error:
        raise ServiceError(f"Could not read the model registry: {error.message[:300]}") from error
    if not rows:
        raise ServiceError(f"{settings.MODEL_NAME} has no versions yet")
    return pd.DataFrame(rows)


def load_drift_summary(settings: Settings) -> dict[str, Any] | None:
    """Return the summary of the latest drift check, or None if there is none."""
    path = settings.DRIFT_SUMMARY_JSON_PATH
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def read_upload(name: str, content: bytes, settings: Settings) -> Upload:
    """Read and validate an uploaded CSV or Parquet file.

    Raises:
        UploadError: If the file cannot be read or its rows cannot be scored.
    """
    buffer = io.BytesIO(content)
    try:
        if Path(name).suffix.lower() == ".parquet":
            frame = pd.read_parquet(buffer)
        else:
            # One extra row shows that there is more, without reading a huge file.
            frame = pd.read_csv(buffer, nrows=settings.API_MAX_BATCH_ROWS + 1)
    except Exception as error:
        raise UploadError(f"{name} could not be read: {error}") from error
    return validate_upload(frame, settings)


def _list(items: list[str]) -> str:
    listed = ", ".join(items[:_MAX_LISTED])
    return f"{listed} and {len(items) - _MAX_LISTED} more" if len(items) > _MAX_LISTED else listed


def _check_values(features: pd.DataFrame) -> pd.DataFrame:
    """Return the features as finite numbers, or raise with the column and row of each problem."""
    numbers = features.apply(pd.to_numeric, errors="coerce").astype(float)
    checks = {
        "blank": features.isna(),
        "not a number": numbers.isna() & features.notna(),
        "infinite": np.isinf(numbers),
        "negative": numbers.lt(0) & numbers.columns.isin(NON_NEGATIVE_FEATURES),
    }
    problems = [
        f"{column}, row {int(invalid[column].to_numpy().argmax()) + 1}: {problem}"
        for problem, invalid in checks.items()
        for column in features.columns[invalid.any()]
    ]
    if problems:
        raise UploadError(f"Some values cannot be scored. {_list(problems)}")
    return numbers


def validate_upload(frame: pd.DataFrame, settings: Settings) -> Upload:
    """Check that rows match the API schema, and split off labels if there are any.

    Raises:
        UploadError: With a message that says what to fix.
    """
    if frame.empty:
        raise UploadError("The file has no rows")
    missing = [column for column in FEATURE_COLUMNS if column not in frame.columns]
    if missing:
        raise UploadError(f"Missing columns: {_list(missing)}")

    notes = []
    limit = settings.API_MAX_BATCH_ROWS
    if len(frame) > limit:
        frame = frame.head(limit)
        notes.append(f"Only the first {limit:,} rows are used, the most the API accepts at once.")
    known = {*FEATURE_COLUMNS, TARGET_COLUMN}
    extra = [str(column) for column in frame.columns if column not in known]
    if extra:
        notes.append(f"Ignored columns: {_list(extra)}")

    frame = frame.reset_index(drop=True)
    labels: pd.Series | None = None
    if TARGET_COLUMN in frame.columns:
        if frame[TARGET_COLUMN].isin([0, 1]).all():
            labels = frame[TARGET_COLUMN].astype(int)
        else:
            notes.append(f"Ignored {TARGET_COLUMN}, because it has values other than 0 and 1.")
    return Upload(_check_values(frame[FEATURE_COLUMNS]), labels, tuple(notes))


def load_sample(settings: Settings) -> Upload:
    """Return transactions no model was trained on, with more fraud than usual."""
    source = load_source_rows(settings)
    is_fraud = source[TARGET_COLUMN] == 1
    n_fraud = min(settings.UI_SAMPLE_FRAUD_ROWS, int(is_fraud.sum()))
    sample = pd.concat(
        [
            source[is_fraud].sample(n_fraud),
            source[~is_fraud].sample(settings.UI_SAMPLE_ROWS - n_fraud),
        ]
    )
    return validate_upload(sample.sample(frac=1), settings)
