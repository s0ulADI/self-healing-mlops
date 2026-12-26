"""Retrain on drift and promote the challenger if it matches or beats the champion.

Run with ``python -m src.models.retrain [--force] [--notify-api]``. Exit status: 0 if the
run completed, whether or not a model was promoted, 1 if it could not run.
"""

import argparse
import hashlib
import logging
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import mlflow
import mlflow.xgboost
import pandas as pd
import requests
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from mlflow.models import infer_signature
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from src.config import Settings, get_settings
from src.data.preprocess import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    back_up_data,
    validate_schema,
    write_parquet,
)
from src.models.train import build_params, configure_mlflow, evaluate_model
from src.monitoring.drift import DriftCheckError, detect_drift, is_drifted

logger = logging.getLogger(__name__)

# Tag of a run whose challenger was rejected; the value identifies the labeled batch.
REJECTED_BATCH_TAG = "rejected_batch"
# Tag of a model version; the value identifies the labeled batch it was trained on.
TRAINED_BATCH_TAG = "trained_batch"


class RetrainError(RuntimeError):
    """Retraining could not run."""


@dataclass(frozen=True)
class RetrainResult:
    """Outcome of a retraining run. Model fields are None if retraining was skipped."""

    # None if the check could not run and retraining was forced.
    drift_detected: bool | None
    # Why retraining was skipped, or None if it ran.
    skip_reason: str | None = None
    champion_version: str | None = None
    challenger_version: str | None = None
    champion_f1: float | None = None
    challenger_f1: float | None = None
    promoted: bool = False
    # None if no reload was requested or nothing was promoted.
    api_reloaded: bool | None = None


@dataclass(frozen=True)
class RetrainData:
    """Challenger training rows, the shared holdout, and the whole labeled batch."""

    train: pd.DataFrame
    holdout: pd.DataFrame
    batch: pd.DataFrame


@dataclass(frozen=True)
class Champion:
    """The current champion and its registry version."""

    model: XGBClassifier
    version: str


def check_drift(settings: Settings, force: bool) -> bool | None:
    """Return whether drift was detected, or None if a forced run could not check it."""
    try:
        return detect_drift(settings).drift_detected
    except DriftCheckError as error:
        if not force:
            raise
        logger.warning("Drift check could not run, continuing because of force: %s", error)
        return None


def _load_labeled(path: Path, hint: str) -> pd.DataFrame:
    if not path.exists():
        raise RetrainError(f"{path} not found; {hint}")
    try:
        return validate_schema(pd.read_parquet(path))
    except ValueError as error:
        raise RetrainError(f"{path} cannot be used: {error}") from error


def build_datasets(settings: Settings) -> RetrainData:
    """Build the challenger's training set and a holdout that neither model has seen.

    The champion was trained on the history (at first, the reference data), so no holdout
    rows come from there. The holdout is the test split of the baseline plus part of the
    labeled batch, split with a seed: repeating a run on the same batch holds out the same rows.
    """
    history_path = settings.TRAINING_HISTORY_PATH
    if not history_path.exists():
        history_path = settings.REFERENCE_DATA_PATH
    train_hint = "run python -m src.models.train first"
    history = _load_labeled(history_path, train_hint)
    test = _load_labeled(settings.TEST_DATA_PATH, train_hint)
    batch = _load_labeled(
        settings.LABELED_BATCH_PATH, "run python -m src.monitoring.simulator first"
    )
    try:
        batch_train, batch_holdout = train_test_split(
            batch,
            test_size=settings.RETRAIN_BATCH_HOLDOUT_SIZE,
            random_state=settings.RANDOM_SEED,
            stratify=batch[TARGET_COLUMN],
        )
    except ValueError as error:
        raise RetrainError(f"The labeled batch is too small to split: {error}") from error

    # Without deduplication, repeating a run on the same batch would add its rows twice.
    train = pd.concat([history, batch_train]).drop_duplicates(ignore_index=True)
    holdout = pd.concat([test, batch_holdout], ignore_index=True)
    return RetrainData(train=train, holdout=holdout, batch=batch)


def get_champion_version(settings: Settings) -> str:
    """Return the version that the champion alias points to."""
    client = MlflowClient(tracking_uri=settings.MLFLOW_TRACKING_URI)
    model_version = client.get_model_version_by_alias(settings.MODEL_NAME, settings.MODEL_ALIAS)
    return str(model_version.version)


def load_champion(settings: Settings) -> Champion:
    """Load the version that the champion alias points to."""
    try:
        version = get_champion_version(settings)
        model = mlflow.xgboost.load_model(f"models:/{settings.MODEL_NAME}/{version}")
    except MlflowException as error:
        raise RetrainError(
            f"Could not load {settings.MODEL_NAME}@{settings.MODEL_ALIAS}; "
            f"run python -m src.models.train first: {error}"
        ) from error
    return Champion(model=model, version=version)


def fingerprint(batch: pd.DataFrame) -> str:
    """Return a hash that identifies the rows of a batch."""
    return hashlib.sha256(pd.util.hash_pandas_object(batch).to_numpy().tobytes()).hexdigest()


def was_rejected(batch: pd.DataFrame, champion_version: str, settings: Settings) -> bool:
    """Return whether a challenger trained on this batch already lost to this champion."""
    client = MlflowClient()
    experiment = client.get_experiment_by_name(settings.MLFLOW_EXPERIMENT_NAME)
    runs = client.search_runs(
        [experiment.experiment_id],
        filter_string=(
            f"tags.{REJECTED_BATCH_TAG} = '{fingerprint(batch)}' "
            f"and params.champion_version = '{champion_version}'"
        ),
        max_results=1,
    )
    return len(runs) > 0


def find_skip_reason(batch: pd.DataFrame, champion_version: str, settings: Settings) -> str | None:
    """Return why retraining on this batch would be pointless, or None if it would not.

    Traffic can drift before its labels arrive. Until then, the batch on disk is an older one.
    """
    if was_rejected(batch, champion_version, settings):
        return "drift detected, but a challenger trained on this labeled batch was rejected"
    if not is_drifted(batch, settings):
        return "drift detected, but the labeled batch does not contain it yet"
    return None


def train_challenger(
    data: RetrainData,
    champion_version: str,
    champion_metrics: dict[str, float],
    settings: Settings,
) -> tuple[str, str, dict[str, float]]:
    """Train, evaluate and register a challenger.

    Returns its run ID, registry version and holdout metrics. No alias is moved.
    """
    features, target = data.train[FEATURE_COLUMNS], data.train[TARGET_COLUMN]
    params = build_params(target, settings)
    with mlflow.start_run(run_name="retrain") as run:
        model = XGBClassifier(**params)
        model.fit(features, target)
        metrics = evaluate_model(model, data.holdout)

        mlflow.log_params(
            {
                **params,
                "train_rows": len(data.train),
                "holdout_rows": len(data.holdout),
                "batch_rows": len(data.batch),
                "champion_version": champion_version,
            }
        )
        mlflow.log_metrics(
            {
                **metrics,
                **{f"champion_{name}": value for name, value in champion_metrics.items()},
                "f1_delta": metrics["f1_score"] - champion_metrics["f1_score"],
            }
        )
        model_info = mlflow.xgboost.log_model(
            model,
            name="model",
            signature=infer_signature(features, model.predict(features)),
            registered_model_name=settings.MODEL_NAME,
        )
    version = str(model_info.registered_model_version)
    MlflowClient().set_model_version_tag(
        settings.MODEL_NAME, version, TRAINED_BATCH_TAG, fingerprint(data.batch)
    )
    return run.info.run_id, version, metrics


def promote(
    data: RetrainData, champion_version: str, challenger_version: str, settings: Settings
) -> None:
    """Back up the data, move the aliases, and save the new training history and reference.

    The labeled batch alone becomes the reference. Mixed with the older, larger data, the
    traffic the new champion was trained for would still be reported as drift. The
    reference is written last: after a crash, drift is still detected and the run repeats.
    The previous-champion alias is absent while the backups do not match it.
    """
    client = MlflowClient()
    client.delete_registered_model_alias(settings.MODEL_NAME, settings.PREVIOUS_CHAMPION_ALIAS)
    back_up_data(settings)
    client.set_registered_model_alias(
        settings.MODEL_NAME, settings.PREVIOUS_CHAMPION_ALIAS, champion_version
    )
    client.set_registered_model_alias(settings.MODEL_NAME, settings.MODEL_ALIAS, challenger_version)
    write_parquet(data.train, settings.TRAINING_HISTORY_PATH)
    write_parquet(data.batch, settings.REFERENCE_DATA_PATH)


def notify_reload(settings: Settings) -> bool:
    """Ask the API to load the new champion. Returns False, without raising, on failure."""
    url = f"{settings.API_URL.rstrip('/')}/reload"
    try:
        response = requests.post(url, timeout=settings.API_TIMEOUT_SECONDS)
        response.raise_for_status()
    except requests.RequestException as error:
        logger.warning("The API did not reload; it may still serve the old model: %s", error)
        return False
    logger.info("The API reloaded its model")
    return True


def retrain(
    settings: Settings | None = None, force: bool = False, notify_api: bool = False
) -> RetrainResult:
    """Run one cycle: check drift, train a challenger, and promote it if it qualifies.

    Unless ``force`` is set, retraining is skipped without drift, if the labeled batch does
    not show the drift, or if a challenger trained on that batch was already rejected.

    Raises:
        DriftCheckError: If the drift check could not run and ``force`` is not set.
        RetrainError: If the labeled data or the champion is missing or unusable.
    """
    settings = settings or get_settings()
    drift_detected = check_drift(settings, force)
    if not drift_detected and not force:
        logger.info("No drift: the model is healthy, skipping retraining")
        return RetrainResult(drift_detected=drift_detected, skip_reason="no drift")

    data = build_datasets(settings)
    configure_mlflow(settings)
    champion = load_champion(settings)
    if not force:
        skip_reason = find_skip_reason(data.batch, champion.version, settings)
        if skip_reason:
            logger.warning("Skipping retraining: %s", skip_reason)
            return RetrainResult(drift_detected=drift_detected, skip_reason=skip_reason)

    champion_metrics = evaluate_model(champion.model, data.holdout)
    run_id, challenger_version, challenger_metrics = train_challenger(
        data, champion.version, champion_metrics, settings
    )
    logger.info("Champion version %s: %s", champion.version, champion_metrics)
    logger.info("Challenger version %s: %s", challenger_version, challenger_metrics)

    champion_f1, challenger_f1 = champion_metrics["f1_score"], challenger_metrics["f1_score"]
    promoted = challenger_f1 >= champion_f1 + settings.PROMOTION_MIN_F1_DELTA
    api_reloaded: bool | None = None
    if promoted:
        promote(data, champion.version, challenger_version, settings)
        logger.info("Promoted version %s to '%s'", challenger_version, settings.MODEL_ALIAS)
        if notify_api:
            api_reloaded = notify_reload(settings)
    else:
        MlflowClient().set_tag(run_id, REJECTED_BATCH_TAG, fingerprint(data.batch))
        logger.warning(
            "Challenger rejected; version %s stays '%s'", champion.version, settings.MODEL_ALIAS
        )

    return RetrainResult(
        drift_detected=drift_detected,
        champion_version=champion.version,
        challenger_version=challenger_version,
        champion_f1=champion_f1,
        challenger_f1=challenger_f1,
        promoted=promoted,
        api_reloaded=api_reloaded,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line interface and return the exit status."""
    parser = argparse.ArgumentParser(description="Retrain on drift and promote a better model.")
    parser.add_argument("--force", action="store_true", help="retrain even without drift")
    parser.add_argument(
        "--notify-api", action="store_true", help="reload the running API after a promotion"
    )
    args = parser.parse_args(argv)
    try:
        result = retrain(force=args.force, notify_api=args.notify_api)
    except (DriftCheckError, RetrainError) as error:
        logger.error("Retraining failed: %s", error)
        return 1
    logger.info("%s", result)
    return 0


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    sys.exit(main())
