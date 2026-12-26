"""Train the XGBoost fraud model, track it in MLflow and register it.

Run with ``python -m src.models.train``.
"""

import logging
from dataclasses import dataclass
from typing import Any

import mlflow
import pandas as pd
from mlflow import MlflowClient
from mlflow.models import infer_signature
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score
from xgboost import XGBClassifier

from src.config import Settings, get_settings
from src.data.preprocess import FEATURE_COLUMNS, TARGET_COLUMN, prepare_data

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TrainingResult:
    """Identifiers and test metrics of a registered model version."""

    run_id: str
    model_version: str
    metrics: dict[str, float]


def compute_scale_pos_weight(target: pd.Series) -> float:
    """Return the negative-to-positive ratio of a binary target."""
    positives = int((target == 1).sum())
    if positives == 0:
        raise ValueError("Cannot compute scale_pos_weight: the target has no positive rows")
    return (len(target) - positives) / positives


def build_params(target: pd.Series, settings: Settings) -> dict[str, Any]:
    """Return the XGBoost hyperparameters for a given training target."""
    return {
        "n_estimators": settings.XGB_N_ESTIMATORS,
        "max_depth": settings.XGB_MAX_DEPTH,
        "learning_rate": settings.XGB_LEARNING_RATE,
        "subsample": settings.XGB_SUBSAMPLE,
        "colsample_bytree": settings.XGB_COLSAMPLE_BYTREE,
        "scale_pos_weight": compute_scale_pos_weight(target),
        "random_state": settings.RANDOM_SEED,
        "eval_metric": "aucpr",
    }


def evaluate_model(model: XGBClassifier, test: pd.DataFrame) -> dict[str, float]:
    """Compute F1, precision, recall and PR-AUC on held-out rows."""
    features, target = test[FEATURE_COLUMNS], test[TARGET_COLUMN]
    predictions = model.predict(features)
    fraud_probability = model.predict_proba(features)[:, 1]
    return {
        "f1_score": float(f1_score(target, predictions, zero_division=0)),
        "precision": float(precision_score(target, predictions, zero_division=0)),
        "recall": float(recall_score(target, predictions, zero_division=0)),
        "pr_auc": float(average_precision_score(target, fraud_probability)),
    }


def configure_mlflow(settings: Settings) -> None:
    """Select the tracking store and experiment, creating the experiment if needed."""
    mlflow.set_tracking_uri(settings.MLFLOW_TRACKING_URI)
    if (
        settings.uses_local_mlflow
        and mlflow.get_experiment_by_name(settings.MLFLOW_EXPERIMENT_NAME) is None
    ):
        # Without an explicit location, artifacts land relative to the working directory.
        mlflow.create_experiment(
            settings.MLFLOW_EXPERIMENT_NAME,
            artifact_location=settings.MLFLOW_ARTIFACT_DIR.resolve().as_uri(),
        )
    mlflow.set_experiment(settings.MLFLOW_EXPERIMENT_NAME)


def train_and_register(settings: Settings | None = None) -> TrainingResult:
    """Train a model, log it to MLflow, register it and assign the model alias.

    The alias always moves to the new version; there is no comparison with the current
    champion. The previous-champion alias is removed, as its data is replaced.
    """
    settings = settings or get_settings()
    data = prepare_data(settings)
    train_features, train_target = data.train[FEATURE_COLUMNS], data.train[TARGET_COLUMN]
    params = build_params(train_target, settings)

    configure_mlflow(settings)
    with mlflow.start_run() as run:
        model = XGBClassifier(**params)
        model.fit(train_features, train_target)
        metrics = evaluate_model(model, data.test)

        mlflow.log_params(
            {
                **params,
                "test_size": settings.TEST_SIZE,
                "train_rows": len(data.train),
                "test_rows": len(data.test),
                "replay_rows": len(data.replay),
                "data_source": data.source,
            }
        )
        mlflow.log_metrics(metrics)
        model_info = mlflow.xgboost.log_model(
            model,
            name="model",
            signature=infer_signature(train_features, model.predict(train_features)),
            registered_model_name=settings.MODEL_NAME,
        )

    version = str(model_info.registered_model_version)
    client = MlflowClient()
    client.set_registered_model_alias(settings.MODEL_NAME, settings.MODEL_ALIAS, version)
    client.delete_registered_model_alias(settings.MODEL_NAME, settings.PREVIOUS_CHAMPION_ALIAS)
    logger.info(
        "Registered %s version %s as '%s' with metrics %s",
        settings.MODEL_NAME,
        version,
        settings.MODEL_ALIAS,
        metrics,
    )
    return TrainingResult(run_id=run.info.run_id, model_version=version, metrics=metrics)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    train_and_register()
