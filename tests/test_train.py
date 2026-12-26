"""Tests for model training and MLflow registration."""

import mlflow
import pandas as pd
import pytest
from mlflow import MlflowClient

from src.config import Settings
from src.data.preprocess import FEATURE_COLUMNS, generate_synthetic_data
from src.models.registry import find_alias_version
from src.models.train import build_params, compute_scale_pos_weight, train_and_register


@pytest.fixture
def fast_settings(registry: Settings) -> Settings:
    """Small dataset and model."""
    return registry.model_copy(
        update={"SYNTHETIC_N_ROWS": 1_000, "SYNTHETIC_FRAUD_RATE": 0.05, "XGB_N_ESTIMATORS": 10}
    )


def test_scale_pos_weight_is_negative_to_positive_ratio() -> None:
    assert compute_scale_pos_weight(pd.Series([0, 0, 0, 1])) == 3.0


def test_scale_pos_weight_requires_positive_rows() -> None:
    with pytest.raises(ValueError, match="no positive rows"):
        compute_scale_pos_weight(pd.Series([0, 0]))


def test_params_come_from_settings(settings: Settings) -> None:
    params = build_params(pd.Series([0, 0, 0, 1]), settings)
    assert params["scale_pos_weight"] == 3.0
    assert params["random_state"] == settings.RANDOM_SEED
    assert params["max_depth"] == settings.XGB_MAX_DEPTH


def test_train_logs_registers_and_moves_alias(fast_settings: Settings) -> None:
    first = train_and_register(fast_settings)
    client = MlflowClient()
    client.set_registered_model_alias("fraud-detector", "previous-champion", "1")
    second = train_and_register(fast_settings)

    # A fresh baseline has no predecessor to roll back to.
    assert find_alias_version(fast_settings, "previous-champion") is None
    champion = client.get_model_version_by_alias("fraud-detector", "champion")
    assert (first.model_version, second.model_version) == ("1", "2")
    assert str(champion.version) == second.model_version

    run = client.get_run(second.run_id)
    assert set(run.data.metrics) == {"f1_score", "precision", "recall", "pr_auc"}
    assert all(0 <= value <= 1 for value in run.data.metrics.values())
    assert run.data.params["data_source"] == "synthetic"
    assert "scale_pos_weight" in run.data.params

    model_uri = "models:/fraud-detector@champion"
    signature = mlflow.models.get_model_info(model_uri).signature
    assert signature.inputs.input_names() == FEATURE_COLUMNS
    features = generate_synthetic_data(fast_settings)[FEATURE_COLUMNS].head(5)
    assert len(mlflow.pyfunc.load_model(model_uri).predict(features)) == 5
    assert fast_settings.MLFLOW_ARTIFACT_DIR.is_dir()
