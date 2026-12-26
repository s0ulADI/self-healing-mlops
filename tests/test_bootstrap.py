"""Tests for the first-start check, using a temporary MLflow registry."""

from unittest.mock import MagicMock

import pytest
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from src.config import Settings
from src.models import bootstrap as bootstrap_module
from src.models.bootstrap import bootstrap, champion_exists


@pytest.fixture
def small(registry: Settings) -> Settings:
    """Small data and model settings."""
    return registry.model_copy(
        update={"SYNTHETIC_N_ROWS": 1_000, "SYNTHETIC_FRAUD_RATE": 0.05, "XGB_N_ESTIMATORS": 5}
    )


def test_trains_only_when_something_is_missing(small: Settings) -> None:
    assert not champion_exists(small)
    assert bootstrap(small) is True
    assert champion_exists(small)
    assert bootstrap(small) is False

    small.REFERENCE_DATA_PATH.unlink()
    assert bootstrap(small) is True
    assert small.REFERENCE_DATA_PATH.exists()


def test_model_without_champion_alias_counts_as_missing(small: Settings) -> None:
    bootstrap(small)
    MlflowClient().delete_registered_model_alias("fraud-detector", "champion")
    assert not champion_exists(small)


def test_registry_error_does_not_trigger_training(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = MagicMock()
    client.get_model_version_by_alias.side_effect = MlflowException("server unavailable")
    train = MagicMock()
    monkeypatch.setattr(bootstrap_module, "MlflowClient", lambda: client)
    monkeypatch.setattr(bootstrap_module.mlflow, "set_tracking_uri", MagicMock())
    monkeypatch.setattr(bootstrap_module, "train_and_register", train)
    with pytest.raises(MlflowException, match="unavailable"):
        bootstrap(settings)
    train.assert_not_called()
