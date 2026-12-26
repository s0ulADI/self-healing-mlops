"""Tests for retraining and promotion, using a temporary MLflow registry and no running API."""

from collections.abc import Iterator
from unittest.mock import MagicMock

import mlflow
import pandas as pd
import pytest
import requests
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from src.config import Settings
from src.data.preprocess import FEATURE_COLUMNS
from src.models import retrain as retrain_module
from src.models.retrain import RetrainError, RetrainResult, build_datasets, retrain
from src.models.train import train_and_register
from src.monitoring.drift import DriftCheckError, detect_drift
from src.monitoring.simulator import Mode, build_batch
from tests.test_drift import write_log

MODEL = "fraud-detector"
BATCH_ROWS = 1_000


@pytest.fixture
def trained(settings: Settings) -> Iterator[Settings]:
    """Small data and model settings, with version 1 trained and registered as champion."""
    previous_uri = mlflow.get_tracking_uri()
    small = settings.model_copy(
        update={"SYNTHETIC_N_ROWS": 2_000, "SYNTHETIC_FRAUD_RATE": 0.05, "XGB_N_ESTIMATORS": 50}
    )
    train_and_register(small)
    yield small
    mlflow.set_tracking_uri(previous_uri)


@pytest.fixture
def post(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Replace the HTTP POST request with one that succeeds."""
    mock = MagicMock()
    monkeypatch.setattr(retrain_module.requests, "post", mock)
    return mock


def save_traffic(settings: Settings, mode: Mode) -> pd.DataFrame:
    """Save a batch as both the prediction log and the labeled batch, like the simulator."""
    batch = build_batch(mode, BATCH_ROWS, settings, seed=0)
    write_log(settings, batch)
    batch.to_parquet(settings.LABELED_BATCH_PATH, index=False)
    return batch


def set_f1_scores(monkeypatch: pytest.MonkeyPatch, champion: float, challenger: float) -> None:
    """Fix the holdout scores; the champion is evaluated first."""
    scores = [
        {"f1_score": f1, "precision": f1, "recall": f1, "pr_auc": f1}
        for f1 in (champion, challenger)
    ]
    monkeypatch.setattr(retrain_module, "evaluate_model", MagicMock(side_effect=scores))


def alias_version(alias: str) -> str:
    return str(MlflowClient().get_model_version_by_alias(MODEL, alias).version)


def test_skips_retraining_without_drift(trained: Settings, post: MagicMock) -> None:
    save_traffic(trained, "normal")
    assert retrain(trained, notify_api=True) == RetrainResult(drift_detected=False)
    assert len(MlflowClient().search_model_versions(f"name='{MODEL}'")) == 1
    post.assert_not_called()


def test_force_retrains_without_drift(trained: Settings) -> None:
    save_traffic(trained, "normal")
    result = retrain(trained, force=True)
    assert result.drift_detected is False
    assert result.challenger_version == "2"


def test_only_force_continues_when_drift_check_cannot_run(trained: Settings) -> None:
    save_traffic(trained, "drifted")
    trained.PREDICTIONS_LOG_PATH.unlink()
    with pytest.raises(DriftCheckError):
        retrain(trained)
    result = retrain(trained, force=True)
    assert result.drift_detected is None
    assert result.challenger_version == "2"


def test_promotes_better_challenger_and_heals_drift(trained: Settings, post: MagicMock) -> None:
    batch = save_traffic(trained, "drifted")
    # Built now: later batches would be drawn from the updated reference.
    later_traffic = build_batch("drifted", BATCH_ROWS, trained, seed=1)

    result = retrain(trained)

    assert result.drift_detected is True
    assert result.promoted is True
    assert (result.champion_version, result.challenger_version) == ("1", "2")
    assert result.challenger_f1 > result.champion_f1
    assert result.api_reloaded is None
    post.assert_not_called()
    assert alias_version("champion") == "2"
    assert alias_version("previous-champion") == "1"

    client = MlflowClient()
    run = client.get_run(client.get_model_version(MODEL, "2").run_id)
    metrics = run.data.metrics
    assert {"f1_score", "precision", "recall", "pr_auc"} <= set(metrics)
    assert metrics["champion_f1_score"] == pytest.approx(result.champion_f1)
    assert metrics["f1_delta"] == pytest.approx(result.challenger_f1 - result.champion_f1)
    signature = mlflow.models.get_model_info(f"models:/{MODEL}@champion").signature
    assert signature.inputs.input_names() == FEATURE_COLUMNS

    pd.testing.assert_frame_equal(pd.read_parquet(trained.REFERENCE_DATA_PATH), batch)
    write_log(trained, later_traffic)
    assert detect_drift(trained).drift_detected is False


def test_rejects_worse_challenger(
    trained: Settings, post: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    save_traffic(trained, "drifted")
    reference = pd.read_parquet(trained.REFERENCE_DATA_PATH)
    set_f1_scores(monkeypatch, champion=0.9, challenger=0.5)

    result = retrain(trained, notify_api=True)

    assert result.promoted is False
    assert (result.champion_f1, result.challenger_f1) == (0.9, 0.5)
    assert result.challenger_version == "2"
    assert alias_version("champion") == "1"
    with pytest.raises(MlflowException):
        alias_version("previous-champion")
    pd.testing.assert_frame_equal(pd.read_parquet(trained.REFERENCE_DATA_PATH), reference)
    assert not trained.TRAINING_HISTORY_PATH.exists()
    post.assert_not_called()


@pytest.mark.parametrize(("delta", "promoted"), [(0.0, True), (0.1, False)])
def test_tie_is_promoted_only_without_minimum_delta(
    trained: Settings, monkeypatch: pytest.MonkeyPatch, delta: float, promoted: bool
) -> None:
    save_traffic(trained, "drifted")
    set_f1_scores(monkeypatch, champion=0.5, challenger=0.5)
    settings = trained.model_copy(update={"PROMOTION_MIN_F1_DELTA": delta})
    assert retrain(settings).promoted is promoted


def test_reloads_api_after_promotion(
    trained: Settings, post: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    save_traffic(trained, "drifted")
    set_f1_scores(monkeypatch, champion=0.5, challenger=0.9)
    assert retrain(trained, notify_api=True).api_reloaded is True
    post.assert_called_once_with(
        "http://127.0.0.1:8000/reload", timeout=trained.API_TIMEOUT_SECONDS
    )


@pytest.mark.parametrize("failure", ["unreachable", "http-error"])
def test_failed_reload_keeps_promotion(
    trained: Settings, post: MagicMock, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    save_traffic(trained, "drifted")
    set_f1_scores(monkeypatch, champion=0.5, challenger=0.9)
    if failure == "unreachable":
        post.side_effect = requests.ConnectionError("refused")
    else:
        post.return_value.raise_for_status.side_effect = requests.HTTPError("503")

    result = retrain(trained, notify_api=True)

    assert result.promoted is True
    assert result.api_reloaded is False
    assert alias_version("champion") == "2"


def test_holdout_has_batch_rows_but_no_training_rows(
    trained: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    save_traffic(trained, "drifted")
    before = build_datasets(trained)
    assert len(before.holdout) == 400 + 400  # Original test split + 40% of the batch.
    assert len(before.train) == 1_600 + 600
    assert not pd.concat([before.train, before.holdout]).duplicated().any()

    set_f1_scores(monkeypatch, champion=0.5, challenger=0.9)
    retrain(trained)

    # The same batch again: the new champion has not seen the holdout either.
    after = build_datasets(trained)
    pd.testing.assert_frame_equal(after.train, before.train)
    pd.testing.assert_frame_equal(after.holdout, before.holdout)


def test_missing_labeled_batch_raises(trained: Settings) -> None:
    with pytest.raises(RetrainError, match="simulator"):
        retrain(trained, force=True)


def test_missing_champion_raises(trained: Settings) -> None:
    save_traffic(trained, "drifted")
    MlflowClient().delete_registered_model_alias(MODEL, "champion")
    with pytest.raises(RetrainError, match="src.models.train"):
        retrain(trained)


@pytest.mark.parametrize("error", [DriftCheckError("no log"), RetrainError("no champion")])
def test_exit_status_when_retraining_cannot_run(
    monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    monkeypatch.setattr(retrain_module, "retrain", MagicMock(side_effect=error))
    assert retrain_module.main([]) == 1


def test_command_line_flags_are_passed_on(monkeypatch: pytest.MonkeyPatch) -> None:
    mock = MagicMock(return_value=RetrainResult(drift_detected=False))
    monkeypatch.setattr(retrain_module, "retrain", mock)
    assert retrain_module.main(["--force", "--notify-api"]) == 0
    mock.assert_called_once_with(force=True, notify_api=True)
