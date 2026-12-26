"""Tests for retraining and promotion, using a temporary MLflow registry and no running API."""

import shutil
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from threading import Thread
from types import SimpleNamespace
from unittest.mock import MagicMock

import mlflow
import pandas as pd
import pytest
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from src.config import Settings
from src.data.preprocess import FEATURE_COLUMNS
from src.models import retrain as retrain_module
from src.models.retrain import (
    RetrainError,
    RetrainResult,
    build_datasets,
    notify_reload,
    retrain,
)
from src.models.train import train_and_register
from src.monitoring.drift import DriftCheckError, detect_drift
from src.monitoring.simulator import Mode, build_batch
from tests.test_drift import write_log

MODEL = "fraud-detector"
BATCH_ROWS = 500
SMALL = {"SYNTHETIC_N_ROWS": 2_000, "SYNTHETIC_FRAUD_RATE": 0.05, "XGB_N_ESTIMATORS": 10}


@pytest.fixture(scope="module")
def baseline(
    tmp_path_factory: pytest.TempPathFactory, migrated_db: Path, fast_model_logging: None
) -> Iterator[Path]:
    """Project directory with version 1 trained and registered as champion, for copying."""
    root = tmp_path_factory.mktemp("baseline")
    shutil.copy(migrated_db, root / "mlflow.db")
    previous_uri = mlflow.get_tracking_uri()
    with pytest.MonkeyPatch.context() as patch:
        for name in Settings.model_fields:
            patch.delenv(name, raising=False)
        train_and_register(Settings(_env_file=None, PROJECT_ROOT=root).model_copy(update=SMALL))
    yield root
    mlflow.set_tracking_uri(previous_uri)


@pytest.fixture
def trained(settings: Settings, baseline: Path) -> Settings:
    """Settings for a private copy of the baseline database and data.

    New model files still go to the baseline's artifact directory, under unique names.
    """
    shutil.copy(baseline / "mlflow.db", settings.PROJECT_ROOT / "mlflow.db")
    shutil.copytree(baseline / "data", settings.DATA_DIR)
    mlflow.set_tracking_uri(settings.MLFLOW_TRACKING_URI)
    return settings.model_copy(update=SMALL)


@pytest.fixture
def reload_api(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Replace our own reload helper with one that succeeds."""
    mock = MagicMock(return_value=True)
    monkeypatch.setattr(retrain_module, "notify_reload", mock)
    return mock


class FakeApi(HTTPServer):
    """Local HTTP server that records the paths of POST requests."""

    # None drops the connection without an answer.
    status: int | None = 200

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), FakeApiHandler)
        self.posts: list[str] = []


class FakeApiHandler(BaseHTTPRequestHandler):
    """Answers every POST with the status of its server."""

    server: FakeApi

    def do_POST(self) -> None:
        self.server.posts.append(self.path)
        if self.server.status is None:
            return
        self.send_response(self.server.status)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def log_message(self, format: str, *args: object) -> None:
        return None


@pytest.fixture
def fake_api() -> Iterator[FakeApi]:
    """Running fake API."""
    with FakeApi() as server:
        Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
        yield server
        server.shutdown()


def save_traffic(settings: Settings, mode: Mode) -> pd.DataFrame:
    """Save a batch as both the prediction log and the labeled batch, like the simulator."""
    batch = build_batch(mode, BATCH_ROWS, settings, seed=0)
    write_log(settings, batch)
    batch.to_parquet(settings.LABELED_BATCH_PATH, index=False)
    return batch


def set_drift(monkeypatch: pytest.MonkeyPatch, detected: bool) -> None:
    """Fix the drift result of the log and the labeled batch, as a real check takes seconds."""
    monkeypatch.setattr(
        retrain_module, "detect_drift", lambda settings: SimpleNamespace(drift_detected=detected)
    )
    monkeypatch.setattr(retrain_module, "is_drifted", lambda rows, settings: detected)


def set_f1_scores(monkeypatch: pytest.MonkeyPatch, champion: float, challenger: float) -> None:
    """Fix the holdout scores; the champion is evaluated first."""
    scores = [
        {"f1_score": f1, "precision": f1, "recall": f1, "pr_auc": f1}
        for f1 in (champion, challenger)
    ]
    monkeypatch.setattr(retrain_module, "evaluate_model", MagicMock(side_effect=scores))


def alias_version(alias: str) -> str:
    return str(MlflowClient().get_model_version_by_alias(MODEL, alias).version)


def test_skips_retraining_without_drift(
    trained: Settings, reload_api: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    set_drift(monkeypatch, detected=False)
    assert retrain(trained, notify_api=True) == RetrainResult(
        drift_detected=False, skip_reason="no drift"
    )
    assert len(MlflowClient().search_model_versions(f"name='{MODEL}'")) == 1
    reload_api.assert_not_called()


def test_force_retrains_without_drift(trained: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    save_traffic(trained, "normal")
    set_drift(monkeypatch, detected=False)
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


def test_promotes_better_challenger_and_heals_drift(
    trained: Settings, reload_api: MagicMock
) -> None:
    batch = save_traffic(trained, "drifted")
    # Built now: later batches would be drawn from the updated reference.
    later_traffic = build_batch("drifted", BATCH_ROWS, trained, seed=1)

    result = retrain(trained)

    assert result.drift_detected is True
    assert result.promoted is True
    assert (result.champion_version, result.challenger_version) == ("1", "2")
    assert result.challenger_f1 > result.champion_f1
    assert result.api_reloaded is None
    reload_api.assert_not_called()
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
    trained: Settings, reload_api: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    save_traffic(trained, "drifted")
    reference = pd.read_parquet(trained.REFERENCE_DATA_PATH)
    set_drift(monkeypatch, detected=True)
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
    reload_api.assert_not_called()


def test_rejected_batch_is_not_retried(trained: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    batch = save_traffic(trained, "drifted")
    set_drift(monkeypatch, detected=True)
    set_f1_scores(monkeypatch, champion=0.9, challenger=0.5)
    assert retrain(trained).promoted is False

    again = retrain(trained)
    assert again.drift_detected is True
    assert "was rejected" in again.skip_reason
    assert again.challenger_version is None

    # New labels are tried, and force overrides the check.
    set_f1_scores(monkeypatch, champion=0.9, challenger=0.5)
    batch.iloc[1:].to_parquet(trained.LABELED_BATCH_PATH, index=False)
    assert retrain(trained).challenger_version == "3"
    set_f1_scores(monkeypatch, champion=0.9, challenger=0.5)
    assert retrain(trained, force=True).challenger_version == "4"


def test_waits_for_labels_of_drifted_traffic(
    trained: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    save_traffic(trained, "normal")
    set_drift(monkeypatch, detected=True)
    monkeypatch.setattr(retrain_module, "is_drifted", lambda rows, settings: False)
    result = retrain(trained)
    assert result.drift_detected is True
    assert "does not contain it yet" in result.skip_reason
    assert len(MlflowClient().search_model_versions(f"name='{MODEL}'")) == 1


@pytest.mark.parametrize(("delta", "promoted"), [(0.0, True), (0.1, False)])
def test_tie_is_promoted_only_without_minimum_delta(
    trained: Settings, monkeypatch: pytest.MonkeyPatch, delta: float, promoted: bool
) -> None:
    save_traffic(trained, "drifted")
    set_drift(monkeypatch, detected=True)
    set_f1_scores(monkeypatch, champion=0.5, challenger=0.5)
    settings = trained.model_copy(update={"PROMOTION_MIN_F1_DELTA": delta})
    assert retrain(settings).promoted is promoted


@pytest.mark.parametrize("reloaded", [True, False])
def test_reloads_api_after_promotion(
    trained: Settings, reload_api: MagicMock, monkeypatch: pytest.MonkeyPatch, reloaded: bool
) -> None:
    save_traffic(trained, "drifted")
    set_drift(monkeypatch, detected=True)
    set_f1_scores(monkeypatch, champion=0.5, challenger=0.9)
    reload_api.return_value = reloaded

    result = retrain(trained, notify_api=True)

    reload_api.assert_called_once_with(trained)
    assert result.api_reloaded is reloaded
    # A failed reload does not undo the promotion.
    assert result.promoted is True
    assert alias_version("champion") == "2"


@pytest.mark.parametrize(("status", "expected"), [(200, True), (503, False), (None, False)])
def test_notify_reload_posts_to_reload_endpoint(
    settings: Settings, fake_api: FakeApi, status: int | None, expected: bool
) -> None:
    fake_api.status = status
    url = f"http://127.0.0.1:{fake_api.server_port}/"
    assert notify_reload(settings.model_copy(update={"API_URL": url})) is expected
    assert fake_api.posts == ["/reload"]


def test_holdout_has_batch_rows_but_no_training_rows(
    trained: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    save_traffic(trained, "drifted")
    before = build_datasets(trained)
    assert len(before.holdout) == 400 + 200  # Original test split + 40% of the batch.
    assert len(before.train) == 1_600 + 300
    assert not pd.concat([before.train, before.holdout]).duplicated().any()

    set_drift(monkeypatch, detected=True)
    set_f1_scores(monkeypatch, champion=0.5, challenger=0.9)
    retrain(trained)

    # The same batch again: the new champion has not seen the holdout either.
    after = build_datasets(trained)
    pd.testing.assert_frame_equal(after.train, before.train)
    pd.testing.assert_frame_equal(after.holdout, before.holdout)


def test_missing_labeled_batch_raises(trained: Settings) -> None:
    with pytest.raises(RetrainError, match="simulator"):
        retrain(trained, force=True)


def test_missing_champion_raises(trained: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    save_traffic(trained, "drifted")
    set_drift(monkeypatch, detected=True)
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
