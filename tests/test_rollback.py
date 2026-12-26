"""Tests for the rollback check, using a temporary MLflow registry and no running API."""

from collections.abc import Callable
from unittest.mock import MagicMock

import pandas as pd
import pytest
from mlflow import MlflowClient

from src.config import Settings
from src.data.preprocess import TARGET_COLUMN
from src.models import rollback as rollback_module
from src.models.registry import find_alias_version
from src.models.retrain import retrain
from src.models.rollback import (
    RollbackError,
    RollbackResult,
    check_rollback,
    request_rollback,
    rollback_requested,
)
from src.monitoring.simulator import build_batch
from tests.test_retrain import MODEL, save_traffic, set_drift, set_f1_scores

BATCH_ROWS = 500


@pytest.fixture
def reload_api(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Replace the reload helper with one that succeeds."""
    mock = MagicMock(return_value=True)
    monkeypatch.setattr(rollback_module, "notify_reload", mock)
    return mock


@pytest.fixture
def original_reference(trained: Settings) -> pd.DataFrame:
    """The reference from before the promotion."""
    return pd.read_parquet(trained.REFERENCE_DATA_PATH)


@pytest.fixture
def promoted(
    trained: Settings, original_reference: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> Settings:
    """Version 2 is the champion, version 1 its predecessor, and no newer labels exist."""
    save_traffic(trained, "drifted")
    with monkeypatch.context() as patch:
        set_drift(patch, detected=True)
        set_f1_scores(patch, champion=0.5, challenger=0.9)
        assert retrain(trained).promoted
    return trained


def save_labels(settings: Settings, seed: int = 1) -> pd.DataFrame:
    """Save a fresh labeled batch."""
    batch = build_batch("drifted", BATCH_ROWS, settings, seed)
    batch.to_parquet(settings.LABELED_BATCH_PATH, index=False)
    return batch


def set_scores(monkeypatch: pytest.MonkeyPatch, champion: float, previous: float) -> MagicMock:
    """Fix the F1 scores of one comparison; a second one fails the test."""
    mock = MagicMock(side_effect=[{"f1_score": champion}, {"f1_score": previous}])
    monkeypatch.setattr(rollback_module, "evaluate_model", mock)
    return mock


def aliases(settings: Settings) -> tuple[str | None, str | None]:
    """Return the versions of the champion and the previous champion."""
    return (
        find_alias_version(settings, "champion"),
        find_alias_version(settings, "previous-champion"),
    )


def assert_rolled_back(settings: Settings, reference: pd.DataFrame) -> None:
    """Check that no trace of the promotion of version 2 is left, except its tag."""
    assert aliases(settings) == ("1", None)
    assert MlflowClient().get_model_version(MODEL, "2").tags["rolled_back"] == "true"
    assert "rolled_back" not in MlflowClient().get_model_version(MODEL, "1").tags
    pd.testing.assert_frame_equal(pd.read_parquet(settings.REFERENCE_DATA_PATH), reference)
    assert not settings.TRAINING_HISTORY_PATH.exists()
    assert not settings.PREVIOUS_REFERENCE_DATA_PATH.exists()
    assert not settings.PREVIOUS_TRAINING_HISTORY_PATH.exists()


def test_nothing_to_do_without_previous_champion(trained: Settings) -> None:
    save_labels(trained)
    assert check_rollback(trained) == RollbackResult(False, "no previous champion")
    assert aliases(trained) == ("1", None)


def test_worse_champion_is_rolled_back(
    promoted: Settings,
    original_reference: pd.DataFrame,
    reload_api: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    save_labels(promoted)
    set_scores(monkeypatch, champion=0.3, previous=0.6)
    # The API must reload after the champion moved, but without waiting for the cleanup.
    reload_api.side_effect = lambda settings: aliases(settings) == ("1", "1")

    result = check_rollback(promoted, notify_api=True)

    assert result.rolled_back is True
    assert (result.champion_f1, result.previous_f1) == (0.3, 0.6)
    assert result.api_reloaded is True
    reload_api.assert_called_once_with(promoted)
    assert_rolled_back(promoted, original_reference)
    assert check_rollback(promoted).reason == "no previous champion"


@pytest.mark.parametrize("champion_f1", [0.9, 0.56], ids=["better", "within-margin"])
def test_good_champion_is_kept_and_checked_once(
    promoted: Settings, reload_api: MagicMock, monkeypatch: pytest.MonkeyPatch, champion_f1: float
) -> None:
    save_labels(promoted)
    scores = set_scores(monkeypatch, champion=champion_f1, previous=0.6)
    assert check_rollback(promoted, notify_api=True).rolled_back is False
    assert "already checked" in check_rollback(promoted, notify_api=True).reason
    assert scores.call_count == 2
    assert aliases(promoted) == ("2", "1")
    assert promoted.PREVIOUS_REFERENCE_DATA_PATH.exists()
    reload_api.assert_not_called()

    # Newer labels are checked again.
    save_labels(promoted, seed=2)
    set_scores(monkeypatch, champion=0.3, previous=0.6)
    assert check_rollback(promoted).rolled_back is True


def test_champion_is_not_judged_on_its_own_training_rows(
    promoted: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert "no labels since" in check_rollback(promoted).reason

    trained_on = pd.read_parquet(promoted.TRAINING_HISTORY_PATH).tail(50)
    fresh = build_batch("drifted", BATCH_ROWS, promoted, seed=1)
    pd.concat([trained_on, fresh]).to_parquet(promoted.LABELED_BATCH_PATH, index=False)
    scores = set_scores(monkeypatch, champion=0.9, previous=0.6)
    check_rollback(promoted)
    rows = scores.call_args.args[1]
    assert rows.merge(trained_on).empty
    assert len(rows) > len(pd.read_parquet(promoted.TEST_DATA_PATH))


def fail_once(monkeypatch: pytest.MonkeyPatch, owner: object, name: str) -> None:
    """Make a function fail on its first call and work normally afterwards."""
    original: Callable[..., object] = getattr(owner, name)
    calls: list[int] = []

    def wrapper(*args: object, **kwargs: object) -> object:
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("interrupted")
        return original(*args, **kwargs)

    monkeypatch.setattr(owner, name, wrapper)


@pytest.mark.parametrize(
    ("owner", "step"),
    [
        (rollback_module, "restore_data"),
        (rollback_module, "copy_file"),
        (MlflowClient, "set_registered_model_alias"),
        (MlflowClient, "delete_registered_model_alias"),
        (rollback_module, "remove_backups"),
    ],
)
def test_interrupted_rollback_is_finished(
    promoted: Settings,
    original_reference: pd.DataFrame,
    monkeypatch: pytest.MonkeyPatch,
    owner: object,
    step: str,
) -> None:
    save_labels(promoted)
    # Only one comparison is possible: the second run must not need another.
    set_scores(monkeypatch, champion=0.3, previous=0.6)
    fail_once(monkeypatch, owner, step)
    with pytest.raises(RuntimeError, match="interrupted"):
        check_rollback(promoted)

    check_rollback(promoted)
    assert_rolled_back(promoted, original_reference)


def test_interrupted_promotion_is_cleaned_up(
    trained: Settings, original_reference: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    save_traffic(trained, "drifted")
    set_drift(monkeypatch, detected=True)
    set_f1_scores(monkeypatch, champion=0.5, challenger=0.9)
    move_alias = MlflowClient.set_registered_model_alias

    def fail_for_champion(client: MlflowClient, name: str, alias: str, version: str) -> None:
        if alias == "champion":
            raise RuntimeError("interrupted")
        move_alias(client, name, alias, version)

    with monkeypatch.context() as patch:
        patch.setattr(MlflowClient, "set_registered_model_alias", fail_for_champion)
        with pytest.raises(RuntimeError, match="interrupted"):
            retrain(trained)
    assert aliases(trained) == ("1", "1")

    check_rollback(trained)
    assert aliases(trained) == ("1", None)
    assert "rolled_back" not in MlflowClient().get_model_version(MODEL, "1").tags
    pd.testing.assert_frame_equal(pd.read_parquet(trained.REFERENCE_DATA_PATH), original_reference)


def test_existing_training_history_is_restored(
    promoted: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    history = pd.read_parquet(promoted.TRAINING_HISTORY_PATH)
    save_labels(promoted)
    with monkeypatch.context() as patch:
        set_f1_scores(patch, champion=0.5, challenger=0.9)
        assert retrain(promoted, force=True).promoted
    assert aliases(promoted) == ("3", "2")
    assert len(pd.read_parquet(promoted.TRAINING_HISTORY_PATH)) > len(history)

    assert check_rollback(promoted, force=True).rolled_back is True
    assert aliases(promoted) == ("2", None)
    pd.testing.assert_frame_equal(pd.read_parquet(promoted.TRAINING_HISTORY_PATH), history)


def test_requested_rollback_needs_no_new_labels(
    promoted: Settings, original_reference: pd.DataFrame
) -> None:
    assert not rollback_requested(promoted)
    assert request_rollback(promoted) == "2"
    assert rollback_requested(promoted)
    # Only requested so far: the caller must not change anything itself.
    assert aliases(promoted) == ("2", "1")

    result = check_rollback(promoted)
    assert (result.rolled_back, result.reason) == (True, "requested")
    assert_rolled_back(promoted, original_reference)
    assert not rollback_requested(promoted)


def test_impossible_rollback_cannot_be_requested(trained: Settings) -> None:
    with pytest.raises(RollbackError, match="no previous champion"):
        request_rollback(trained)
    assert not rollback_requested(trained)


def test_missing_backup_prevents_rollback(promoted: Settings) -> None:
    save_labels(promoted)
    promoted.PREVIOUS_REFERENCE_DATA_PATH.unlink()
    assert "not backed up" in check_rollback(promoted).reason
    with pytest.raises(RollbackError, match="not backed up"):
        check_rollback(promoted, force=True)
    with pytest.raises(RollbackError, match="not backed up"):
        request_rollback(promoted)
    assert aliases(promoted) == ("2", "1")


def test_model_trained_on_swapped_labels_is_replaced(
    trained: Settings, original_reference: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The whole story with real scores: bad labels, bad model, rollback, good model."""
    set_drift(monkeypatch, detected=True)
    batch = save_traffic(trained, "drifted")
    batch[TARGET_COLUMN] = 1 - batch[TARGET_COLUMN]
    batch.to_parquet(trained.LABELED_BATCH_PATH, index=False)
    assert retrain(trained).promoted is True

    save_labels(trained)
    result = check_rollback(trained)
    assert result.rolled_back is True
    assert result.champion_f1 < result.previous_f1
    assert_rolled_back(trained, original_reference)

    # The batch that exposed the bad model is still available for retraining.
    healed = retrain(trained)
    assert healed.promoted is True
    assert (healed.champion_version, healed.challenger_version) == ("1", "3")
    assert aliases(trained) == ("3", "1")


def test_command_line(monkeypatch: pytest.MonkeyPatch) -> None:
    mock = MagicMock(return_value=RollbackResult(False, "none"))
    monkeypatch.setattr(rollback_module, "check_rollback", mock)
    assert rollback_module.main(["--force", "--notify-api"]) == 0
    mock.assert_called_once_with(force=True, notify_api=True)
    mock.side_effect = RollbackError("nothing to return to")
    assert rollback_module.main([]) == 1
