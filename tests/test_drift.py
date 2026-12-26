"""Tests for the traffic simulator and the drift check. No running API is needed."""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pandas as pd
import pytest
import requests

from src.api.schemas import TransactionRequest
from src.config import Settings
from src.data.preprocess import (
    ALL_COLUMNS,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    prepare_data,
)
from src.monitoring import drift, simulator
from src.monitoring.drift import (
    DriftCheckError,
    DriftResult,
    detect_drift,
    load_production,
    load_reference,
)
from src.monitoring.simulator import (
    Mode,
    SimulationError,
    build_batch,
    find_new_fraud_columns,
    simulate,
)

SEED = 0


@pytest.fixture
def reference(settings: Settings) -> pd.DataFrame:
    """Reference data of a saved baseline."""
    return prepare_data(settings).train


def write_log(settings: Settings, batch: pd.DataFrame) -> None:
    """Write a batch to the prediction log in the format of the API."""
    settings.PREDICTIONS_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    records = batch[FEATURE_COLUMNS].to_dict(orient="records")
    lines = [json.dumps({"model_version": "1", "features": record}) for record in records]
    settings.PREDICTIONS_LOG_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


class FakeSession:
    """Stands in for requests.Session: validates rows like the API, flags none as fraud."""

    health = "ok"
    reject_first = False

    def __init__(self) -> None:
        self.posts = 0

    def __enter__(self) -> "FakeSession":
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def get(self, url: str, timeout: float) -> Any:
        if self.health == "down":
            raise requests.ConnectionError("refused")
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"status": self.health})

    def post(self, url: str, json: dict[str, float], timeout: float) -> Any:
        TransactionRequest(**json)
        self.posts += 1
        ok = not (self.reject_first and self.posts == 1)
        return SimpleNamespace(
            ok=ok, status_code=200 if ok else 422, json=lambda: {"is_fraud": False}
        )


@pytest.fixture
def api(monkeypatch: pytest.MonkeyPatch) -> type[FakeSession]:
    """Replace the HTTP session; attributes set on the returned class change its behavior."""
    fake = type("Session", (FakeSession,), {})
    monkeypatch.setattr(simulator.requests, "Session", fake)
    return fake


# --- Simulator ---


@pytest.mark.parametrize("mode", ["normal", "drifted"])
def test_batch_keeps_schema_and_api_limits(
    settings: Settings, reference: pd.DataFrame, mode: Mode
) -> None:
    batch = build_batch(mode, 200, settings, SEED)
    assert batch.columns.tolist() == ALL_COLUMNS
    assert len(batch) == 200
    assert not batch.isna().any().any()
    assert set(batch[TARGET_COLUMN].unique()) <= {0, 1}
    assert (batch[["Time", "Amount"]] >= 0).all().all()


def test_drift_shifts_mean_and_scale(settings: Settings, reference: pd.DataFrame) -> None:
    normal = build_batch("normal", 2_000, settings, SEED)
    drifted = build_batch("drifted", 2_000, settings, SEED)
    columns = settings.SIMULATOR_DRIFT_COLUMNS
    assert "Amount" in columns
    assert sum(column.startswith("V") for column in columns) >= 12

    std = reference[columns].std()
    assert ((normal[columns].mean() - reference[columns].mean()).abs() < 0.2 * std).all()
    assert (drifted[columns].mean() - reference[columns].mean() > 0.7 * std).all()
    v_columns = [column for column in columns if column != "Amount"]
    assert (drifted[v_columns].std() > 1.3 * std[v_columns]).all()


def test_normal_batch_is_unseen_and_unchanged(settings: Settings, reference: pd.DataFrame) -> None:
    batch = build_batch("normal", 500, settings, SEED)
    replay = pd.read_parquet(settings.REPLAY_DATA_PATH)
    assert len(batch.merge(replay)) == 500
    assert batch.merge(reference).empty


def test_drift_moves_fraud_signal(settings: Settings, reference: pd.DataFrame) -> None:
    drifted = build_batch("drifted", 2_000, settings, SEED)
    assert drifted[TARGET_COLUMN].mean() == pytest.approx(settings.SIMULATOR_DRIFT_FRAUD_RATE)
    new_columns = find_new_fraud_columns(pd.read_parquet(settings.REPLAY_DATA_PATH), settings)
    known_columns = list(settings.SYNTHETIC_FRAUD_SHIFTS)
    assert len(new_columns) == settings.SIMULATOR_DRIFT_FRAUD_COLUMNS
    assert not set(new_columns) & {*known_columns, *settings.SIMULATOR_DRIFT_COLUMNS}

    means = drifted.groupby(TARGET_COLUMN).mean()
    gap = means.loc[1] - means.loc[0]
    assert (gap[known_columns].abs() < 0.4).all()
    assert (gap[new_columns] > 1.5).all()


def test_too_many_rows_raise(settings: Settings, reference: pd.DataFrame) -> None:
    with pytest.raises(SimulationError, match="only 4000 are available"):
        build_batch("normal", 4_001, settings)


def test_seed_makes_batch_reproducible(settings: Settings, reference: pd.DataFrame) -> None:
    first = build_batch("drifted", 100, settings, SEED)
    pd.testing.assert_frame_equal(first, build_batch("drifted", 100, settings, SEED))
    assert not first.equals(build_batch("drifted", 100, settings))


def test_batch_without_baseline_uses_synthetic_data(settings: Settings) -> None:
    assert not settings.REPLAY_DATA_PATH.exists()
    assert len(build_batch("normal", 50, settings, SEED)) == 50


def test_simulate_saves_only_accepted_rows(
    settings: Settings, reference: pd.DataFrame, api: type[FakeSession]
) -> None:
    api.reject_first = True
    result = simulate("drifted", 60, settings, seed=SEED)
    assert (result.sent, result.accepted, result.fraud_caught) == (60, 59, 0)

    expected = build_batch("drifted", 60, settings, SEED).iloc[1:].reset_index(drop=True)
    saved = pd.read_parquet(settings.LABELED_BATCH_PATH)
    assert [path.name for path in settings.PRODUCTION_DATA_DIR.iterdir()] == [
        settings.LABELED_BATCH_PATH.name
    ]
    pd.testing.assert_frame_equal(saved, expected)
    assert result.fraud_rows == saved[TARGET_COLUMN].sum() > 0


def test_swapped_labels_are_saved(
    settings: Settings, reference: pd.DataFrame, api: type[FakeSession]
) -> None:
    simulate("drifted", 60, settings, seed=SEED, swap_labels=True)
    expected = build_batch("drifted", 60, settings, SEED)
    saved = pd.read_parquet(settings.LABELED_BATCH_PATH)
    pd.testing.assert_series_equal(saved[TARGET_COLUMN], 1 - expected[TARGET_COLUMN])
    pd.testing.assert_frame_equal(saved[FEATURE_COLUMNS], expected[FEATURE_COLUMNS])


@pytest.mark.parametrize("clear_log", [True, False])
def test_log_is_cleared_only_on_request(
    settings: Settings, reference: pd.DataFrame, api: type[FakeSession], clear_log: bool
) -> None:
    write_log(settings, reference.head(3))
    simulate("normal", 5, settings, clear_log=clear_log, seed=SEED)
    assert settings.PREDICTIONS_LOG_PATH.exists() is not clear_log


@pytest.mark.parametrize("health", ["down", "degraded"])
def test_unavailable_api_leaves_log_and_labels_untouched(
    settings: Settings, reference: pd.DataFrame, api: type[FakeSession], health: str
) -> None:
    api.health = health
    write_log(settings, reference.head(3))
    with pytest.raises(SimulationError):
        simulate("normal", 5, settings, clear_log=True, seed=SEED)
    assert settings.PREDICTIONS_LOG_PATH.exists()
    assert not settings.LABELED_BATCH_PATH.exists()


# --- Drift check ---


@pytest.mark.parametrize(("mode", "expected"), [("normal", False), ("drifted", True)])
def test_detect_drift_and_write_reports(
    settings: Settings, reference: pd.DataFrame, mode: Mode, expected: bool
) -> None:
    write_log(settings, build_batch(mode, 300, settings, SEED))
    result = detect_drift(settings)

    assert result.drift_detected is expected
    assert result.threshold == settings.DRIFT_SHARE_THRESHOLD
    assert result.drifted_columns_share == pytest.approx(
        result.drifted_columns_count / len(FEATURE_COLUMNS)
    )
    assert "<html" in result.report_html_path.read_text(encoding="utf-8").lower()
    summary = json.loads(result.report_json_path.read_text(encoding="utf-8"))
    assert summary["drift_detected"] is expected
    assert summary["production_rows"] == 300
    p_values = summary["column_p_values"]
    assert set(p_values) == set(FEATURE_COLUMNS)
    drifted = [p for p in p_values.values() if p <= settings.DRIFT_P_VALUE_THRESHOLD]
    assert len(drifted) == result.drifted_columns_count


def test_missing_inputs_raise(settings: Settings) -> None:
    with pytest.raises(DriftCheckError, match="src.models.train"):
        detect_drift(settings)
    with pytest.raises(DriftCheckError, match="no predictions"):
        load_production(settings)


def test_short_log_raises(settings: Settings, reference: pd.DataFrame) -> None:
    write_log(settings, reference.head(settings.DRIFT_MIN_ROWS - 1))
    with pytest.raises(DriftCheckError, match="Only 49"):
        load_production(settings)


def test_large_reference_is_sampled(settings: Settings, reference: pd.DataFrame) -> None:
    small = settings.model_copy(update={"DRIFT_REFERENCE_ROWS": 100})
    sample = load_reference(small)
    assert len(sample) == 100
    pd.testing.assert_frame_equal(sample, load_reference(small))
    assert len(load_reference(settings)) == len(reference)


def test_only_latest_rows_are_checked(settings: Settings, reference: pd.DataFrame) -> None:
    write_log(settings, reference.head(80))
    production = load_production(settings.model_copy(update={"DRIFT_WINDOW_ROWS": 60}))
    expected = reference.loc[20:79, FEATURE_COLUMNS].reset_index(drop=True)
    pd.testing.assert_frame_equal(production, expected, check_dtype=False)


def test_malformed_lines_are_skipped(settings: Settings, reference: pd.DataFrame) -> None:
    write_log(settings, reference.head(60))
    with settings.PREDICTIONS_LOG_PATH.open("a", encoding="utf-8") as file:
        file.write('{"features": {"Time": 1.0}}\n{"features": {"Ti')
    production = load_production(settings)
    assert len(production) == 60
    assert production.columns.tolist() == FEATURE_COLUMNS


@pytest.mark.parametrize(("detected", "status"), [(False, 0), (True, 2)])
def test_exit_status_reports_drift(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, detected: bool, status: int
) -> None:
    result = DriftResult(detected, 9, 0.3, 0.3, tmp_path / "a.html", tmp_path / "b.json")
    monkeypatch.setattr(drift, "detect_drift", lambda: result)
    assert drift.main() == status


def test_exit_status_when_check_cannot_run(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(drift, "get_settings", lambda: settings)
    assert drift.main() == 1
