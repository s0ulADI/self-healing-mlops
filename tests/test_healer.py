"""Tests for the healing loop. Retraining and rollback have their own tests."""

import json
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Event, Thread
from unittest.mock import MagicMock

import pytest
import requests

from src.config import Settings
from src.models.retrain import RetrainError, RetrainResult
from src.models.rollback import RollbackResult
from src.monitoring import healer
from src.monitoring.drift import DriftCheckError


@pytest.fixture
def steps(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Replace everything a cycle calls. By default, the API serves the champion."""
    mock = MagicMock()
    mock.retrain.return_value = RetrainResult(drift_detected=False, skip_reason="healthy")
    mock.check_rollback.return_value = RollbackResult(rolled_back=False, reason="none")
    mock.get_served_version.return_value = "1"
    mock.get_champion_version.return_value = "1"
    for name in (
        "check_rollback",
        "retrain",
        "get_served_version",
        "get_champion_version",
        "notify_reload",
    ):
        monkeypatch.setattr(healer, name, getattr(mock, name))
    return mock


@pytest.fixture
def health_url() -> Iterator[str]:
    """URL of a local server that answers like /health, with version 3."""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            body = json.dumps({"path": self.path, "model_version": "3"}).encode()
            self.send_response(200 if self.path == "/health" else 404)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            return None

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
        yield f"http://127.0.0.1:{server.server_port}/"
        server.shutdown()


def test_cycle_retrains_and_leaves_synced_api_alone(settings: Settings, steps: MagicMock) -> None:
    healer.run_cycle(settings)
    steps.retrain.assert_called_once_with(settings, notify_api=True)
    steps.notify_reload.assert_not_called()


@pytest.mark.parametrize("served", ["1", None], ids=["old-model", "no-model"])
def test_sync_repeats_missed_reload(
    settings: Settings, steps: MagicMock, served: str | None
) -> None:
    steps.get_served_version.return_value = served
    steps.get_champion_version.return_value = "2"
    healer.sync_api(settings)
    steps.notify_reload.assert_called_once_with(settings)


def test_cycle_rolls_back_and_syncs_api_before_retraining(
    settings: Settings, steps: MagicMock
) -> None:
    # The reload during the rollback failed, so the API still serves the bad version.
    steps.get_served_version.side_effect = ["2", "1"]
    healer.run_cycle(settings)
    steps.check_rollback.assert_called_once_with(settings, notify_api=True)
    assert [call[0] for call in steps.mock_calls] == [
        "check_rollback",
        "get_served_version",
        "get_champion_version",
        "notify_reload",
        "retrain",
        "get_served_version",
        "get_champion_version",
    ]


def test_failed_rollback_blocks_retraining_but_not_sync(
    settings: Settings, steps: MagicMock
) -> None:
    steps.check_rollback.side_effect = RuntimeError("registry unavailable")
    healer.run_cycle(settings)
    steps.retrain.assert_not_called()
    steps.get_served_version.assert_called_once()


@pytest.mark.parametrize(
    "error", [DriftCheckError("few rows"), RetrainError("no batch"), RuntimeError("unexpected")]
)
def test_cycle_survives_retraining_errors(
    settings: Settings, steps: MagicMock, error: Exception
) -> None:
    steps.retrain.side_effect = error
    healer.run_cycle(settings)
    assert steps.get_served_version.call_count == 2


def test_cycle_survives_unreachable_api(settings: Settings, steps: MagicMock) -> None:
    steps.get_served_version.side_effect = requests.ConnectionError("refused")
    healer.run_cycle(settings)
    steps.notify_reload.assert_not_called()


def test_served_version_comes_from_health_endpoint(settings: Settings, health_url: str) -> None:
    api_settings = settings.model_copy(update={"API_URL": health_url})
    assert healer.get_served_version(api_settings) == "3"


def test_loop_repeats_until_stopped(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    stop = Event()
    cycles: list[Settings] = []

    def run_cycle(current: Settings) -> None:
        cycles.append(current)
        if len(cycles) == 3:
            stop.set()

    monkeypatch.setattr(healer, "run_cycle", run_cycle)
    monkeypatch.setattr(healer, "rollback_requested", lambda settings: False)
    healer.run_forever(settings.model_copy(update={"HEAL_INTERVAL_SECONDS": 0.001}), stop)
    assert len(cycles) == 3


def test_requested_rollback_ends_the_wait_early(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    # An outage while looking for requests must not end the loop.
    requested = MagicMock(side_effect=[False, RuntimeError("registry unavailable"), True])
    monkeypatch.setattr(healer, "rollback_requested", requested)
    fast = settings.model_copy(update={"HEAL_INTERVAL_SECONDS": 60, "HEAL_POLL_SECONDS": 0.001})
    healer.wait_for_next_cycle(fast, Event())
    assert requested.call_count == 3


def test_once_runs_a_single_cycle(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    cycle = MagicMock()
    monkeypatch.setattr(healer, "run_cycle", cycle)
    monkeypatch.setattr(healer, "get_settings", lambda: settings)
    assert healer.main(["--once"]) == 0
    cycle.assert_called_once_with(settings)
