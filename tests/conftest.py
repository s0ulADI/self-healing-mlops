"""Shared fixtures."""

from pathlib import Path

import pytest

from src.config import Settings


@pytest.fixture
def settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    """Default settings rooted in tmp_path, isolated from the environment and .env."""
    for name in Settings.model_fields:
        monkeypatch.delenv(name, raising=False)
    return Settings(_env_file=None, PROJECT_ROOT=tmp_path)
