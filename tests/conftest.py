"""Shared test setup."""

from pathlib import Path

import pytest
from lager import configure_lager


@pytest.fixture(autouse=True, scope="session")
def lager_log(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Write lager's parameter log to a temporary file."""
    log_file = tmp_path_factory.mktemp("lager") / "lager.yaml"
    configure_lager(log_file)
    return log_file
