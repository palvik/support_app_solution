"""Shared test setup."""

import pytest

from app.settings import get_settings
from app.tools import reset_demo_state


@pytest.fixture(autouse=True)
def fresh_demo_data():
    """Every test starts with no writes. Clearing only AUDIT_LOG is not enough since Module 8:
    the idempotency keys would make a later test's identical note a silent no-op."""
    reset_demo_state()
    yield
    reset_demo_state()


@pytest.fixture(autouse=True)
def no_run_files(monkeypatch):
    """Tests never write run records into the project. Recording tests pass their own sink."""
    monkeypatch.setenv('RECORD_RUNS', 'false')
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()
