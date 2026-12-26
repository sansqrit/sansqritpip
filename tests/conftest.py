import os
import tempfile

import pytest


@pytest.fixture(autouse=True)
def _isolated_home(monkeypatch, tmp_path):
    """Keep job stores and file writes inside a per-test temp directory."""
    monkeypatch.setenv("SANSQRIT_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("SANSQRIT_WORKSPACE", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    from sansqrit.jobs.manager import JobManager
    JobManager.reset_default()
    yield
    JobManager.reset_default()
