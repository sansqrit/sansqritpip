"""Tests against real servers run when their address is set. CI sets SANSQRIT_REQUIRE_SERVERS, so a skip there fails."""
import os
import time

import pytest


def server(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        if os.environ.get("SANSQRIT_REQUIRE_SERVERS"):
            pytest.fail(f"{name} is not set although this job must run against real servers")
        pytest.skip(f"{name} is not set")
    return value


def until(action, seconds: float = 60.0):
    """Call ``action`` until it stops raising: servers need a moment to start."""
    deadline = time.monotonic() + seconds
    while True:
        try:
            return action()
        except Exception:
            if time.monotonic() > deadline:
                raise
            time.sleep(1.0)
