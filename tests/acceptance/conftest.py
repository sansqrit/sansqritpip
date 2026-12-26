"""Feature acceptance suite: one or more tests per register row, with a per-row JSON report.

Set SANSQRIT_ACCEPTANCE_REPORT=/path/report.json to write the report.
"""
import json
import os
import sys
import time

import pytest

sys.path.insert(0, os.path.dirname(__file__))

_RESULTS: dict[str, dict] = {}


def pytest_configure(config):
    config.addinivalue_line("markers", "covers(*ids): register or gap rows this test verifies")


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    rep = outcome.get_result()
    ids = []
    for m in item.iter_markers(name="covers"):
        ids.extend(m.args)
    entry = _RESULTS.setdefault(item.nodeid, {"nodeid": item.nodeid, "covers": sorted(set(ids)), "outcome": "passed",
                                              "duration": 0.0, "message": ""})
    entry["duration"] += rep.duration
    if rep.failed:
        entry["outcome"] = "failed" if rep.when == "call" else "error"
        text = str(rep.longrepr)
        entry["message"] = text.strip().splitlines()[-1][:400] if text.strip() else ""
    elif rep.skipped and entry["outcome"] == "passed":
        entry["outcome"] = "skipped"
        lr = rep.longrepr
        entry["message"] = (lr[2] if isinstance(lr, tuple) else str(lr))[:400]


def pytest_sessionfinish(session, exitstatus):
    path = os.environ.get("SANSQRIT_ACCEPTANCE_REPORT")
    if path:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump({"created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                       "python": sys.version.split()[0], "tests": list(_RESULTS.values())}, fh, indent=1)
