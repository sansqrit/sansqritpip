"""Alpha 39: the measured cases of the service keep their limits."""
import json

import pytest

from sansqrit.registry import REGISTRY
from sansqrit.service_cases_a39 import deadline_case, failover_case, reuse_case, run_cases, service_case


@pytest.fixture(autouse=True)
def clean_registry():
    yield
    REGISTRY._entries.pop("service.call", None)  # other tests count the registered functions


def test_reuse_pays_less_for_the_same_information(tmp_path):
    r = reuse_case(tmp_path)
    m = r["measured"]
    assert r["passed"], r
    # 36 grid points and one of 4000 shots; three grid points and the first 1000 of the 4000 shots were there already
    assert m["points asked"] == 37 and m["points from the store"] >= 3 and abs(m["paid"] - (m["asked"] - m["points from the store"] * 0.6 - 0.3)) < 1e-9


def test_failover_finishes_more_jobs_within_the_price_limit(tmp_path):
    r = failover_case(tmp_path, jobs=30)
    assert r["passed"], r
    assert r["measured"]["with failover"]["done"] > r["measured"]["one place"]["done"]


def test_deadlines():
    r = deadline_case()
    assert r["passed"], r


def test_cancelled_jobs_and_tenants(tmp_path):
    cancel, tenants = service_case(tmp_path)
    assert cancel["passed"], cancel
    assert tenants["passed"], tenants
    assert "cases.wait" not in REGISTRY.names() and json.loads(json.dumps([cancel, tenants])) and callable(run_cases)


# ---------------------------------------------------------------- the release
def test_version_and_rows():
    import importlib

    import sansqrit as sq
    from sansqrit import catalog
    from sansqrit.catalog.status_a39 import CHANGES
    rows = {r["id"]: r for r in catalog.rows()}
    assert sq.__version__ == "2.0.0a39" and len(CHANGES) == 22 and sum(v[0] == "available" for v in CHANGES.values()) == 20
    assert all(rows[k]["status"] == v[0] and rows[k]["apis"] == v[1] and rows[k]["note"] == v[2] and len(v[2]) <= 240 for k, v in CHANGES.items())
    for _, apis, _ in CHANGES.values():
        for a in apis:
            _, module, name = a.split(".")
            assert getattr(importlib.import_module("sansqrit." + module), name)
    for name in ("ServiceClient", "run_hybrid"):
        assert callable(getattr(sq, name))
