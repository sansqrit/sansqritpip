"""Alpha 41: version, closed rows and top-level names."""
import importlib

import sansqrit as sq
from sansqrit import catalog
from sansqrit.catalog.status_a41 import CHANGES


def test_version_and_rows():
    rows = {r["id"]: r for r in catalog.rows()}
    assert sq.__version__ == "2.0.0a41" and len(CHANGES) == 8
    assert all(rows[k]["status"] == v[0] and rows[k]["apis"] == v[1] and rows[k]["note"] == v[2] and len(v[2]) <= 240 for k, v in CHANGES.items())
    for _, apis, _ in CHANGES.values():
        for a in apis:
            _, module, name = a.split(".")
            assert getattr(importlib.import_module("sansqrit." + module), name)
    for name in ('saturate_optimize', 'compile_with_proof', 'check_certificate', 'CostModel', 'choose_circuit', 'QirDevice', 'qir_adapt', 'qir_round_trip', 'DynamicDevice', 'validate_dynamic', 'tket_compile', 'error_budget', 'error_dashboard'):
        assert callable(getattr(sq, name))
