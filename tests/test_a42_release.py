"""Alpha 42: version, closed rows and top-level names."""
import importlib

import sansqrit as sq
from sansqrit import catalog
from sansqrit.catalog.status_a42 import CHANGES


def test_version_and_rows():
    rows = {r["id"]: r for r in catalog.rows()}
    assert sq.__version__ == "2.0.0a42" and len(CHANGES) == 13
    assert all(rows[k]["status"] == v[0] and rows[k]["apis"] == v[1] and rows[k]["note"] == v[2] and len(v[2]) <= 240 for k, v in CHANGES.items())
    for _, apis, _ in CHANGES.values():
        for a in apis:
            _, module, name = a.split(".")
            assert getattr(importlib.import_module("sansqrit." + module), name)
    for name in ('prove_infeasible', 'prove_bound', 'check_proof', 'objective_gap', 'repair_plan', 'ShardedRun', 'Quantity', 'build_sbom', 'draft_problem', 'Glossary', 'run_workflow', 'to_quil'):
        assert callable(getattr(sq, name))
