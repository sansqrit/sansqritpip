"""Alpha 40: version, closed rows and top-level names."""
import importlib

import sansqrit as sq
from sansqrit import catalog
from sansqrit.catalog.status_a40 import CHANGES


def test_version_and_rows():
    rows = {r["id"]: r for r in catalog.rows()}
    assert sq.__version__ == "2.0.0a40" and len(CHANGES) == 8
    assert all(rows[k]["status"] == v[0] and rows[k]["apis"] == v[1] and rows[k]["note"] == v[2] and len(v[2]) <= 240 for k, v in CHANGES.items())
    for _, apis, _ in CHANGES.values():
        for a in apis:
            _, module, name = a.split(".")
            assert getattr(importlib.import_module("sansqrit." + module), name)
    for name in ("prove_equal", "smt_equal", "zx_optimize", "ZHDiagram", "StabilizerTrain", "verify_triple", "ReversibleProgram", "Oracle"):
        assert callable(getattr(sq, name))
