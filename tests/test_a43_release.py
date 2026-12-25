"""Alpha 43: version, closed rows and top-level names."""
import importlib

import sansqrit as sq
from sansqrit import catalog
from sansqrit.catalog.status_a43 import CHANGES


def test_version_and_rows():
    rows = {r["id"]: r for r in catalog.rows()}
    assert sq.__version__ == "2.0.0a43" and len(CHANGES) == 15
    assert all(rows[k]["status"] == v[0] and rows[k]["apis"] == v[1] and rows[k]["note"] == v[2] and len(v[2]) <= 240 for k, v in CHANGES.items())
    for _, apis, _ in CHANGES.values():
        for a in apis:
            _, module, name = a.split(".")
            assert getattr(importlib.import_module("sansqrit." + module), name)
    for name in ('model_report', 'schwinger_study', 'sensing_study', 'prove_equivalent', 'route_moves', 'lower_to_waveforms', 'to_quilt', 'plan_distribution', 'run_tasks', 'read_delta', 'read_iceberg', 'read_kuzu', 'extract_fields', 'build_package', 'verify_package'):
        assert callable(getattr(sq, name))
