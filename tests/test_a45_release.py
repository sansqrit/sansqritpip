"""Alpha 45: version, closed rows and top-level names."""
import importlib

import sansqrit as sq
from sansqrit import catalog
from sansqrit.catalog.status_a45 import CHANGES


def test_version_and_rows():
    rows = {r["id"]: r for r in catalog.rows()}
    assert sq.__version__ == "2.0.0a45" and len(CHANGES) == 19
    assert all(rows[k]["status"] == v[0] and rows[k]["apis"] == v[1] and rows[k]["note"] == v[2] and len(v[2]) <= 240 for k, v in CHANGES.items())
    for _, apis, _ in CHANGES.values():
        for a in apis:
            _, module, name = a.split(".")
            assert getattr(importlib.import_module("sansqrit." + module), name)
    for name in ('replay_kafka', 'MqttCollector', 'follow_sse', 'follow_websocket', 'consume_checkpointed', 'read_object', 'read_series', 'SecretStore', 'VaultKV', 'verify_audit', 'cudaq_source', 'run_cudaq', 'submit_azure', 'snapshot', 'compile_for', 'run_snapshot', 'release_review', 'review_wheel', 'data_inventory', 'run_experiment', 'list_experiments'):
        assert callable(getattr(sq, name))
