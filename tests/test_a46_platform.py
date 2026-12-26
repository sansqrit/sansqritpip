"""Rows outside the package that the package can settle: G-10, G-11, G-27 (in part), G-28, G-34, G-36, G-39, REV-033, COM-035.

Every pilot and every data set here is made up to exercise the rules. None of it is evidence about a customer.
"""
import json
import pickle
import secrets
import sqlite3
import subprocess
import sys

import numpy as np
import pytest

from sansqrit.assurance_a46 import Revocations, model_card, split_manifest
from sansqrit.errors import SecurityError, ValidationError, VerificationError
from sansqrit.pilot_a46 import Pilot
from sansqrit.vault_a45 import SecretStore


# ---------------------------------------------------------------- REV-033, COM-035
def _open(tmp_path, *, synthetic):
    pilot = Pilot(tmp_path / "pilot.json")
    pilot.open(name="routing", owner="ana", data_rights="made up for this test", synthetic=synthetic,
               baseline={"metric": "cost", "value": 100.0, "how": "made up"},
               exit_criteria=[{"metric": "cost", "at_most": 95.0}, {"metric": "on_time", "at_least": 0.9}])
    return pilot


def test_promotion_is_blocked_while_evidence_is_missing(tmp_path):
    pilot = _open(tmp_path, synthetic=False)
    report = tmp_path / "report.csv"
    report.write_text("cost,93\n")
    with pytest.raises(SecurityError, match="no evidence for cost; no evidence for on_time"):
        pilot.promote(by="carla", reason="r")
    pilot.add_evidence(report, metric="cost", value=93, by="ben")
    with pytest.raises(SecurityError, match="no evidence for on_time"):
        pilot.promote(by="carla", reason="r")
    pilot.add_evidence(report, metric="on_time", value=0.5, by="ben")
    with pytest.raises(SecurityError, match="on_time is 0.5, which misses"):
        pilot.promote(by="carla", reason="r")
    pilot.add_evidence(report, metric="on_time", value=0.97, by="ben")
    report.write_text("cost,1\n")
    with pytest.raises(SecurityError, match="gone or changed"):
        pilot.promote(by="carla", reason="r")
    report.write_text("cost,93\n")
    with pytest.raises(SecurityError, match="owner"):
        pilot.promote(by="ana", reason="r")
    assert pilot.missing() == [] and pilot.promote(by="carla", reason="criteria met")["by"] == "carla"
    with pytest.raises(ValidationError):
        pilot.promote(by="carla", reason="again")


def test_made_up_data_never_promotes_and_terms_cannot_change(tmp_path):
    pilot = _open(tmp_path, synthetic=True)
    report = tmp_path / "r.csv"
    report.write_text("x\n")
    pilot.add_evidence(report, metric="cost", value=1, by="ben")
    pilot.add_evidence(report, metric="on_time", value=1, by="ben")
    with pytest.raises(SecurityError, match="made up"):
        pilot.promote(by="carla", reason="r")
    with pytest.raises(ValidationError):
        _open(tmp_path, synthetic=False)
    state = json.loads(pilot.path.read_text())
    state["terms"]["synthetic"] = False
    pilot.path.write_text(json.dumps(state))
    with pytest.raises(SecurityError, match="terms were changed"):
        pilot.status()


@pytest.mark.parametrize("change", [{"owner": " "}, {"data_rights": ""}, {"baseline": {"metric": "m", "value": 1}},
                                    {"exit_criteria": []}, {"synthetic": None}])
def test_a_pilot_needs_owner_rights_baseline_and_exit_criteria(tmp_path, change):
    terms = dict(name="n", owner="o", data_rights="d", baseline={"metric": "m", "value": 1, "how": "h"},
                 exit_criteria=[{"metric": "m", "at_least": 2}], synthetic=False)
    with pytest.raises(ValidationError):
        Pilot(tmp_path / "p.json").open(**{**terms, **change})


# ---------------------------------------------------------------- G-36, G-39
def test_model_card_drift_approval_and_revocation(tmp_path):
    from sansqrit.learn_a24 import reuploading
    from sansqrit.modelops_a28 import DriftMonitor, MLTask, ModelRegistry, Predictor
    from sansqrit.study_a28 import dataset

    x, y = dataset("moons", 60)
    rows = [{"a": a, "b": b, "label": int(v)} for (a, b), v in zip(x.tolist(), y.tolist())]
    task = MLTask("classification", ("a", "b"), "label")
    split = split_manifest(task, rows, seed=3)
    assert split == split_manifest(task, rows, seed=3) != split_manifest(task, rows, seed=4)
    assert sum(p["rows"] for p in split["parts"].values()) == 60
    registry = ModelRegistry(tmp_path / "models")
    digest = registry.add("1", Predictor.train(reuploading(2, layers=1), x, y, steps=10), evidence={"made": "up"}, by="ana")
    revoked = Revocations(tmp_path / "revoked.jsonl")

    def card():
        return model_card(registry, "1", intended_use="a test", limits="made-up data", split=split, revocations=revoked)

    assert card()["approval"] == "not approved"
    registry.shadow("1", by="ben", reason="r")
    registry.promote("1", by="ben", reason="r")
    assert card()["approval"] == "active" and len(card()["history"]) == 2 and card()["sha256"] == digest
    monitor = DriftMonitor(x, np.zeros(60))
    assert monitor.check(x + 5.0, np.zeros(60)) != monitor.check(x, np.zeros(60))
    revoked.add(digest, kind="model", by="carla", reason="wrong labels in training")
    assert card()["approval"] == "revoked" and "wrong labels" in card()["revoked"]
    with pytest.raises(SecurityError):
        revoked.check(digest)
    revoked.check(b"something else")
    revoked.path.write_text(revoked.path.read_text().replace("carla", "other"))
    with pytest.raises(VerificationError):
        revoked.entries()
    with pytest.raises(ValidationError):
        Revocations(tmp_path / "n.jsonl").add("not a digest", kind="k", by="b", reason="r")


# ---------------------------------------------------------------- G-10
def test_a_secret_cannot_get_into_a_job_payload_or_a_log(tmp_path):
    value = secrets.token_hex(16)

    class Keychain:
        def read(self, name, version=None):
            return {"value": value}, 1

    store = SecretStore(Keychain(), tmp_path / "audit.jsonl", actor="ana", allow=["provider/*"])
    secret = store.get("provider/key")
    for leak in (lambda: json.dumps({"inputs": {"key": secret}}), lambda: pickle.dumps(secret)):
        with pytest.raises((TypeError, pickle.PicklingError, SecurityError)):
            leak()
    assert value not in repr(secret) + str(secret) + f"{secret}" + (tmp_path / "audit.jsonl").read_text()


# ---------------------------------------------------------------- G-11
def test_one_tenant_never_reads_what_another_cached():
    from sansqrit.matrix_a9 import Expr
    from sansqrit.matrix_a10 import parameter
    from sansqrit.matrix_engine import MatrixEngine

    a, b = parameter("A", (2, 2)), parameter("B", (2, 2))
    expr, data = Expr("matmul", (2, 2), (a, b)), {"A": np.array([[1, 2], [3, 4]]), "B": np.eye(2)}
    cache = MatrixEngine().tenant_cache(max_tenants=2)
    one, two = cache.provision("one"), cache.provision("two")
    first = cache.evaluate("one", one, expr, data)
    with pytest.raises(ValidationError):
        cache.resolve("two", one, first["handle"])
    with pytest.raises(Exception):
        cache.resolve("two", two, first["handle"])
    before = cache.stats("two", two)
    cache.evaluate("two", two, expr, data)
    assert cache.stats("two", two) != before  # computed for tenant two, not taken from tenant one


# ---------------------------------------------------------------- G-27 (in part)
def test_quotas_and_the_records_of_the_gateway_are_per_tenant(tmp_path):
    from sansqrit.errors import BudgetExceededError, ResourceLimitExceeded
    from sansqrit.gateway_a39 import Gateway, Limits
    from sansqrit.registry import REGISTRY

    try:
        with Gateway(tmp_path / "service", secrets.token_bytes(32), limits=Limits(per_minute=2)) as gate:
            one = gate.sign_in(gate.workspace.add_actor("one", "ana", ["planner"]))
            two = gate.sign_in(gate.workspace.add_actor("two", "eve", ["planner"]))
            gate.count(one)
            gate.count(one)
            with pytest.raises((BudgetExceededError, ResourceLimitExceeded)):
                gate.count(one)
            gate.count(two)  # the other tenant has its own quota
        databases = list((tmp_path / "service").rglob("*.db"))
        assert databases
        lacking = set()
        for path in databases:
            db = sqlite3.connect(path)
            for (table,) in db.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'").fetchall():
                columns = {r[1] for r in db.execute(f'PRAGMA table_info("{table}")')}
                if "tenant" not in columns:
                    lacking.add(f"{path.name}:{table}")
            db.close()
        # every table that holds something of a tenant has the column; what is left is configuration and schema bookkeeping
        assert {x.split(":")[1] for x in lacking} <= {"service_format", "service_tariff", "sansqrit_receipts", "meta", "schema_version"}, sorted(lacking)
    finally:
        REGISTRY._entries.pop("service.call", None)


# ---------------------------------------------------------------- G-28
def test_local_use_needs_no_gateway_and_no_network():
    program = """
import socket, sys
def refused(*a, **k): raise AssertionError("a network socket was opened")
socket.socket = socket.create_connection = refused
import sansqrit as sq
r = sq.run("optimization.knapsack", values=[6, 5], weights=[3, 2], capacity=4)
assert r.objective == 6
assert not [m for m in sys.modules if m.startswith("sansqrit.gateway")], "the gateway was loaded"
"""
    done = subprocess.run([sys.executable, "-c", program], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr[-2000:]


# ---------------------------------------------------------------- G-34
def test_write_back_is_off_until_a_target_is_named_and_export_comes_first(tmp_path):
    from sansqrit.data_io import write_table
    from sansqrit.governance_a25 import Workspace

    ws = Workspace(tmp_path / "work.db", secrets.token_bytes(32))
    ana = ws.sign_in(ws.add_actor("acme", "ana", ["planner"]))
    run = ana.run("optimization.knapsack", {"values": [6, 5], "weights": [3, 2], "capacity": 4}, keep_days=1)
    with pytest.raises(ValidationError):
        ana.request_change(run["id"], "erp", [{"item": 0, "take": 1}])
    assert not ws.targets
    for suffix in (".csv", ".json"):
        write_table([{"item": 0, "take": 1}], tmp_path / ("plan" + suffix))
        assert "take" in (tmp_path / ("plan" + suffix)).read_text()
