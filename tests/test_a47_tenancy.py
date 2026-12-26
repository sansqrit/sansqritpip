"""G-27: every record of a job carries its tenant, one tenant cannot reach another's job, and older files are migrated."""
import hashlib
import secrets
import sqlite3

import pytest

from sansqrit.errors import JobStateError, ValidationError
from sansqrit.gateway_a39 import Gateway
from sansqrit.jobs.queue_a24 import JobQueue
from sansqrit.matrix_engine import SparseMatrix
from sansqrit.smx_a27 import encode_smx
from sansqrit.registry import REGISTRY
from sansqrit.store_a27 import BlobStore, base45, from_token, to_token

KNAPSACK = {"values": [6, 5], "weights": [3, 2], "capacity": 4}
OWNED = ("queue", "queue_events", "jobs", "transitions", "artifacts", "audit")


def tenants(path, table):
    with sqlite3.connect(path) as db:
        out = {r[0] for r in db.execute(f"SELECT tenant FROM {table}")}
    db.close()
    return out


def test_a_job_and_its_records_belong_to_one_tenant(tmp_path):
    path = tmp_path / "jobs.db"
    queue = JobQueue(path)
    mine = queue.submit("optimization.knapsack", KNAPSACK, key="order-1", tenant="acme")
    assert queue.submit("optimization.knapsack", KNAPSACK, key="order-1", tenant="acme") == mine
    for other in ("globex", ""):
        with pytest.raises(ValidationError, match="already in use") as refused:
            queue.submit("optimization.knapsack", KNAPSACK, key="order-1", tenant=other)
        assert mine not in str(refused.value)
    queue.run_until_empty()
    assert queue.result(mine, tenant="acme").solution and queue.status(mine, tenant="acme")["state"] == "done"
    for call in (queue.status, queue.result, queue.cancel, queue.requeue):
        with pytest.raises(JobStateError, match="no queued job"):
            call(mine, tenant="globex")
    assert queue.dead_letters(tenant="globex") == []
    for table in OWNED:
        assert tenants(path, table) == {"acme"}, table
    queue.state.close()


def test_local_use_keeps_the_empty_tenant(tmp_path):
    queue = JobQueue(tmp_path / "jobs.db")
    job = queue.submit("optimization.knapsack", KNAPSACK)
    queue.run_until_empty()
    assert queue.result(job).solution and tenants(tmp_path / "jobs.db", "jobs") == {""}
    with pytest.raises(ValidationError):
        queue.submit("optimization.knapsack", KNAPSACK, tenant=7)
    queue.state.close()


def test_a_file_without_the_column_is_migrated_and_keeps_its_jobs(tmp_path):
    path = tmp_path / "jobs.db"
    queue = JobQueue(path)
    job = queue.submit("optimization.knapsack", KNAPSACK)
    queue.run_until_empty()
    queue.state.close()
    db = sqlite3.connect(path)
    for (trigger,) in db.execute("SELECT name FROM sqlite_master WHERE type='trigger'").fetchall():
        db.execute(f"DROP TRIGGER {trigger}")
    for table in OWNED:
        db.execute(f"ALTER TABLE {table} DROP COLUMN tenant")  # the file as the version before wrote it
    db.commit()
    db.close()
    again = JobQueue(path)
    assert again.result(job).solution and again.status(job)["state"] == "done"
    assert all(tenants(path, table) == {""} for table in OWNED)
    again.state.close()


def test_the_service_records_the_tenant_everywhere_and_fills_old_rows(tmp_path):
    key = secrets.token_bytes(32)
    home = tmp_path / "service"
    try:
        with Gateway(home, key) as gate:
            who = gate.sign_in(gate.workspace.add_actor("acme", "ana", ["planner"]))
            gate.count(who)
            id = gate.queue.submit("optimization.knapsack", KNAPSACK, tenant="acme")
            gate.queue.run_until_empty()
            assert gate.queue.status(id, tenant="acme")["state"] == "done"
        path = home / "jobs.db"
        for table in OWNED:
            assert tenants(path, table) <= {"acme"} and tenants(path, table), table
        with sqlite3.connect(path) as db:
            db.execute("INSERT INTO calls VALUES('c1',?,'acme','ana','f','1','p','local','d',0,'t','{}',0,'t1',NULL,1,'done')", (id,))
            for table in OWNED:
                db.execute(f"UPDATE {table} SET tenant=''")
            db.execute("INSERT INTO spans(trace, span, name, start, end, ok, about) VALUES('t1','s','job',0,1,1,?)", (f'{{"job": "{id}"}}',))
        db.close()
        with Gateway(home, key):
            pass
        for table in (*OWNED, "spans"):
            assert tenants(path, table) == {"acme"}, table
    finally:
        REGISTRY._entries.pop("service.call", None)


def test_a_token_never_carries_a_matrix(tmp_path):
    matrix = SparseMatrix.from_entries((4, 4), {(0, 1): 2.5, (3, 3): 1j})
    store = BlobStore(tmp_path / "store")
    text, size = to_token(matrix, store=store)
    assert size["binary_bytes"] == 33 and from_token(text, store=store) == matrix
    with pytest.raises(ValidationError):
        to_token(matrix)
    body = b"M" + encode_smx(matrix)[0]  # a token as the version before made it
    old = "SQ1:" + base45(body + hashlib.sha256(body).digest()[:6])
    with pytest.raises(ValidationError, match="no longer accepted"):
        from_token(old, store=store)
