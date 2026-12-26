"""Tenants, approval before writeback, audit record, retention and clean logs."""
import io
import json
import logging
import sqlite3
import time
from contextlib import closing

import pytest

from sansqrit.errors import JobStateError, SansqritError, SecurityError, ValidationError
from sansqrit.governance_a25 import REVIEW_FIELDS, FileTarget, RedactingFilter, Session, SqliteTarget, Workspace

KEY = bytes(range(32))
PACK = "optimization.knapsack"
INPUTS = {"values": [6, 5, 4], "weights": [3, 2, 2], "capacity": 4}
REVIEW = dict.fromkeys(REVIEW_FIELDS, "checked on held-out data by two people")


class Shop:
    """A workspace with one actor for each role and a target database."""

    def __init__(self, folder, **options):
        self.erp = folder / "erp.db"
        with closing(sqlite3.connect(self.erp)) as db, db:
            db.execute("CREATE TABLE orders(item INTEGER, amount INTEGER)")
        self.target = SqliteTarget(self.erp, "orders", ["item", "amount"])
        self.path = folder / "work.db"
        self.ws = Workspace(self.path, KEY, targets={"erp": self.target, "files": FileTarget(folder / "out")}, **options)
        self.tokens = {f"{t}-{r}": self.ws.add_actor(t, f"{t}-{r}", [r]) for t in ("acme", "blue") for r in ("planner", "reviewer", "operator", "auditor", "admin")}
        for name, token in self.tokens.items():
            setattr(self, name.replace("-", "_"), self.ws.sign_in(token))

    def orders(self):
        with closing(sqlite3.connect(self.erp)) as db:
            return db.execute("SELECT item, amount FROM orders ORDER BY rowid").fetchall()

    def sql(self, text, *args):
        with closing(sqlite3.connect(self.path)) as db, db:
            return db.execute(text, args).fetchall()


@pytest.fixture
def shop(tmp_path):
    return Shop(tmp_path)


def test_nothing_is_written_before_approval_and_retries_write_once(shop):
    run = shop.acme_planner.run(PACK, INPUTS, keep_days=1)
    assert run["objective"] == 9 and run["feasible"]
    change = shop.acme_planner.request_change(run["id"], "erp", [{"item": 1, "amount": 1}, {"item": 2, "amount": 1}])
    with pytest.raises(SecurityError, match="pending, not approved"):
        shop.acme_operator.apply(change)
    assert shop.orders() == []
    [item] = shop.acme_reviewer.inbox()
    assert item["id"] == change and item["content"] == [{"item": 1, "amount": 1}, {"item": 2, "amount": 1}] and item["requested_by"] == "acme-planner" and not item["high_stakes"]
    with pytest.raises(ValidationError, match="reason"):
        shop.acme_reviewer.approve(change, "ok")
    shop.acme_reviewer.approve(change, "amounts match the order list")
    assert shop.orders() == [] and shop.acme_reviewer.inbox() == []
    first = shop.acme_operator.apply(change)
    again = shop.acme_operator.apply(change)
    assert first["written_now"] and not again["written_now"] and first["receipt"] == again["receipt"]
    assert shop.orders() == [(1, 1), (2, 1)] and shop.acme_planner.status(change)["state"] == "done"


def test_rejected_changes_and_own_requests(shop):
    both = shop.ws.sign_in(shop.ws.add_actor("acme", "both", ["planner", "reviewer", "operator"]))
    change = both.request_change(both.run(PACK, INPUTS, keep_days=1)["id"], "erp", [{"item": 1, "amount": 1}])
    assert both.inbox() == []
    with pytest.raises(SecurityError, match="someone else"):
        both.approve(change, "I am sure about this")
    shop.acme_reviewer.reject(change, "wrong item number")
    for call in (lambda: shop.acme_reviewer.approve(change, "changed my mind"), lambda: both.apply(change)):
        with pytest.raises(SansqritError):
            call()
    assert shop.orders() == []


@pytest.mark.parametrize("moment", ["before", "after"])
def test_a_crash_around_the_writeback_does_not_duplicate_rows(shop, moment):
    change = shop.acme_planner.request_change(shop.acme_planner.run(PACK, INPUTS, keep_days=1)["id"], "erp", [{"item": 7, "amount": 3}])
    shop.acme_reviewer.approve(change, "checked by hand")

    class Crash(BaseException):
        pass

    class Failing:
        def write(self, key, rows):
            if moment == "after":
                shop.target.write(key, rows)
            raise Crash

    shop.ws.targets["erp"] = Failing()
    with pytest.raises(Crash):
        shop.acme_operator.apply(change)
    assert shop.acme_operator.status(change)["state"] == "writing" and len(shop.orders()) == (moment == "after")
    with pytest.raises(JobStateError):  # the data is still needed to finish
        shop.acme_admin.delete(shop.sql("SELECT run FROM requests")[0][0])
    restarted = Workspace(shop.path, KEY, targets={"erp": shop.target})
    operator = restarted.sign_in(shop.tokens["acme-operator"])
    operator.apply(change)
    operator.apply(change)
    assert shop.orders() == [(7, 3)]


def test_targets_refuse_other_rows_under_a_used_key(shop, tmp_path):
    for target in (shop.target, FileTarget(tmp_path / "x")):
        receipt = target.write("k", [{"item": 1, "amount": 2}])
        assert target.write("k", [{"item": 1, "amount": 2}]) == receipt
        with pytest.raises(SecurityError):
            target.write("k", [{"item": 1, "amount": 3}])
    assert shop.orders() == [(1, 2)] and len(list((tmp_path / "x").iterdir())) == 1
    with pytest.raises(ValidationError):
        shop.target.write("k2", [{"item": 1}])
    with pytest.raises(ValidationError):
        SqliteTarget("x.db", "orders; DROP TABLE orders", ["a"])


def test_changing_the_file_does_not_replace_an_approval(shop):
    run = shop.acme_planner.run(PACK, INPUTS, keep_days=1)["id"]
    change = shop.acme_planner.request_change(run, "erp", [{"item": 1, "amount": 1}])
    shop.sql("UPDATE requests SET state='approved', reviewer='acme-reviewer' WHERE id=?", change)
    with pytest.raises(SecurityError, match="no approval"):
        shop.acme_operator.apply(change)
    digest = shop.sql("SELECT digest FROM requests WHERE id=?", change)[0][0]
    last = len(shop.acme_auditor.audit())
    shop.sql("INSERT INTO audit VALUES('acme',?,?,'acme-reviewer','change approved',?,?,'0')", last + 1, time.time(), change, json.dumps({"digest": digest}))
    with pytest.raises(SecurityError, match="no approval"):  # an entry without a valid signature does not count
        shop.acme_operator.apply(change)
    shop.sql("DELETE FROM audit WHERE tenant='acme' AND seq=?", last + 1)
    shop.sql("UPDATE requests SET state='pending', reviewer=NULL WHERE id=?", change)
    shop.acme_reviewer.approve(change, "checked by hand")
    shop.sql("UPDATE requests SET payload=? WHERE id=?", '[{"amount":1000,"item":1}]', change)
    with pytest.raises(SecurityError, match="changed after"):
        shop.acme_operator.apply(change)
    assert shop.orders() == []


def test_other_tenants_see_and_reuse_nothing(shop):
    a = shop.acme_planner.run(PACK, INPUTS, keep_days=1)
    file = shop.acme_planner.save_file(a["id"], "report.txt", b"acme only")
    change = shop.acme_planner.request_change(a["id"], "erp", [{"item": 1, "amount": 1}])
    assert shop.acme_planner.run(PACK, INPUTS, keep_days=1)["reused"] is True
    b = shop.blue_planner.run(PACK, INPUTS, keep_days=1)
    assert b["reused"] is False and b["id"] != a["id"]
    assert len(shop.sql("SELECT DISTINCT input_digest FROM runs")) == 2  # equal inputs cannot be recognised across tenants
    for call in (lambda: shop.blue_planner.result(a["id"]), lambda: shop.blue_planner.read_file(file), lambda: shop.blue_planner.explain(a["id"]), lambda: shop.blue_planner.status(change),
                 lambda: shop.blue_reviewer.approve(change, "let me in"), lambda: shop.blue_operator.apply(change), lambda: shop.blue_auditor.replay(a["id"]),
                 lambda: shop.blue_planner.request_change(a["id"], "erp", [{"item": 1, "amount": 1}])):
        with pytest.raises(ValidationError):
            call()
    assert shop.blue_reviewer.inbox() == [] and shop.blue_admin.delete(a["id"])["runs"] == 0
    assert all("acme" not in json.dumps(e) for e in shop.blue_auditor.audit())
    assert shop.acme_planner.read_file(file) == b"acme only"
    rows = [{"name": "Ana", "amount": 3, "phone": "555"}]
    x, report = shop.acme_planner.minimise(rows, keep=["amount"], pseudonymise=["name"])
    y, _ = shop.blue_planner.minimise(rows, keep=["amount"], pseudonymise=["name"])
    assert report["dropped"] == ["phone"] and x[0]["amount"] == 3 and "Ana" not in json.dumps(x)
    assert x != y and x == shop.acme_planner.minimise(rows, keep=["amount"], pseudonymise=["name"])[0]


def test_roles_tokens_and_removed_actors(shop):
    for who, call in ((shop.acme_reviewer, lambda s: s.run(PACK, INPUTS, keep_days=1)), (shop.acme_planner, lambda s: s.inbox()), (shop.acme_planner, lambda s: s.audit()),
                      (shop.acme_operator, lambda s: s.purge()), (shop.acme_auditor, lambda s: s.deactivate("acme-planner"))):
        with pytest.raises(SecurityError, match="role"):
            call(who)
    for wrong in ("", "sqt_guess", None, 5, shop.tokens["acme-admin"] + "x"):
        with pytest.raises(SecurityError):
            shop.ws.sign_in(wrong)
    assert all(t.encode() not in shop.path.read_bytes() for t in shop.tokens.values())
    shop.acme_admin.deactivate("acme-planner")
    with pytest.raises(SecurityError, match="ended"):
        shop.acme_planner.run(PACK, INPUTS, keep_days=1)
    with pytest.raises(SecurityError):
        shop.ws.sign_in(shop.tokens["acme-planner"])
    with pytest.raises(SecurityError):
        Workspace(shop.path, bytes(32)).sign_in(shop.tokens["acme-admin"])
    late = Workspace(shop.path, KEY, session_seconds=0).sign_in(shop.tokens["acme-admin"])
    time.sleep(0.05)
    with pytest.raises(SecurityError, match="ended"):
        late.audit()
    with pytest.raises(ValidationError):
        Workspace(shop.path, b"short")
    with pytest.raises(ValidationError):
        shop.ws.add_actor("acme", "acme-admin", ["admin"])


def test_execution_can_be_reconstructed_and_repeated(shop):
    run = shop.acme_planner.run(PACK, INPUTS, keep_days=1, options={"seed": 3})
    change = shop.acme_planner.request_change(run["id"], "files", [{"item": 1}])
    shop.acme_reviewer.approve(change, "checked by hand")
    shop.acme_operator.apply(change)
    r = shop.acme_auditor.explain(run["id"])
    assert (r["actor"], r["function"], r["outcome"], r["verified"], r["options"]) == ("acme-planner", PACK, "run finished", True, ["seed"])
    assert r["version"] and r["solver"] and r["package"]
    assert [e[:2] for e in r["changes"][0]["events"]] == [("change requested", "acme-planner"), ("change approved", "acme-reviewer"), ("writeback started", "acme-operator"), ("writeback finished", "acme-operator")]
    assert shop.acme_auditor.replay(run["id"]) == {"id": run["id"], "same_inputs": True, "same_result": True}
    shop.sql("UPDATE runs SET inputs=? WHERE id=?", json.dumps({**INPUTS, "capacity": 5}), run["id"])
    assert shop.acme_auditor.replay(run["id"]) == {"id": run["id"], "same_inputs": False, "same_result": False}


def test_changes_to_the_audit_record_are_noticed(shop):
    shop.acme_planner.run(PACK, INPUTS, keep_days=1)
    good = shop.acme_auditor.verify_audit()
    assert good["intact"] and shop.acme_auditor.verify_audit(head=good["head"])["contains_head"]
    count = len(shop.acme_auditor.audit())
    for attack, args in (("UPDATE audit SET actor='someone' WHERE tenant='acme' AND seq=6", ()), ("DELETE FROM audit WHERE tenant='acme' AND seq=6", ()),
                         ("DELETE FROM audit WHERE tenant='acme' AND seq=?", (count,))):
        saved = shop.sql("SELECT * FROM audit WHERE tenant='acme'")
        shop.sql(attack, *args)
        r = shop.acme_auditor.verify_audit(head=good["head"])
        assert not r["intact"] and (args or r["first_wrong_entry"] == 6)
        shop.sql("DELETE FROM audit WHERE tenant='acme'")
        with closing(sqlite3.connect(shop.path)) as db, db:
            db.executemany("INSERT INTO audit VALUES(?,?,?,?,?,?,?,?)", saved)
        assert shop.acme_auditor.verify_audit(head=good["head"])["intact"]


def test_high_stakes_functions_need_a_documented_review(tmp_path):
    shop = Shop(tmp_path, high_stakes=("optimization.",))
    run = shop.acme_planner.run(PACK, INPUTS, keep_days=1)
    change = shop.acme_planner.request_change(run["id"], "erp", [{"item": 1, "amount": 1}])
    [item] = shop.acme_reviewer.inbox()
    assert item["high_stakes"] and item["released"] is False
    shop.acme_reviewer.approve(change, "checked by hand")
    with pytest.raises(SecurityError, match="no approved review"):
        shop.acme_operator.apply(change)
    assert shop.orders() == [] and shop.acme_auditor.audit()[-1]["event"] == "change blocked"
    for thin in ({}, {**REVIEW, "limits": "none"}, {**REVIEW, "extra": "five words are in here"}):
        with pytest.raises(ValidationError):
            shop.acme_planner.request_release(PACK, thin)
    release = shop.acme_planner.request_release(PACK, REVIEW)
    with pytest.raises(SecurityError):
        shop.acme_operator.apply(change)
    shop.sql("UPDATE requests SET state='approved', reviewer='acme-reviewer' WHERE id=?", release)
    with pytest.raises(SecurityError, match="no approved review"):  # set in the file, not by a reviewer
        shop.acme_operator.apply(change)
    shop.sql("UPDATE requests SET state='pending', reviewer=NULL WHERE id=?", release)
    shop.acme_reviewer.approve(release, "review is complete")
    shop.sql("UPDATE requests SET expires=? WHERE id=?", time.time() - 1, release)
    shop.acme_operator.apply(change)
    assert shop.orders() == [(1, 1)]


def test_expired_data_and_everything_made_from_it_are_gone(shop):
    secret = {"values": [6, 5, 731846291], "weights": [3, 2, 2], "capacity": 4}
    old = shop.acme_planner.run(PACK, secret, keep_days=1)
    file = shop.acme_planner.save_file(old["id"], "report.txt", b"content 731846291")
    change = shop.acme_planner.request_change(old["id"], "erp", [{"item": 731846291, "amount": 1}])
    kept = shop.acme_planner.run(PACK, INPUTS, keep_days=9)
    other = shop.blue_planner.run(PACK, INPUTS, keep_days=1)
    assert b"731846291" in shop.path.read_bytes()
    stored = [p for p in shop.ws.files.rglob("*") if p.is_file()]
    assert len(stored) == 1
    shop.sql("UPDATE runs SET expires=? WHERE id=?", time.time() - 1, old["id"])
    for call in (lambda: shop.acme_planner.result(old["id"]), lambda: shop.acme_planner.read_file(file), lambda: shop.acme_planner.request_change(old["id"], "erp", [{"item": 1, "amount": 1}])):
        with pytest.raises(ValidationError):  # refused as soon as the date has passed, also before the purge
            call()
    again = shop.acme_planner.run(PACK, secret, keep_days=1)
    assert again["reused"] is False
    assert shop.acme_admin.purge() == {"runs": 1, "files": 1, "requests": 1}
    assert shop.acme_admin.delete(again["id"])["runs"] == 1
    assert not stored[0].exists() and b"731846291" not in shop.path.read_bytes()
    assert not any(p.name.endswith(("-wal", "-journal")) for p in shop.path.parent.iterdir())
    with pytest.raises(ValidationError):
        shop.acme_planner.status(change)
    assert shop.acme_planner.result(kept["id"])["objective"] == 9 and shop.blue_planner.result(other["id"])["objective"] == 9
    r = shop.acme_auditor.explain(old["id"])  # the record of what happened stays, without data
    assert r["outcome"] == "run finished" and r["events"][-1][0] == "run deleted" and shop.acme_auditor.verify_audit()["intact"]


def test_no_restricted_values_reach_logs_or_the_audit_record(shop):
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(logging.Formatter("%(levelname)s %(message)s"))
    handler.addFilter(RedactingFilter(["salary", "diagnosis"]))
    log = logging.getLogger("test.a25")
    log.setLevel(logging.DEBUG)
    log.propagate = False
    log.addHandler(handler)
    token, web = shop.tokens["acme-admin"], ".".join(("eyJhbGciOiJIUzI1NiJ9", "eyJzdWIiOiIxIn0", "abcDEF123"))
    try:
        log.info("loaded salary=%s for %s", 987654321, {"diagnosis": "flu-x", "city": "Pune"})
        log.info("body %s", json.dumps({"salary": [987654321, 987654322], "password": "hunter-2", "city": "Pune"}))
        log.info("salary: '987654321, or more' city=Pune")
        log.warning("Authorization: Bearer abcdefgh12345678 and %s and %s", token, web)
        log.info("%(diagnosis)s in %(city)s", {"diagnosis": "flu-x", "city": "Pune"})
        log.info("wrong %d", "salary=987654321")
        try:
            raise ValueError("salary=987654321 is too high")
        except ValueError:
            log.exception("failed")
    finally:
        log.removeHandler(handler)
    text = stream.getvalue()
    for bad in ("987654321", "987654322", "flu-x", "hunter-2", "abcdefgh12345678", token, web):
        assert bad not in text, bad
    assert text.count("Pune") == 4 and "ValueError [details removed]" in text
    with pytest.raises(SansqritError):
        shop.acme_planner.run(PACK, {"values": [987654321], "weights": [987654322, 1], "capacity": 1}, keep_days=1)
    shop.acme_planner.run(PACK, {"values": [987654321], "weights": [1], "capacity": 1}, keep_days=1)
    record = json.dumps(shop.acme_auditor.audit())  # nine digits: shorter numbers turn up in hashes by chance
    assert "987654321" not in record and "987654322" not in record and "run failed" in record


def test_wrong_requests(shop):
    run = shop.acme_planner.run(PACK, INPUTS, keep_days=1)["id"]
    planner = shop.acme_planner
    for call in (lambda: planner.run(PACK, INPUTS, keep_days=0), lambda: planner.run(PACK, {"values": [float("nan")]}, keep_days=1), lambda: planner.request_change(run, "nowhere", [{"a": 1}]),
                 lambda: planner.request_change(run, "erp", []), lambda: planner.request_change(run, "erp", [{"item": 1, "amount": 1}], days=0), lambda: planner.save_file(run, "a/b", b""),
                 lambda: shop.acme_operator.apply("missing"), lambda: planner.minimise([{"a": 1}], keep=["b"]), lambda: shop.ws.add_actor("acme", "x", ["king"])):
        with pytest.raises(ValidationError):
            call()
    assert isinstance(planner, Session) and planner.tenant == "acme" and planner.actor == "acme-planner"
