"""Alpha 39: regions, service levels, backup and restore, release and rollback, and traces for OpenTelemetry."""
import gzip
import base64
import json
import secrets
import shutil
import sqlite3
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from sansqrit.errors import JobStateError, SecurityError, ValidationError
from sansqrit.gateway_a39 import Gateway, Limits
from sansqrit.gateway_server_a39 import McpTools
from sansqrit.operations_a39 import Objective, Releases, Residency, backup, check_backup, drill, otlp, restore, send_spans, service_levels
from sansqrit.registry import REGISTRY
from sansqrit.usage_a39 import Tariff

BAG = {"values": [6, 5], "weights": [3, 2], "capacity": 4}
TARIFF = Tariff("t1", {"job": "0.01", "second": "0"})


@pytest.fixture(autouse=True)
def clean_registry():
    yield
    REGISTRY._entries.pop("service.call", None)  # other tests count the registered functions
    REGISTRY._entries.pop("optimization.test_pack", None)


@pytest.fixture
def key():
    return secrets.token_bytes(32)


# ------------------------------------------------------------------ regions
def test_data_stays_in_its_region(tmp_path, key):
    rules = Residency("eu-west", {"acme": ("eu-west", "eu-north"), "other": ("us-east",)})
    with Gateway(tmp_path / "s", key, residency=rules, workers=0) as g:
        ana, eve, new = (g.sign_in(g.workspace.add_actor(t, "x", ["planner", "auditor"])) for t in ("acme", "other", "unlisted"))
        assert g.submit(ana, "optimization.knapsack", {"inputs": BAG, "options": {"region": "eu-west"}})["region"] == "eu-west"
        for who, options in ((ana, {"region": "eu-north"}), (eve, {}), (eve, {"region": "us-east"}), (new, {})):
            with pytest.raises(SecurityError):
                g.submit(who, "optimization.knapsack", {"inputs": BAG, "options": options})
            with pytest.raises(SecurityError):
                g.plan(who, "optimization.knapsack", {"inputs": BAG, "options": options})
        assert not eve_jobs(g) and "job refused" in json.dumps(eve.audit(), default=str)
        with pytest.raises(SecurityError, match="us-east"):
            backup(g, tmp_path / "b", region="us-east")
        assert backup(g, tmp_path / "b", region="eu-north")["files"] >= 3
    with pytest.raises(ValidationError):
        Residency("eu", {"acme": "eu"})


def eve_jobs(g):
    return g._query("SELECT id FROM calls WHERE tenant='other'")


# ------------------------------------------------------------------ service levels
def _history(g, rows):
    """Jobs with given age in seconds, duration and end, written as the service would have written them."""
    with g.queue.state._write():
        db = g.queue.state._conn
        columns = [r[1] for r in db.execute("PRAGMA table_info(queue)")]
        pattern = dict(zip(columns, db.execute("SELECT * FROM queue LIMIT 1").fetchone()))
        for k, (age, seconds, outcome, code) in enumerate(rows):
            q = {**pattern, "id": f"q_{k:016x}", "key": f"h{k}", "state": outcome, "error_json": json.dumps({"code": code}) if code else None}
            if "seq" in q:
                q["seq"] = 1000 + k
            db.execute(f"INSERT INTO queue({', '.join(q)}) VALUES({', '.join('?' * len(q))})", tuple(q.values()))
            db.execute("INSERT INTO calls VALUES(?,?,'acme','x','f','1','p','local','d',0,'t','{}',?,'t',NULL,?,?)", (f"h{k}", q["id"], NOW - age, NOW - age + seconds, outcome))


NOW = 2_000_000_000.0


def test_levels_count_only_what_the_service_is_responsible_for(tmp_path, key):
    with Gateway(tmp_path / "s", key, workers=0) as g:
        g.submit(g.sign_in(g.workspace.add_actor("acme", "ana", ["planner"])), "optimization.knapsack", {"inputs": BAG})
        old = 86400.0 * 10
        _history(g, [(old + k, 2.0, "done", None) for k in range(90)] + [(old + 200 + k, 50.0, "done", None) for k in range(8)] + [(old + 300, 1.0, "dead", "SQ-601")] * 1 + [(old + 301, 1.0, "dead", "SQ-201")] + [(old + 302 + k, 1.0, "cancelled", None) for k in range(5)])
        r = service_levels(g, Objective(availability=0.98, seconds=10, share=0.9), now=NOW)
        assert (r["jobs"], r["failed_by_service"]) == (100, 1)  # 90 + 8 + the lost one + the one with wrong inputs
        assert r["availability"] == 0.99 and r["available_enough"] and abs(r["budget_used"] - 0.5) < 1e-9 and r["alerts"] == []
        assert abs(r["in_time"] - 91 / 99) < 1e-12 and r["fast_enough"] and r["median_seconds"] == 2.0 and r["p95_seconds"] == 50.0
        assert not service_levels(g, Objective(availability=0.995, seconds=10), now=NOW)["available_enough"]
        assert service_levels(g, Objective(), now=NOW, tenant="nobody")["availability"] is None


def test_an_alert_starts_with_a_failure_and_ends_after_the_repair(tmp_path, key):
    with Gateway(tmp_path / "s", key, workers=0) as g:
        g.submit(g.sign_in(g.workspace.add_actor("acme", "ana", ["planner"])), "optimization.knapsack", {"inputs": BAG})
        # one job a minute for a day; the service fails between 60 and 30 minutes before NOW
        _history(g, [(60.0 * k + 30, 1.0, "dead" if 30 <= k < 60 else "done", "SQ-602" if 30 <= k < 60 else None) for k in range(1440)])
        level = lambda minutes: {a["level"] for a in service_levels(g, Objective(availability=0.99), now=NOW - 60 * minutes)["alerts"]}  # noqa: E731
        assert level(61) == set() and "page" in level(40) and "page" not in level(0)


# ------------------------------------------------------------------ backup
@pytest.fixture
def service(tmp_path, key):
    """Two finished jobs, one that waits, one refund, one budget."""
    with Gateway(tmp_path / "s", key, tariff=TARIFF, workers=0, limits=Limits(seconds=60)) as g:
        g.token = g.workspace.add_actor("acme", "ana", ["planner", "auditor"])
        ana = g.sign_in(g.token)
        g.usage.set_budget("acme", "5")
        g.ids = [g.submit(ana, "optimization.knapsack", {"inputs": {**BAG, "capacity": c}}, key=f"k{c}")["id"] for c in (4, 5, 6)]
        for _ in range(2):
            g._finish(g.queue.work_one()["id"])
        yield g


def test_a_restored_service_goes_on_where_the_backup_was_made(tmp_path, key, service):
    result = service.result(service.sign_in(service.token), service.ids[0])
    made = backup(service, tmp_path / "b")
    assert not list((tmp_path / "b").rglob("service.key")) and made["bytes"] > 0
    report = drill(tmp_path / "b", key)
    assert report["usable"] and report["results"] == 2 and report["stored_files"] >= 2 and report["audit_entries"] >= 6 and report["lost_seconds"] < 120
    service._finish(service.queue.work_one()["id"])  # the third job ends after the backup; this is what gets lost
    restore(tmp_path / "b", tmp_path / "new", key)
    with Gateway(tmp_path / "new", key, tariff=TARIFF, workers=0) as g:
        ana = g.sign_in(service.token)
        assert g.result(ana, service.ids[0]) == result and g.usage.report("acme")["charged"] == 0.02 and g.usage.report("acme")["budget"] == 5
        assert g.job(ana, service.ids[2])["state"] == "waiting" and g.submit(ana, "optimization.knapsack", {"inputs": {**BAG, "capacity": 6}}, key="k6")["id"] == service.ids[2]
        g._finish(g.queue.work_one()["id"])
        assert g.job(ana, service.ids[2])["state"] == "done" and g.usage.report("acme")["charged"] == 0.03 and ana.verify_audit()["intact"]


def test_a_backup_that_cannot_be_trusted_is_refused(tmp_path, key, service):
    backup(service, tmp_path / "b")
    for folder, change in (("missing", lambda f: next((f / "artifacts").rglob("*.gz")).unlink()), ("more", lambda f: (f / "extra.txt").write_text("x")), ("changed", lambda f: (f / "usage.db").write_bytes((f / "usage.db").read_bytes()[:-1] + b"\x01")),
                           ("date", lambda f: (f / "backup.json").write_text(json.dumps({**json.loads((f / "backup.json").read_text()), "at": 9e9}))), ("none", lambda f: (f / "backup.json").unlink()), ("text", lambda f: (f / "backup.json").write_text("[]"))):
        shutil.copytree(tmp_path / "b", tmp_path / folder)
        change(tmp_path / folder)
        with pytest.raises(SecurityError) as info:
            restore(tmp_path / folder, tmp_path / f"new {folder}", key)
        assert info.value.code == "SQ-706" and not (tmp_path / f"new {folder}").exists()
    with pytest.raises(SecurityError):
        check_backup(tmp_path / "b", secrets.token_bytes(32))
    with pytest.raises(ValidationError):
        restore(tmp_path / "b", tmp_path / "s", key)  # never over the damaged service
    with pytest.raises(ValidationError):
        backup(service, tmp_path / "b")


def test_a_drill_finds_what_was_wrong_before_the_backup(tmp_path, key, service):
    """The copy is faithful, but the original was already damaged. Only using the backup shows it."""
    db = sqlite3.connect(tmp_path / "s" / "workspace.db")
    with db:
        db.execute("UPDATE audit SET details='{}' WHERE seq=2")
        db.execute("DELETE FROM audit WHERE seq=4")
    db.close()
    next(p for p in (tmp_path / "s" / "artifacts").rglob("*.gz")).write_bytes(b"damaged")
    backup(service, tmp_path / "b")
    r = drill(tmp_path / "b", key, max_age_hours=0)
    text = " ".join(r["problems"])
    assert not r["usable"] and "breaks at entry 2" in text and "not readable" in text and "hours old" in text


# ------------------------------------------------------------------ releases
MODEL = '''
from sansqrit.contracts import ExecutionMode, FunctionManifest, ParameterSpec, Plan, Result
from sansqrit.registry import REGISTRY, DecisionFunction


def make(version, inputs, answer):
    class F(DecisionFunction):
        manifest = FunctionManifest(name="optimization.test_pack", version=version, title="Test", description="Test", domain="optimization", inputs=inputs)

        def plan(self, inputs, request):
            return Plan(function=self.manifest.name, function_version=version, mode=ExecutionMode.CLASSICAL, solver="test", baseline_solver=None)

        def execute(self, inputs, request, plan):
            return Result(function=self.manifest.name, status="ok", solution={"answer": answer(inputs)}, feasible=True)
    return F()


def register():
    if "optimization.test_pack" not in REGISTRY._entries:
        REGISTRY.register(make("1.0.0", (ParameterSpec("x", "float"),), lambda i: i["x"] * 2))
        REGISTRY.register(make("1.1.0", (ParameterSpec("x", "float"), ParameterSpec("y", "float", required=False)), lambda i: -1))
'''


def test_a_new_version_is_released_and_taken_back(tmp_path, key, monkeypatch):
    """Version 1.1 gives wrong answers. After the rollback the old one answers again, old jobs can be explained, and nothing is forgotten."""
    (tmp_path / "company_models.py").write_text(MODEL, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv("PYTHONPATH", str(tmp_path) + (";" if sys.platform == "win32" else ":") + __import__("os").environ.get("PYTHONPATH", ""))
    releases = Releases(tmp_path / "s" / "releases.db") if (tmp_path / "s").mkdir() is None else None
    with Gateway(tmp_path / "s", key, workers=0, releases=releases, imports=("company_models:register",)) as g:
        ana = g.sign_in(g.workspace.add_actor("acme", "ana", ["planner"]))

        def ask(**inputs):
            id = g.submit(ana, "optimization.test_pack", {"inputs": inputs})["id"]
            g._finish(g.queue.work_one()["id"])
            r = g.result(ana, id)
            return r["version"], r["solution"]["answer"]
        releases.activate("optimization.test_pack", "1.0.0", by="ana", reason="first release", model=b"weights 1")
        assert ask(x=2.0) == ("1.0.0", 4.0)
        with pytest.raises(ValidationError):
            g.plan(ana, "optimization.test_pack", {"inputs": {"x": 2.0, "y": 1.0}})  # not an input of the released version
        shown = lambda: next(set(t["inputSchema"]["properties"]["inputs"]["properties"]) for t in _all(McpTools(g)) if t["name"] == "optimization-test_pack")  # noqa: E731
        assert shown() == {"x"}
        releases.activate("optimization.test_pack", "1.1.0", by="ben", reason="new model", model=b"weights 2")
        assert ask(x=2.0) == ("1.1.0", -1) and shown() == {"x", "y"}
        back = releases.rollback("optimization.test_pack", by="ana", reason="wrong answers")
        assert back["version"] == "1.0.0" and ask(x=2.0) == ("1.0.0", 4.0) and shown() == {"x"}
        assert releases.check("optimization.test_pack", model=b"weights 1")["as_released"] and not releases.check("optimization.test_pack", model=b"weights 2")["as_released"]
        assert [(h["version"], h["actor"], h["undoes"]) for h in releases.history("optimization.test_pack")] == [("1.0.0", "ana", None), ("1.1.0", "ben", None), ("1.0.0", "ana", 2)]
        with pytest.raises(ValidationError, match="no earlier release"):
            releases.rollback("optimization.test_pack", by="ana", reason="once more")
        assert g.functions(ana)["functions"] and {j["version"] for j in g.jobs(ana)["jobs"]} == {"1.0.0", "1.1.0"}


def _all(tools):
    out, cursor = [], "0"
    while cursor:
        r = tools._list({"cursor": cursor})
        out, cursor = out + r["tools"], r.get("nextCursor")
    return out


def test_an_older_function_with_a_newer_solver_is_not_the_old_release(tmp_path, monkeypatch):
    r = Releases(tmp_path / "r.db")
    r.activate("optimization.knapsack", "1.0.0", by="ana", reason="first release")
    assert r.check("optimization.knapsack")["as_released"]
    now = Releases.packages()
    monkeypatch.setattr(Releases, "packages", staticmethod(lambda: {**now, "scipy": "99.0"}))
    c = r.check("optimization.knapsack")
    assert not c["as_released"] and c["packages_changed"] == {"scipy": (now["scipy"], "99.0")}
    for bad in (lambda: r.activate("optimization.knapsack", "9.9.9", by="ana", reason="a new one"), lambda: r.activate("optimization.knapsack", "1.0.0", by="ana", reason="x"), lambda: r.check("optimization.nothing")):
        with pytest.raises(Exception):
            bad()
    assert len(r.history("optimization.knapsack")) == 1


# ------------------------------------------------------------------ OpenTelemetry
def test_traces_reach_a_collector_once(service):
    seen, refuse = [], []

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            seen.append((self.path, self.headers["Content-Type"], json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
            body = json.dumps({"partialSuccess": {"rejectedSpans": "1", "errorMessage": "no\nroom"}} if refuse else {}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
    collector = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=collector.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{collector.server_address[1]}/v1/traces"
        last = send_spans(service, url, batch=3)
        assert len(seen) == 2 and last == service.spans()[-1]["seq"] and send_spans(service, url, after=last) == last and len(seen) == 2
        spans = [s for x in seen for s in x[2]["resourceSpans"][0]["scopeSpans"][0]["spans"]]
        assert len(spans) == 4 and seen[0][:2] == ("/v1/traces", "application/json")
        for s in spans:
            about = {a["key"]: a["value"] for a in s["attributes"]}
            assert "sansqrit.charged" in about and len(about["sansqrit.artifacts"]["arrayValue"]["values"]) >= 1 and int(s["endTimeUnixNano"]) >= int(s["startTimeUnixNano"])
        refuse.append(1)
        with pytest.raises(ValidationError, match="refused 1 spans: no room"):
            send_spans(service, url)
        with pytest.raises(SecurityError):
            send_spans(service, "http://collector.example/v1/traces")
    finally:
        collector.shutdown()
        collector.server_close()


def test_the_official_definition_of_opentelemetry_accepts_the_traces(service):
    json_format = pytest.importorskip("google.protobuf.json_format")
    message = pytest.importorskip("opentelemetry.proto.collector.trace.v1.trace_service_pb2").ExportTraceServiceRequest()
    # the JSON form of OTLP writes ids in hexadecimal; the general JSON form of protobuf expects base64
    import base64
    document = otlp(service.spans(), environment="test")
    for s in document["resourceSpans"][0]["scopeSpans"][0]["spans"]:
        for name, size in (("traceId", 16), ("spanId", 8), ("parentSpanId", 8)):
            if name in s:
                assert len(bytes.fromhex(s[name])) == size
                s[name] = base64.b64encode(bytes.fromhex(s[name])).decode()
    json_format.ParseDict(document, message)  # refuses unknown names and wrong types
    parsed = message.resource_spans[0].scope_spans[0].spans
    assert [s.trace_id.hex() for s in parsed] == [s["trace"] for s in service.spans()] and {a.key for a in message.resource_spans[0].resource.attributes} == {"service.name", "service.version", "deployment.environment.name"}


# ------------------------------------------------------------------ later versions
OLD_KEY = b"only for the pinned test folder!"


def test_a_folder_of_the_first_release_still_opens(tmp_path):
    """data/service_format_1.json.gz (names and contents of files) was made by 2.0.0a39 and is never made again: finished, waiting and refunded jobs of one tenant."""
    for name, content in json.loads(gzip.decompress((Path(__file__).parent / "data" / "service_format_1.json.gz").read_bytes())).items():
        (tmp_path / "old" / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / "old" / name).write_bytes(base64.b64decode(content))
    assert drill(tmp_path / "old", OLD_KEY, max_age_hours=1e9)["usable"]
    restore(tmp_path / "old", tmp_path / "s", OLD_KEY)
    with Gateway(tmp_path / "s", OLD_KEY, tariff=Tariff("t1", {"job": "0.01", "second": "0"}), workers=0) as g:
        boss = g.sign_in(g.workspace.add_actor("acme", "boss", ["admin", "auditor"]))
        done, waiting = (next(j["id"] for j in g.jobs(boss)["jobs"] if j["state"] == s) for s in ("done", "waiting"))
        assert g.result(boss, done)["objective"] == 6 and g.replay(boss, done)["same_result"] and boss.verify_audit()["intact"]
        g._finish(g.queue.work_one()["id"])
        assert g.job(boss, waiting)["state"] == "done" and len(g.jobs(boss)["jobs"]) == 3
        assert g.usage.job("acme", g._query("SELECT call FROM calls WHERE id=?", waiting)[0]["call"])["charged"] == 0.01


def test_a_folder_of_a_newer_format_is_refused_and_the_backup_brings_the_old_one_back(tmp_path, key, service):
    backup(service, tmp_path / "before")
    with service.queue.state._write():  # what an upgrade would do
        service.queue.state._conn.execute("UPDATE service_format SET number = 2")
    with pytest.raises(JobStateError, match="format 2"):
        Gateway(tmp_path / "s", key, tariff=TARIFF, workers=0)
    restore(tmp_path / "before", tmp_path / "again", key)
    with Gateway(tmp_path / "again", key, tariff=TARIFF, workers=0) as g:
        assert g.usage.report("acme")["charged"] == 0.02 and len(g.jobs(g.sign_in(service.token))["jobs"]) == 3
