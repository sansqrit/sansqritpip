"""Alpha 39: one contract for REST, OpenAPI and MCP, and the service behind them without its network part."""
import gzip
import json
import logging
import secrets
import sqlite3
import time
from contextlib import closing
from pathlib import Path

import pytest

import sansqrit as sq
from sansqrit import gateway_a39
from sansqrit.admission_a39 import Planner
from sansqrit.contract_a39 import CONTRACT_VERSION, FILE_INPUTS, OPTIONS, breaking_changes, check, decode_inputs, encode_inputs, fingerprint, input_schema, inputs_schema, mcp_tools, openapi, tool_name
from sansqrit.errors import BudgetExceededError, JobStateError, ResourceLimitExceeded, SecurityError, UnknownFunctionError, ValidationError
from sansqrit.gateway_a39 import Gateway, Limits, TooManyRequests, offered
from sansqrit.identity_a39 import Identity
from sansqrit.registry import REGISTRY
from sansqrit.usage_a39 import Tariff

BAG = {"values": [6, 5], "weights": [3, 2], "capacity": 4}
TARIFF = Tariff("t1", {"job": "0.01", "second": "0.01"})
PINNED = Path(__file__).parent / "data" / "contract_1_0.json.gz"


@pytest.fixture(scope="module", autouse=True)
def clean_registry():
    yield
    REGISTRY._entries.pop("service.call", None)  # other tests count the registered functions


@pytest.fixture(scope="module")
def document():
    return openapi()


# ------------------------------------------------------------------ the contract
def test_every_function_is_offered_with_the_same_schema_in_all_three_places(document):
    tools = {t["name"]: t for t in mcp_tools()}
    assert len(tools) == len(offered()) + 3 == 116
    for name in offered():
        m = sq.describe(name)
        rest = document["components"]["schemas"][f"{name}.request"]
        assert rest == tools[tool_name(name)]["inputSchema"] and rest["properties"]["inputs"] == inputs_schema(m)
        files = {i["name"] for i in m["inputs"] if i["name"] in FILE_INPUTS or i["type"] == "path | dict"}
        assert set(rest["properties"]["inputs"]["properties"]) == {i["name"] for i in m["inputs"]} - files
        assert {f"/v1/functions/{name}/plan", f"/v1/functions/{name}/jobs"} <= set(document["paths"])
    letters = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-")
    assert all(letters >= set(t) and len(t) <= 64 for t in tools)


def test_the_openapi_document_is_valid(document):
    pytest.importorskip("openapi_spec_validator").validate(document)
    jsonschema = pytest.importorskip("jsonschema")
    for t in mcp_tools():
        jsonschema.Draft202012Validator.check_schema(t["inputSchema"])


def test_programs_written_for_contract_1_0_still_work(document):
    """The file holds the document as it was published first. It is never made again for version 1."""
    old = json.loads(gzip.decompress(PINNED.read_bytes()))
    assert old["info"]["version"] == "1.0" and CONTRACT_VERSION.startswith("1.") and breaking_changes(old, document) == []


def _change(document, path, value=None):
    d = json.loads(json.dumps(document))
    *way, last = path
    at = d
    for p in way:
        at = at[p]
    if value is None:
        del at[last]
    else:
        at[last] = value
    return d


def test_breaking_changes_are_found_and_harmless_ones_are_not(document):
    request, inputs = ["components", "schemas", "optimization.knapsack.request"], ["properties", "inputs", "properties"]
    job, options = ["components", "schemas", "Job"], ["properties", "options", "properties"]
    run = "/v1/functions/optimization.knapsack/jobs"
    broken = {
        "is gone": _change(document, ["paths", run]),
        "not taken": _change(document, [*request, *inputs, "capacity"]),
        "options is now required": _change(document, [*request, "required"], ["inputs", "options"]),
        "takes string": _change(document, [*request, *inputs, "values"], {"type": "string"}),
        "fewer values": _change(document, [*request, *options, "mode", "enum"], ["auto"]),
        "stricter": _change(document, [*request, *options, "time_limit", "maximum"], 60),
        "may be missing": _change(document, [*job, "required"], ["id"]),
        "new values": _change(document, [*job, "properties", "state", "enum"], ["waiting", "running", "done", "failed", "cancelled", "lost"]),
        "gives string": _change(document, [*job, "properties", "attempts"], {"type": "string"}),
        "now needs a token": _change(document, ["paths", "/v1/health", "get", "security"], [{"token": []}]),
        "no longer answers 202": _change(document, ["paths", run, "post", "responses", "202"]),
        "needs the new parameter": _change(document, ["paths", run, "post", "parameters"], [{"name": "X", "in": "header", "required": True, "schema": {"type": "string"}}])}
    for word, d in broken.items():
        assert any(word in x for x in breaking_changes(document, d)), word
    more = _change(document, [*request, *inputs, "colour"], {"type": "string"})
    more["components"]["schemas"]["Job"]["properties"]["place"] = {"type": "integer"}
    more["paths"]["/v1/new"] = more["paths"]["/v1/usage"]
    assert breaking_changes(document, more) == [] and breaking_changes(document, document) == [] and fingerprint(more) != fingerprint(document)


def test_tables_with_several_keys_go_to_json_and_back():
    sent = json.loads(json.dumps(encode_inputs({"staff": {("mon", "early"): 2, ("mon", "late"): 1}, "days": ["mon"], "plain": {"a": 1}})))
    assert sent == {"staff": [["mon", "early", 2], ["mon", "late", 1]], "days": ["mon"], "plain": {"a": 1}}
    checked = 0
    for name in offered():
        m = sq.describe(name)
        for i in m["inputs"]:
            input_schema(i["type"])  # every type that a manifest uses has a JSON form
            if i["type"].startswith("dict[(") and all(not k["required"] or k["name"] == i["name"] for k in m["inputs"]):
                assert decode_inputs(name, {i["name"]: [["a", "b", 2]]})[i["name"]] == {("a", "b"): 2}
                with pytest.raises(ValidationError, match="twice"):
                    decode_inputs(name, {i["name"]: [["a", "b", 2], ["a", "b", 3]]})
                checked += 1
    with pytest.raises(ValidationError):
        input_schema("a thing")


@pytest.mark.parametrize("inputs, word", [
    ({"values": [1], "weights": [1]}, "capacity"), ({**BAG, "colour": 1}, "colour"), ({**BAG, "values": "x"}, "inputs.values"), ({**BAG, "values": [1, "x"]}, r"inputs.values\[1\]"),
    ({**BAG, "capacity": True}, "capacity"), ({**BAG, "data": "C:/secret.xlsx"}, "data"), ([], "inputs"), ({**BAG, "capacity": float("inf")}, "finite")])
def test_wrong_inputs_are_named(inputs, word):
    with pytest.raises(ValidationError, match=word):
        decode_inputs("optimization.knapsack", inputs)


def test_too_much_input_is_refused():
    deep = 1
    for _ in range(12):
        deep = [deep]
    for bad in ({**BAG, "values": [1] * 200_001}, {**BAG, "values": deep}, {**BAG, "values": ["x" * (1 << 20)]}):
        with pytest.raises(ResourceLimitExceeded):
            decode_inputs("optimization.knapsack", bad)
    for value, schema in (("a\n", {"type": "string", "pattern": "^a$"}), ("ab", {"type": "string", "maxLength": 1}), ([1], {"type": "array", "minItems": 2}), (0, {"type": "number", "exclusiveMinimum": 0}), ("x", OPTIONS["properties"]["mode"])):
        with pytest.raises(ValidationError):
            check(value, schema)


# ------------------------------------------------------------------ the service
@pytest.fixture(scope="module")
def key():
    return secrets.token_bytes(32)


@pytest.fixture(scope="module")
def gate(tmp_path_factory, key):
    people = (("acme", "ana", ["planner"]), ("acme", "ben", ["planner"]), ("acme", "adam", ["admin"]), ("acme", "audrey", ["auditor"]), ("other", "eve", ["planner", "admin"]), ("acme", "rob", ["reviewer"]))
    with Gateway(tmp_path_factory.mktemp("service"), key, tariff=TARIFF, limits=Limits(seconds=30, waiting=5)) as g:
        g.people = {n: g.workspace.add_actor(t, n, r) for t, n, r in people}
        yield g


def who(gate, name):
    return gate.sign_in(gate.people[name])


def test_a_job_gives_the_same_answer_as_the_library(gate):
    ana = who(gate, "ana")
    plan = gate.plan(ana, "optimization.knapsack", {"inputs": BAG})
    job = gate.wait(ana, gate.submit(ana, "optimization.knapsack", {"inputs": BAG}, key="k1")["id"], 60)
    assert job["state"] == "done" and 0.01 <= job["charged"] <= plan["quote"]["price"] == job["quote"]["price"] == 0.31
    here, there = sq.run("optimization.knapsack", **BAG), gate.result(ana, job["id"])
    assert there["objective"] == here.objective and there["feasible"] and there["passport"]
    again = gate.submit(ana, "optimization.knapsack", {"inputs": BAG}, key="k1")
    assert again["id"] == job["id"] and again["charged"] == job["charged"]
    with pytest.raises(JobStateError, match="another request"):
        gate.submit(ana, "optimization.knapsack", {"inputs": {**BAG, "capacity": 5}}, key="k1")
    assert gate.submit(who(gate, "ben"), "optimization.knapsack", {"inputs": BAG}, key="k1")["id"] != job["id"]  # keys belong to a person


def test_nobody_sees_the_jobs_of_others(gate):
    ana = who(gate, "ana")
    gate.wait(ana, gate.submit(ana, "optimization.knapsack", {"inputs": BAG})["id"], 60)
    id = gate.submit(ana, "optimization.knapsack", {"inputs": BAG})["id"]
    for name in ("ben", "eve", "rob"):
        for call in (gate.job, gate.result, gate.cancel):
            with pytest.raises(KeyError):
                call(who(gate, name), id)
        assert id not in {j["id"] for j in gate.jobs(who(gate, name))["jobs"]}
        with pytest.raises(ValidationError):
            gate.jobs(who(gate, name), after=id)
    for name in ("adam", "audrey"):
        assert gate.job(who(gate, name), id)["id"] == id and id in {j["id"] for j in gate.jobs(who(gate, name))["jobs"]}
    gate.wait(ana, id, 60)
    page = gate.jobs(ana, limit=1)
    assert page["next"] == page["jobs"][0]["id"] and gate.jobs(ana, after=page["next"], limit=1)["jobs"][0]["id"] != page["next"]


def test_roles_and_scopes(gate):
    with pytest.raises(SecurityError):
        gate.submit(who(gate, "audrey"), "optimization.knapsack", {"inputs": BAG})
    with pytest.raises(SecurityError):
        gate.usage_report(who(gate, "rob"))
    gate.people["sam"] = gate.workspace.add_actor("acme", "sam", ["planner"])
    with pytest.raises(SecurityError):
        gate.set_scope(who(gate, "ana"), "sam", functions=("*",))
    with pytest.raises(ValidationError):
        gate.set_scope(who(gate, "eve"), "sam")  # an administrator of another organisation
    gate.set_scope(who(gate, "adam"), "sam", functions=("optimization.*",), projects=("north",))
    body = lambda project: {"inputs": BAG, "options": {"project": project}}  # noqa: E731
    assert gate.plan(who(gate, "sam"), "optimization.knapsack", body("north"))["quote"]["price"] == 0.31
    with pytest.raises(SecurityError, match="do not cover"):
        gate.plan(who(gate, "sam"), "optimization.knapsack", body("south"))
    gate.set_scope(who(gate, "adam"), "sam", functions=("logistics.*",), projects=("north",))
    with pytest.raises(SecurityError, match="do not cover"):
        gate.submit(who(gate, "sam"), "optimization.knapsack", body("north"))


@pytest.mark.parametrize("body, kind", [
    ({"inputs": BAG, "options": {"mode": "hardware"}}, ValidationError), ({"inputs": BAG, "options": {"time_limit": 0}}, ValidationError), ({"inputs": BAG, "options": {"colour": 1}}, ValidationError),
    ({"inputs": BAG, "extra": 1}, ValidationError), ({}, ValidationError), ([], ValidationError), ({"inputs": BAG, "options": {"region": "moon"}}, ValidationError),
    ({"inputs": BAG, "options": {"max_price": 0.05}}, BudgetExceededError), ({"inputs": {**BAG, "values": [1] * 200_001}}, ResourceLimitExceeded)])
def test_what_does_not_fit_is_refused_before_it_costs_anything(gate, body, kind):
    ana = who(gate, "ana")
    count = lambda: gate._query("SELECT COUNT(*) AS n FROM calls")[0]["n"]  # noqa: E731
    before = count()
    with pytest.raises(kind):
        gate.submit(ana, "optimization.knapsack", body)
    assert count() == before and not [j for _, j in gate.usage.open_jobs() if not gate._query("SELECT 1 AS x FROM calls WHERE call=?", j)]


@pytest.mark.parametrize("name", ["optimization.nothing", "service.call", "optimization.knapsack@1.0.0", "../x", "x" * 5000])
def test_unknown_and_internal_functions_are_not_run(gate, name):
    with pytest.raises(UnknownFunctionError):
        gate.submit(who(gate, "ana"), name, {"inputs": BAG})


def test_budget_queue_and_size_limits(tmp_path, key):
    big = {"inputs": {"values": list(range(1, 60)), "weights": list(range(1, 60)), "capacity": 100}}
    with Gateway(tmp_path / "s", key, tariff=TARIFF, limits=Limits(seconds=10, waiting=2, variables=50), workers=0) as g:
        ana = g.sign_in(g.workspace.add_actor("acme", "ana", ["planner"]))
        with pytest.raises(ResourceLimitExceeded, match="59 variables"):
            g.submit(ana, "optimization.knapsack", big)
        g.usage.set_budget("acme", "0.15")
        first = g.submit(ana, "optimization.knapsack", {"inputs": BAG})
        with pytest.raises(BudgetExceededError):
            g.submit(ana, "optimization.knapsack", {"inputs": BAG})
        g.usage.set_budget("acme", "10")
        g.submit(ana, "optimization.knapsack", {"inputs": BAG})
        with pytest.raises(TooManyRequests) as info:
            g.submit(ana, "optimization.knapsack", {"inputs": BAG})
        assert info.value.details["retry_after"] > 0
        assert g.cancel(ana, first["id"])["state"] == "cancelled" and g.job(ana, first["id"])["charged"] == 0  # it never ran
        assert g.usage.report("acme")["reserved"] == 0.11


def test_the_rate_limit_lets_a_steady_caller_through(tmp_path, key, monkeypatch):
    clock = [100.0]
    with Gateway(tmp_path / "s", key, limits=Limits(per_minute=60), workers=0) as g:
        ana, ben = (g.sign_in(g.workspace.add_actor("acme", n, ["planner"])) for n in ("ana", "ben"))
        monkeypatch.setattr(gateway_a39.time, "monotonic", lambda: clock[0])
        for _ in range(60):
            g.count(ana)
        with pytest.raises(TooManyRequests):
            g.count(ana)
        g.count(ben)
        for _ in range(100):
            clock[0] += 1.0
            g.count(ana)


def test_records_after_a_crash_between_two_steps(tmp_path, key):
    """The process ends after the money is held and before the job is stored, and after a job is done and before its bill."""
    home = tmp_path / "s"
    with Gateway(home, key, tariff=TARIFF, workers=0) as g:
        token = g.workspace.add_actor("acme", "ana", ["planner"])
        ana = g.sign_in(token)
        g.usage.reserve("acme", "c_" + "0" * 40, "1")
        g.usage.reserve("acme", "a hybrid run", "2")  # of another program that uses the same book
        id = g.submit(ana, "optimization.knapsack", {"inputs": BAG})["id"]
        assert g.queue.work_one()["state"] == "done"  # without the step that writes the bill
        db = g.usage._db()
        with db:
            db.execute("UPDATE entries SET at = at - 1000")
        db.close()
    with Gateway(home, key, tariff=TARIFF, workers=0) as g:
        r = g.usage.report("acme")
        assert r["reserved"] == 2 and g.job(g.sign_in(token), id)["charged"] > 0
        assert len(g.spans()) == 2
        g._finish(id)
        assert len(g.spans()) == 2 and g.usage.report("acme")["charged"] == r["charged"]  # once is enough


def test_every_trace_and_log_line_has_cost_and_artifacts(gate, caplog):
    ana, trace = who(gate, "ana"), "ab" * 16
    with caplog.at_level(logging.INFO, "sansqrit.service"):
        id = gate.submit(ana, "optimization.knapsack", {"inputs": BAG, "options": {"project": "p1"}}, trace=f"00-{trace}-{'cd' * 8}-01")["id"]
        job = gate.wait(ana, id, 60)
        for _ in range(100):
            if (spans := gate.spans(trace=trace)) and any(id in r.message for r in caplog.records):
                break
            time.sleep(0.05)
    root, attempt = spans
    assert root["parent"] == "cd" * 8 and attempt["parent"] == root["span"] and root["start"] <= attempt["start"] <= attempt["end"] <= root["end"]
    line = json.loads(next(r.message for r in caplog.records if id in r.message))
    for x in (root["about"], attempt["about"], line):
        assert x["charged"] == job["charged"] and x["artifacts"]
        assert all(gate.queue.artifacts.get_bytes(a) for a in x["artifacts"])
    assert line["trace"] == trace and line["project"] == "p1" and line["tenant"] == "acme"


def test_the_audit_record_covers_jobs_and_refusals_without_inputs(gate):
    ana = who(gate, "ana")
    gate.wait(ana, gate.submit(ana, "optimization.knapsack", {"inputs": BAG})["id"], 60)
    with pytest.raises(ValidationError):
        gate.submit(ana, "optimization.knapsack", {"inputs": {"values": [987654321]}})
    audrey = who(gate, "audrey")
    assert audrey.verify_audit()["intact"]
    text = json.dumps(audrey.audit(), default=str)
    assert all(w in text for w in ("job accepted", "job ended", "job refused")) and "987654321" not in text


def test_a_job_can_be_replayed_from_the_audit_record(gate):
    ana, audrey = who(gate, "ana"), who(gate, "audrey")
    id = gate.submit(ana, "optimization.knapsack", {"inputs": BAG, "options": {"seed": 3}})["id"]
    assert gate.wait(ana, id, 60)["state"] == "done"
    for _ in range(100):
        if any(e["event"] == "job ended" and e["subject"] == id for e in audrey.audit()):
            break
        time.sleep(0.05)
    assert gate.replay(audrey, id) == {"id": id, "version": "1.0.0", "same_request": True, "same_result": True}
    with pytest.raises(SecurityError):
        gate.replay(ana, id)
    with pytest.raises(KeyError):
        gate.replay(who(gate, "eve"), id)
    with gate.queue.state._write():  # somebody changes the stored request afterwards
        gate.queue.state._conn.execute("UPDATE queue SET request_json = replace(request_json, '\"capacity\": 4', '\"capacity\": 1') WHERE id = ?", (id,))
    assert gate.replay(audrey, id) == {"id": id, "version": "1.0.0", "same_request": False, "same_result": False}
    assert [e["details"]["same_result"] for e in audrey.audit() if e["event"] == "job replayed"] == [True, False] and audrey.verify_audit()["intact"]


def test_health_says_when_the_storage_or_a_worker_is_gone(tmp_path, key):
    g = Gateway(tmp_path / "s", key, workers=1)
    assert g.health()["status"] == "ready"
    g._stop.set()
    assert g.health()["status"] == "ready"  # the answer is kept for a second, because everybody may ask
    g._health = None
    assert g.health()["checks"]["workers"] is False
    g.close()
    g._health = None
    assert g.health()["checks"]["storage"] is False
    with pytest.raises(ValidationError):
        Gateway(tmp_path / "t", key, tariff=Tariff("x", {"job": 1}))
    with pytest.raises(ValidationError):
        Limits(seconds=0)


# ------------------------------------------------------------------ what a review of the service found
def test_every_function_gives_in_the_service_what_it_gives_in_python(tmp_path, key):
    """All 113 functions, with the options that the service adds. The jobs run in this process to save the start of 113 others."""
    examples = json.loads((Path(__file__).parent / "data" / "function_examples.json").read_text(encoding="utf-8"))
    assert sorted(examples) == sorted(offered())
    wrong, skipped = {}, 0
    with Gateway(tmp_path / "s", key, limits=Limits(per_minute=10_000, waiting=1000), workers=0) as g:
        ana = g.sign_in(g.workspace.add_actor("acme", "ana", ["planner"]))
        for name, x in examples.items():
            options = {"seed": 1, **x["options"]}
            try:
                here = sq.run(name, **decode_inputs(name, x["inputs"]), **options)
            except Exception as exc:
                assert name == "security.pqc_interoperability", (name, exc)  # needs OpenSSL with ML-KEM
                skipped += 1
                continue
            try:
                job = g.submit(ana, name, {"inputs": x["inputs"], "options": options})["id"]
                there = REGISTRY.run("service.call", **json.loads(g.queue._row(job)["request_json"])["inputs"])
                if name in ("security.pqc_interoperability",):
                    continue  # makes new keys every time
                if here.objective is None and there.objective is None or abs(here.objective - there.objective) <= 1e-6 * max(1, abs(here.objective)):
                    continue
                wrong[name] = (here.objective, there.objective)
            except Exception as exc:
                wrong[name] = f"{type(exc).__name__}: {exc}"
    assert wrong == {} and skipped <= 1


def test_a_small_request_for_a_huge_plan_does_not_harm_the_service(tmp_path, key):
    huge = [("health.staff_rostering", {"staff": ["A", "B", "C"], "shifts": ["day"], "demand": 1, "days": 1_000_000_000}),
            ("logistics.vehicle_routing", {"locations": [[k % 173, k % 311] for k in range(20_000)], "vehicles": 3}),
            ("logistics.vehicle_routing", {"locations": [[0, 0], [1, 1]], "vehicles": 1_000_000_000})]
    with Gateway(tmp_path / "s", key, workers=0) as g:
        g._planner.close()
        g._planner = Planner(seconds=3.0, memory_bytes=300 << 20)
        ana, ben = (g.sign_in(g.workspace.add_actor("acme", n, ["planner"])) for n in ("ana", "ben"))
        assert g.plan(ben, "optimization.knapsack", {"inputs": BAG})["resources"]["variables"] == 2
        for k, (name, inputs) in enumerate(huge):
            start, one = time.monotonic(), g.sign_in(g.workspace.add_actor("acme", f"p{k}", ["planner"]))
            with pytest.raises(ResourceLimitExceeded) as info:
                g.plan(one, name, {"inputs": inputs})
            assert not isinstance(info.value, TooManyRequests)
            assert time.monotonic() - start < 60
            assert g.plan(ben, "optimization.knapsack", {"inputs": BAG})["resources"]["variables"] == 2  # the others go on
        with pytest.raises(ValidationError, match="too large"):
            g.plan(ana, "optimization.knapsack", {"inputs": {**BAG, "capacity": 10 ** 400}})


def test_two_requests_with_one_key_at_the_same_moment(tmp_path, key, monkeypatch):
    """The second one arrives between two steps of the first. Before, it freed the held amount and the job was free."""
    with Gateway(tmp_path / "s", key, tariff=TARIFF, workers=0) as g:
        ana, store, seen = g.sign_in(g.workspace.add_actor("acme", "ana", ["planner"])), g.queue.submit, []

        def between(*a, **k):
            id = store(*a, **k)
            if not seen:
                seen.append(id)
                with pytest.raises(JobStateError, match="another request"):
                    g.submit(ana, "optimization.knapsack", {"inputs": {**BAG, "capacity": 5}}, key="r")
                assert g.submit(ana, "optimization.knapsack", {"inputs": BAG}, key="r")["id"] == id
            return id
        monkeypatch.setattr(g.queue, "submit", between)
        job = g.submit(ana, "optimization.knapsack", {"inputs": BAG}, key="r")
        assert job["id"] == seen[0] and g.usage.report("acme")["reserved"] == job["quote"]["price"] > 0
        # the storage fails for a repetition while the first one is on its way
        broken = lambda *a, **k: (_ for _ in ()).throw(OSError("disk"))  # noqa: E731
        monkeypatch.setattr(g.queue, "submit", broken)
        with pytest.raises(OSError):
            g.submit(ana, "optimization.knapsack", {"inputs": BAG}, key="s")
        monkeypatch.setattr(g.queue, "submit", store)
        second = g.submit(ana, "optimization.knapsack", {"inputs": BAG}, key="s")
        for id in (job["id"], second["id"]):
            g.queue.work_one()
            assert g.job(ana, id)["charged"] > 0


def test_a_repeated_key_finds_its_job_after_prices_and_limits_changed(tmp_path, key):
    body, home = {"inputs": BAG, "options": {"max_price": 0.5}}, tmp_path / "s"
    with Gateway(home, key, tariff=TARIFF, workers=0) as g:
        token = g.workspace.add_actor("acme", "ana", ["planner"])
        id = g.submit(g.sign_in(token), "optimization.knapsack", {**body, "options": {"max_price": 1.5}}, key="k")["id"]
    with Gateway(home, key, tariff=Tariff("t2", {"job": "5", "second": "5"}), limits=Limits(waiting=1), workers=0) as g:
        ana = g.sign_in(token)
        assert g.submit(ana, "optimization.knapsack", {**body, "options": {"max_price": 1.5}}, key="k")["id"] == id
        with pytest.raises(BudgetExceededError):
            g.submit(ana, "optimization.knapsack", {**body, "options": {"max_price": 1.5}}, key="new")


def test_a_job_keeps_the_prices_of_its_order(tmp_path, key):
    home = tmp_path / "s"
    with Gateway(home, key, tariff=TARIFF, workers=0) as g:
        token = g.workspace.add_actor("acme", "ana", ["planner"])
        first = g.submit(g.sign_in(token), "optimization.knapsack", {"inputs": BAG})
        g.queue.work_one()  # ended, but the bill is not written yet
    with Gateway(home, key, workers=0) as g:  # an administrative command without prices
        assert g.usage.tariff == TARIFF and 0.01 < g.job(g.sign_in(token), first["id"])["charged"] < first["quote"]["price"]
        second = g.submit(g.sign_in(token), "optimization.knapsack", {"inputs": BAG})
        g.queue.work_one()
    with Gateway(home, key, tariff=Tariff("dear", {"job": "100", "second": "100"}), workers=0) as g:
        assert 0.01 < g.job(g.sign_in(token), second["id"])["charged"] < 1.31


def test_time_without_work_is_not_charged(tmp_path, key):
    """The worker was lost, and the job was cancelled an hour later, or before its next attempt."""
    with Gateway(tmp_path / "s", key, tariff=TARIFF, workers=0) as g:
        ana, db = g.sign_in(g.workspace.add_actor("acme", "ana", ["planner"])), g.queue.state._conn
        lost, paused = (g.submit(ana, "optimization.knapsack", {"inputs": BAG})["id"] for _ in range(2))
        assert g.queue._claim()["id"] == lost and g.queue._claim()["id"] == paused
        with g.queue.state._write():
            g.queue._failed(g.queue._row(paused), {"code": "SQ-601", "message": "slow"}, True)
            db.execute("UPDATE queue SET lease_until = lease_until - 3600 WHERE id = ?", (lost,))
            db.execute("UPDATE queue_events SET at = at - 3600")
        g.cancel(ana, lost)
        g.cancel(ana, paused)
        g.queue._claim()  # another worker notices
        g._close_accounts()  # what every worker does now and then
        assert [g.usage.job("acme", g._query("SELECT call FROM calls WHERE id=?", id)[0]["call"])["state"] for id in (lost, paused)] == ["released"] * 2
        assert g.usage.report("acme")["charged"] == g.usage.report("acme")["reserved"] == 0 and len(g.spans()) == 4


def test_the_account_of_a_job_is_closed_although_nobody_asks(tmp_path, key):
    with Gateway(tmp_path / "s", key, tariff=TARIFF, workers=0) as g:
        id = g.submit(g.sign_in(g.workspace.add_actor("acme", "ana", ["planner"])), "optimization.knapsack", {"inputs": BAG})["id"]
        with g.queue.state._write():
            g.queue.state._conn.execute("UPDATE queue SET state = 'leased', attempts = 3, lease_until = 1, token = 'x' WHERE id = ?", (id,))
        with Gateway(tmp_path / "s", key, workers=1) as other:  # its worker finds the lost job, which gets no further attempt
            for _ in range(200):
                if other.usage.report("acme")["reserved"] == 0:
                    break
                time.sleep(0.05)
            assert other.usage.report("acme")["reserved"] == 0 and other.queue.status(id)["state"] == "dead"


def test_an_auditor_reads_and_does_not_stop_jobs(gate):
    id = gate.submit(who(gate, "ana"), "optimization.knapsack", {"inputs": BAG})["id"]
    with pytest.raises(KeyError):
        gate.cancel(who(gate, "audrey"), id)
    try:
        assert gate.cancel(who(gate, "adam"), id)["id"] == id
    except JobStateError:
        pass  # it was quicker


def test_limits_of_an_administrator_hold_for_company_accounts(gate):
    person = Identity("acme", "sso." + "0" * 24, ("planner",), ((("*",), ("*",)),), time.time() + 600, "s")
    assert gate.plan(gate._enter(person), "optimization.knapsack", {"inputs": BAG})
    gate.set_scope(who(gate, "adam"), person.actor, functions=("logistics.*",))
    for _ in range(2):  # signing in again does not lift it
        with pytest.raises(SecurityError, match="do not cover"):
            gate.plan(gate._enter(person), "optimization.knapsack", {"inputs": BAG})


def test_messages_of_other_programs_do_not_show_files(tmp_path, key):
    with Gateway(tmp_path / "s", key, workers=0) as g:
        ana, seen = g.sign_in(g.workspace.add_actor("acme", "ana", ["planner"])), []
        for error in ({"code": "SQ-602", "type": "WorkerLostError", "message": "ended with code 1: File C:\\secret\\x.py", "remediation": "", "details": {}}, {"code": "SQ-999", "type": "OSError", "message": "/home/secret/x", "remediation": "", "details": {}},
                      {"code": "SQ-200", "type": "ValidationError", "message": "speed in km/h", "remediation": "", "details": {}}):
            id = g.submit(ana, "optimization.knapsack", {"inputs": BAG})["id"]
            with g.queue.state._write():
                g.queue._failed({**g.queue._row(id), "attempts": 1}, error, False)
            seen.append(g.job(ana, id)["error"]["message"])
        assert "secret" not in str(seen) and seen[2] == "speed in km/h"


def test_audit_entries_lost_in_a_crash_are_written_later(tmp_path, key, monkeypatch):
    with Gateway(tmp_path / "s", key, tariff=TARIFF, workers=0) as g:
        ana, adam = (g.sign_in(g.workspace.add_actor("acme", n, [r])) for n, r in (("ana", "planner"), ("adam", "admin")))
        real, lost = g.workspace._audit, []

        def audit(db, tenant, actor, event, subject, **details):
            if event in ("job accepted", "job ended") and event not in lost:
                lost.append(event)
                raise sqlite3.OperationalError("database is locked")
            return real(db, tenant, actor, event, subject, **details)
        monkeypatch.setattr(g.workspace, "_audit", audit)
        with pytest.raises(sqlite3.OperationalError):
            g.submit(ana, "optimization.knapsack", {"inputs": BAG}, key="k")
        id = g.submit(ana, "optimization.knapsack", {"inputs": BAG}, key="k")["id"]
        g.queue.work_one()
        with pytest.raises(sqlite3.OperationalError):
            g._close_accounts()
        g._close_accounts()
        g._close_accounts()
        with closing(g.workspace._db()) as db:
            events = [e for e, in db.execute("SELECT event FROM audit WHERE subject=? ORDER BY seq", (id,))]
        assert events == ["job accepted", "job ended"] and lost == events and g.replay(adam, id)["same_result"] and len(g.spans()) == 2


def test_the_result_address_hides_what_the_job_address_hides(tmp_path, key):
    with Gateway(tmp_path / "s", key, workers=0) as g:
        ana = g.sign_in(g.workspace.add_actor("acme", "ana", ["planner"]))
        id = g.submit(ana, "optimization.knapsack", {"inputs": BAG})["id"]
        with pytest.raises(JobStateError, match="waiting"):
            g.result(ana, id)
        with g.queue.state._write():
            g.queue._failed({**g.queue._row(id), "attempts": 1}, {"code": "SQ-602", "type": "WorkerLostError", "message": "File C:/secret/x.py", "remediation": "", "details": {}}, False)
        with pytest.raises(JobStateError) as info:
            g.result(ana, id)
        assert "secret" not in json.dumps(info.value.to_dict()) and info.value.details["error"]["code"] == "SQ-602"


def test_a_key_whose_job_was_never_stored_works_after_a_change_of_prices(tmp_path, key, monkeypatch):
    home = tmp_path / "s"
    with Gateway(home, key, tariff=TARIFF, workers=0) as g:
        token = g.workspace.add_actor("acme", "ana", ["planner"])
        monkeypatch.setattr(g.queue, "submit", lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")))
        with pytest.raises(OSError):
            g.submit(g.sign_in(token), "optimization.knapsack", {"inputs": BAG}, key="o1")
    with Gateway(home, key, tariff=Tariff("t2", {"job": "0.02", "second": "0.001"}), workers=0) as g:
        ana = g.sign_in(token)
        with pytest.raises(TooManyRequests):  # it could still be on its way
            g.submit(ana, "optimization.knapsack", {"inputs": BAG}, key="o1")
        with closing(g.usage._db()) as db, db:
            db.execute("UPDATE entries SET at = at - 60")
        j = g.submit(ana, "optimization.knapsack", {"inputs": BAG}, key="o1")
        assert g.usage.report("acme")["reserved"] == j["quote"]["price"] == 0.14
