"""Queues, large files, schema changes, triggers, workflows, monitoring, spending, value and claims."""
import csv
import math
import os
import random
import subprocess
import sys
import threading
import time
import tracemalloc
from pathlib import Path

import pytest

import sansqrit
from sansqrit.data_io import Field, Schema
from sansqrit.errors import BudgetExceededError, JobStateError, ResourceLimitExceeded, SecurityError, ValidationError
from sansqrit.operate_a26 import ByteQueue, Monitor, NotDone, Rule, SpendGate, Task, Trigger, ValueLedger, Workflow, accept_rows, check_claim, compare_schemas, job_times, percentile, require_claim, summarise_csv

SRC = str(Path(sansqrit.__file__).resolve().parents[1])


def child(code, *args, **k):
    return subprocess.Popen([sys.executable, "-W", "ignore", "-c", code, *map(str, args)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env={**os.environ, "PYTHONPATH": SRC}, **k)


# ------------------------------------------------------------------ memory
def test_a_burst_stays_within_the_memory_budget():
    budget, message = 1 << 20, {"text": "x" * 10_000}
    q = ByteQueue(budget)
    got = []

    def consume():
        for m in q:
            got.append(m["n"])

    tracemalloc.start()
    t = threading.Thread(target=consume)
    try:
        for n in range(90):  # fill it before anybody reads
            q.put({**message, "n": n})
        with pytest.raises(ResourceLimitExceeded, match="not taken"):
            for n in range(90, 200):
                q.put({**message, "n": n}, timeout=0.05)
        held = q.stats()["messages"]
        t.start()
        for n in range(held, 3000):  # 30 MB in total
            q.put({**message, "n": n}, timeout=30)
        q.close()
        t.join(60)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert got == list(range(3000)) and q.stats()["peak_bytes"] <= budget and q.stats()["bytes"] == 0
    assert peak < budget + 400_000
    with pytest.raises(JobStateError):
        q.put(1)


def test_a_full_queue_refuses_and_counts():
    q = ByteQueue(2048, full="refuse")
    n = 0
    with pytest.raises(ResourceLimitExceeded):
        while True:
            q.put("x" * 100)
            n += 1
    assert q.stats()["accepted"] == n > 5 and q.stats()["refused"] == 1 and q.stats()["bytes"] <= 2048
    with pytest.raises(ResourceLimitExceeded, match="larger"):
        q.put("x" * 5000)
    with pytest.raises(ValidationError):
        q.put(math.nan)
    q.close()
    assert len(list(q)) == n


def test_a_file_larger_than_the_memory_limit_is_summarised(tmp_path):
    rng, want = random.Random(1), {}
    p = tmp_path / "big.csv"
    with p.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["note", "customer", "amount"])
        for _ in range(120_000):
            k, x = f"c{rng.randrange(30_000)}", rng.randrange(-1000, 1000) / 4  # exact in binary
            w.writerow(["text, with comma " * 4, k, x])
            g = want.setdefault(k, [0, 0.0, x, x])
            want[k] = [g[0] + 1, g[1] + x, min(g[2], x), max(g[3], x)]
    size = p.stat().st_size
    n, wrong, last = 0, 0, ""
    tracemalloc.start()
    try:
        for r in summarise_csv(p, by="customer", value="amount", max_groups=2000):
            n += 1
            wrong += want[r["customer"]] != [r["count"], r["sum"], r["min"], r["max"]] or r["customer"] <= last
            last = r["customer"]
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert n == len(want) and wrong == 0 and size > 8e6 and peak < 2e6


def test_bad_large_files_name_the_line(tmp_path):
    p = tmp_path / "a.csv"
    for text, reason in (("k,v\na,1\nb,x\n", "line 3"), ("k,v\na,nan\n", "line 2"), ("k,v\na\n", "1 fields"), ("k,w\n", "exactly one"), ("k,v,v\n", "exactly one"), ("", "exactly one")):
        p.write_text(text)
        with pytest.raises(ValidationError, match=reason):
            list(summarise_csv(p, by="k", value="v"))
    p.write_text("k,v\n" + "a" * 5000 + ",1\n")
    with pytest.raises(ResourceLimitExceeded):
        list(summarise_csv(p, by="k", value="v", max_line=1000))


# ------------------------------------------------------------------ schemas
BASE = Schema("orders", [Field("id", "int"), Field("weight", "float", unit="kg", minimum=0, aliases=("mass",)), Field("rush", "bool", required=False, default=False)])


def changed(**k):
    return Schema("orders", [Field(**{**f.__dict__, **(k if f.name == "weight" else {})}) for f in BASE.fields])


def test_only_harmless_schema_changes_are_compatible():
    level = lambda new: compare_schemas(BASE, new)["verdict"]
    assert level(BASE) == "same"
    assert level(Schema("orders", BASE.fields + [Field("note", "str", required=False)])) == "compatible"
    assert level(Schema("orders", [Field("id", "float"), *BASE.fields[1:]])) == "compatible"
    assert level(changed(description="with packaging")) == "review"
    for k in (dict(unit="lb"), dict(type="str"), dict(minimum=1), dict(maximum=5), dict(required=False), dict(default=1.0), dict(name="load")):
        assert level(changed(**k)) == "breaking", k
    assert level(Schema("orders", BASE.fields + [Field("note", "str")])) == "breaking"
    assert level(Schema("orders", BASE.fields[:2])) == "breaking"
    r = compare_schemas(BASE, Schema("orders", BASE.fields + [Field("mass", "float", required=False)]))
    assert r["verdict"] == "breaking" and "another name of weight" in r["changes"][0]["change"]
    assert "renamed to load" in compare_schemas(BASE, changed(name="load", aliases=("weight",)))["changes"][0]["change"]
    assert level(Schema("orders", [*BASE.fields[:2], Field("rush", "bool", required=False, default=0)])) == "breaking"  # 0 == False in Python


def test_arriving_rows_with_new_fields_keep_their_meaning():
    r = accept_rows([{"id": 1, "weight": 2, "colour": "red"}, {"id": 2, "weight": 2.5, "rush": True, "colour": 5}], BASE)
    assert r["rows"] == [{"id": 1, "weight": 2, "rush": False}, {"id": 2, "weight": 2.5, "rush": True}]
    assert r["new_fields"] == {"colour": ["int", "str"]} and r["defaults_used"] == {"rush": 1}
    for row, reason in (({"id": 1}, "missing"), ({"id": 1, "weight": "2"}, "str, not float"), ({"id": 1.0, "weight": 2}, "float, not int"), ({"id": True, "weight": 2}, "bool, not int"), ({"id": 1, "weight": -1}, "outside"),
                        ({"id": 1, "mass": 2}, "confirm"), ({"id": 1, "weight": math.nan}, "not float"), ({"id": 1, "weight": 1, "rush": 1}, "not bool")):
        with pytest.raises(ValidationError, match=reason):
            accept_rows([row], BASE)


# ------------------------------------------------------------------ triggers
class Clock:
    def __init__(self, now=1e6):
        self.now = now

    def __call__(self):
        return self.now


def test_storms_are_collected_into_few_runs(tmp_path):
    clock = Clock()
    t = Trigger(tmp_path / "t.db", quiet=5, max_wait=20, min_interval=60, max_per_hour=10, clock=clock)
    runs, begin = [], clock.now
    for k in range(1440):  # one event every five seconds for two hours, checked as often
        t.event(f"e{k}")
        with t.run() as events:
            if events:
                runs.append((clock.now, [e["id"] for e in events]))
        clock.now += 5
    starts = [r[0] for r in runs]
    assert all(b - a >= 60 for a, b in zip(starts, starts[1:]))
    assert max(sum(a <= x < a + 3600 for x in starts) for a in starts) == 10
    ids = [i for r in runs for i in r[1]]
    assert ids == [f"e{k}" for k in range(len(ids))] and len(ids) > 720  # in order, none twice
    clock.now += 3600
    with t.run() as events:
        assert [e["id"] for e in events] == [f"e{k}" for k in range(len(ids), 1440)]
    assert t.why() == "no events" and starts[0] - begin == 20


def test_events_wait_for_quiet_and_survive_a_failed_run(tmp_path):
    clock = Clock()
    t = Trigger(tmp_path / "t.db", quiet=5, max_wait=100, min_interval=10, clock=clock)
    assert t.event("a", {"x": 1}) and not t.event("a", {"x": 1})
    with pytest.raises(ValidationError):
        t.event("a", {"x": 2})
    with t.run() as events:
        assert events is None
    assert t.why() == "waiting for more events"
    clock.now += 5
    with pytest.raises(RuntimeError):
        with t.run() as events:
            assert events == [{"id": "a", "data": {"x": 1}, "at": 1e6}]
            t.event("b")  # arrives during the run
            with t.run() as second:
                assert second is None  # no overlap, also within a process
            raise RuntimeError("solver failed")
    clock.now += 5
    assert t.why() == "the last run started too recently"
    clock.now += 5
    with t.run() as events:
        assert [e["id"] for e in events] == ["a", "b"]
    clock.now += 50
    assert t.why() == "no events"
    small = Trigger(tmp_path / "s.db", max_pending=1, clock=clock)
    small.event("a")
    with pytest.raises(ResourceLimitExceeded):
        small.event("b")


def test_runs_do_not_overlap_between_processes_and_a_killed_run_frees_the_way(tmp_path):
    db = tmp_path / "t.db"
    t = Trigger(db, quiet=0, max_wait=0, min_interval=0)
    t.event("a")
    p = child("import sys, time\nfrom sansqrit.operate_a26 import Trigger\nwith Trigger(sys.argv[1], quiet=0, max_wait=0, min_interval=0).run() as e:\n    print(len(e), flush=True)\n    time.sleep(120)", db)
    try:
        assert p.stdout.readline().strip() == "1"
        with t.run() as events:
            assert events is None
    finally:
        p.kill()
        p.communicate()
    with t.run() as events:
        assert [e["id"] for e in events] == ["a"]


# ------------------------------------------------------------------ workflows
def test_a_failed_step_resumes_without_repeating_finished_ones(tmp_path):
    calls, broken = [], [True]

    def load(inputs):
        calls.append("load")
        return {"n": inputs["n"], "random": random.random()}

    def solve(inputs, load):
        calls.append("solve")
        load["n"] += 100  # must not change what other steps see
        if broken[0]:
            raise RuntimeError("licence server is down")
        return load["n"]

    def write(inputs, load, solve):
        calls.append("write")
        return [load["n"], solve]

    tasks = [Task("load", load), Task("solve", solve, ("load",)), Task("write", write, ("load", "solve"), repeatable=False)]
    w = Workflow(tmp_path / "w.db", "daily", tasks)
    with pytest.raises(RuntimeError):
        w.run("monday", {"n": 5})
    assert [s["state"] for s in w.status("monday")] == ["done", "failed", "waiting"]
    broken[0] = False
    r = Workflow(tmp_path / "w.db", "daily", tasks).run("monday", {"n": 5})
    assert r["results"]["write"] == [5, 105] and r["reused"] == ["load"] and calls == ["load", "solve", "solve", "write"]
    again = w.run("monday", {"n": 5})
    assert again["results"] == r["results"] and again["ran"] == [] and len(calls) == 4
    with pytest.raises(JobStateError, match="other inputs"):  # the order has gone out
        w.run("monday", {"n": 6})
    assert w.run("tuesday", {"n": 6})["results"]["write"] == [6, 106]
    newer = Workflow(tmp_path / "w.db", "daily", [tasks[0], Task("solve", solve, ("load",), version="2")])
    before = len(calls)
    assert newer.run("tuesday", {"n": 6})["ran"] == ["solve"] and calls[before:] == ["solve"]


def test_an_interrupted_action_is_never_repeated_blindly(tmp_path):
    db, log = tmp_path / "w.db", tmp_path / "orders"
    code = ("import os, sys\nfrom sansqrit.operate_a26 import Task, Workflow\ndef send(inputs, plan):\n    open(sys.argv[2], 'a').write('order\\n')\n    os._exit(9)\n"
            "Workflow(sys.argv[1], 'w', [Task('plan', lambda inputs: 1), Task('send', send, ('plan',), repeatable=False)]).run('r')")
    p = child(code, db, log)
    p.communicate(timeout=120)
    assert p.returncode == 9 and log.read_text() == "order\n"

    def send(inputs, plan):
        with log.open("a") as f:
            f.write("order\n")
        return "sent"

    w = Workflow(db, "w", [Task("plan", lambda inputs: 1), Task("send", send, ("plan",), repeatable=False), Task("report", lambda inputs, send: f"report: {send}", ("send",))])
    with pytest.raises(JobStateError, match="may have taken effect"):
        w.run("r")
    assert log.read_text() == "order\n"
    w.settle("r", "send", happened=True, result="found in the order system")
    assert w.run("r")["results"]["report"] == "report: found in the order system" and log.read_text() == "order\n"
    with pytest.raises(JobStateError):
        w.settle("r", "send", happened=False)


def test_a_failed_action_is_repeated_only_if_it_certainly_did_nothing(tmp_path):
    errors = [NotDone("refused"), RuntimeError("connection lost")]

    def send(inputs):
        if errors:
            raise errors.pop(0)
        return 1

    w = Workflow(tmp_path / "w.db", "w", [Task("send", send, repeatable=False)])
    with pytest.raises(NotDone):
        w.run("r")
    with pytest.raises(RuntimeError):
        w.run("r")
    with pytest.raises(JobStateError):
        w.run("r")
    w.settle("r", "send", happened=False)
    assert w.run("r")["results"] == {"send": 1} and w.status("r")[0]["starts"] == 3


def test_one_run_is_active_once(tmp_path):
    inside, go = threading.Event(), threading.Event()

    def slow(inputs):
        inside.set()
        go.wait(30)
        return 1

    w = Workflow(tmp_path / "w.db", "w", [Task("slow", slow)])
    t = threading.Thread(target=w.run, args=("r",))
    t.start()
    assert inside.wait(30)
    try:
        with pytest.raises(JobStateError, match="active"):
            w.run("r")
    finally:
        go.set()
        t.join()
    assert w.run("r")["reused"] == ["slow"]
    for bad in ([Task("a", slow), Task("a", slow)], [Task("a", slow, ("b",)), Task("b", slow)], [Task("inputs", slow)], [Task("a b", slow)]):
        with pytest.raises(ValidationError):
            Workflow(tmp_path / "x.db", "w", bad)
    with pytest.raises(ValidationError, match="JSON"):
        Workflow(tmp_path / "x.db", "w", [Task("a", lambda inputs: object())]).run("r")


# ------------------------------------------------------------------ monitoring
def test_percentiles_against_the_definition():
    rng = random.Random(3)
    for n in (1, 2, 9, 10, 19, 20, 99, 100, 101, 1000):
        v = [rng.random() for _ in range(n)]
        for p in (50, 90, 95, 99):
            x = percentile(v, p)
            if n * (100 - p) < 100:
                assert x is None
            else:
                assert x in v and sum(y <= x for y in v) * 100 >= p * n and sum(y < x for y in v) * 100 < p * n
    with pytest.raises(ValidationError):
        percentile([1], 100)


def test_latency_from_event_to_decision_with_every_part():
    clock = Clock(1000.0)
    m = Monitor(target_seconds=10, clock=clock)
    for k in range(1, 201):
        event = clock.now
        clock.now += 1  # the event waits before anybody looks at it
        try:
            with m.decision(since=event) as d:
                with d.stage("queue"):
                    clock.now += 2
                for _ in range(2):  # a retry adds to the same stage
                    with d.stage("compute"):
                        clock.now += k / 100
                clock.now += 0.5  # not assigned to a stage
                if k > 198:
                    raise RuntimeError
        except RuntimeError:
            pass
    r = m.report()
    assert r["decisions"] == 200 and r["failed"] == 2
    assert r["end_to_end"]["p50"] == pytest.approx(3.5 + 2.0) and r["end_to_end"]["p99"] == pytest.approx(3.5 + 3.96) and r["end_to_end"]["max"] == pytest.approx(7.5)
    assert r["stages"]["before start"]["p95"] == pytest.approx(1) and r["stages"]["queue"]["p50"] == pytest.approx(2) and r["stages"]["compute"]["p90"] == pytest.approx(3.6) and r["other"]["max"] == pytest.approx(0.5)
    assert r["within_target"] == 198 / 200
    with pytest.raises(ValidationError, match="future"):
        with m.decision(since=clock.now + 1):
            pass


def test_the_time_of_a_real_job_is_divided_completely(tmp_path):
    from sansqrit.jobs import JobQueue
    q = JobQueue(tmp_path / "q.db", lease_seconds=5)
    try:
        inputs = {"values": [6, 5, 4], "weights": [3, 2, 2], "capacity": 4}
        first, late = q.submit("optimization.knapsack", inputs), q.submit("optimization.knapsack", inputs, timeout=0.05, max_attempts=2, backoff=0.4)
        with pytest.raises(JobStateError):
            job_times(q.status(first))
        time.sleep(0.3)
        q.run_until_empty(max_seconds=120)
        m = Monitor()
        a, b = job_times(q.status(first), q.result(first)), job_times(q.status(late))
        assert set(a) == {"queue", "retry wait", "failed attempts", "compute", "transfer"} and a["queue"] >= 0.3 and a["compute"] > 0 and a["transfer"] > 0 and a["retry wait"] == a["failed attempts"] == 0
        assert q.status(late)["state"] == "dead" and b["failed attempts"] >= 0.1 and b["retry wait"] >= 0.4 and b["queue"] > a["queue"]
        for job, t, ok in ((first, a, True), (late, b, False)):
            e = q.status(job)["events"]
            assert sum(t.values()) == pytest.approx(e[-1]["at"] - e[0]["at"], abs=1e-6)
            m.record(t, ok=ok)
        assert m.report()["failed"] == 1 and m.report()["stages"]["queue"]["max"] == b["queue"]
    finally:
        q.state.close()


@pytest.mark.parametrize("seed", range(6))
def test_outages_of_a_provider_cause_no_second_writeback(tmp_path, seed):
    """The provider is a local stand-in that fails before or after its work; the crash hits before or after the write."""
    import sqlite3
    from sansqrit.governance_a25 import SqliteTarget
    rng = random.Random(seed)
    db = sqlite3.connect(tmp_path / "erp.db")
    db.execute("CREATE TABLE orders(item TEXT, amount REAL)")
    db.commit()
    target = SqliteTarget(tmp_path / "erp.db", "orders", ["item", "amount"])
    accepted: dict = {}

    def provider(key, x):  # keeps the promise that the same key gives the same job
        if rng.random() < 0.4:
            raise ConnectionError("no answer")
        out = accepted.setdefault(key, {"item": x, "amount": float(len(accepted) + 1)})
        if rng.random() < 0.4:
            raise ConnectionError("the answer was lost")
        return out

    def write(inputs, solve):
        if rng.random() < 0.3:
            raise ConnectionError
        target.write(inputs["key"], [solve])
        if rng.random() < 0.4:
            raise ConnectionError("lost after the write")
        return "written"

    failures = 0
    for n in range(8):
        w = Workflow(tmp_path / "w.db", "orders", [Task("solve", lambda inputs: provider(inputs["key"], inputs["key"])), Task("write", write, ("solve",))])
        for _ in range(200):
            try:
                assert w.run(f"r{n}", {"key": f"k{n}"})["results"]["write"] == "written"
                break
            except ConnectionError:
                failures += 1
    rows = db.execute("SELECT item, amount FROM orders ORDER BY amount").fetchall()
    db.close()
    assert rows == [(f"k{n}", n + 1.0) for n in range(8)] and failures >= 5


def test_alerts_fire_once_end_and_survive_a_dead_receiver():
    sent, up = [], [False]

    def send(a):
        if not up[0]:
            raise OSError
        sent.append((a["metric"], a["state"]))

    m = Monitor(rules=[Rule("load", 10, clear=8, times=2), Rule("missing", 1)], send=send, clock=Clock())
    states = [[(a["metric"], a["state"]) for a in m.check({"load": v, "missing": 0} if v != 12 else {"load": v})] for v in (11, 9, 11, 12, 13, 9, 11, 8, 8)]
    assert states == [[], [], [], [("load", "alert"), ("missing", "no data")], [("missing", "ended")], [], [], [("load", "ended")], []]
    assert sent == [] and m.unsent == 4
    up[0] = True
    m.check({"load": 1, "missing": 0})
    assert sent == [("load", "alert"), ("missing", "no data"), ("missing", "ended"), ("load", "ended")] and m.unsent == 0
    m.rules = [Rule("load", 5)]
    assert m.check({"load": math.nan})[0]["state"] == "alert"
    with pytest.raises(ValidationError):
        Rule("x", 1, clear=2)


# ------------------------------------------------------------------ spending and value
def device():
    from sansqrit.preflight import list_tariffs
    return next(t for t in list_tariffs() if t.get("per_shot") and t.get("per_task") and t.get("currency", "USD") == "USD")


def test_spending_above_the_limit_needs_another_person(tmp_path):
    t = device()
    price = lambda shots: round(t["per_task"] + shots * t["per_shot"], 6)
    paid = []
    pay = lambda amount: lambda: paid.append(amount) or ("result", amount)
    g = SpendGate(tmp_path / "s.db", free_up_to=price(100), total=price(100) + price(5000))
    small = g.order("ana", "test", provider=t["provider"], device=t["device"], shots=100)
    big = g.order("ana", "study", provider=t["provider"], device=t["device"], shots=5000)
    assert small["state"] == "ready" and big["state"] == "needs approval" and big["price"] == pytest.approx(price(5000))
    with pytest.raises(BudgetExceededError, match="approval"):
        g.run(big["id"], pay(1))
    with pytest.raises(SecurityError):
        g.decide(big["id"], " ANA ", approve=True, price=big["price"])
    with pytest.raises(ValidationError):
        g.decide(big["id"], "ben", approve=True, price=1.0)
    assert paid == []
    assert g.run(small["id"], pay(small["price"])) == "result"
    g.decide(big["id"], "ben", approve=True, price=big["price"])
    extra = g.order("ana", "more", provider=t["provider"], device=t["device"], shots=100)
    assert g.run(big["id"], pay(big["price"])) == "result"
    with pytest.raises(BudgetExceededError, match="remaining"):
        g.run(extra["id"], pay(1))
    for id in (small["id"], big["id"]):
        with pytest.raises((JobStateError, BudgetExceededError)):
            g.run(id, pay(1))
    assert paid == [small["price"], big["price"]] and g.spent()["left"] == pytest.approx(0)


def test_refused_changed_and_crashed_orders(tmp_path, monkeypatch):
    t = device()
    ask = lambda g, shots=100: g.order("ana", "x", provider=t["provider"], device=t["device"], shots=shots)
    g = SpendGate(tmp_path / "s.db", free_up_to=0, total=1e6)
    a = ask(g)
    g.decide(a["id"], "ben", approve=False, price=a["price"])
    with pytest.raises(JobStateError):
        g.run(a["id"], lambda: (1, 1.0))
    with pytest.raises(JobStateError):
        g.decide(a["id"], "eve", approve=True, price=a["price"])
    b = ask(g)
    g.decide(b["id"], "ben", approve=True, price=b["price"])
    with pytest.raises(RuntimeError):
        g.run(b["id"], lambda: (_ for _ in ()).throw(RuntimeError("lost")))
    assert g.spent()["reserved"] == b["price"] and g.spent()["spent"] == 0  # it may have been charged
    with pytest.raises(JobStateError):
        g.run(b["id"], lambda: (1, 1.0))
    c = ask(g)
    g.decide(c["id"], "ben", approve=True, price=c["price"])
    from sansqrit import preflight
    real = preflight.quote
    monkeypatch.setattr(preflight, "quote", lambda *x, **k: type(real(*x, **k))(amount=c["price"] * 2, basis="new tariff"))
    with pytest.raises(JobStateError, match="price has changed"):
        g.run(c["id"], lambda: (1, 1.0))
    with pytest.raises(ValidationError):
        ask(g, shots=-5)


def test_forecast_and_realized_value_stay_apart(tmp_path):
    v = ValueLedger(tmp_path / "v.db")
    f = dict(start="2025-01-01", stop="2025-07-01", basis="pilot plan", by="ana")
    v.forecast("routing", low=10, expected=50, high=90, **f)
    assert v.report() == [{"usecase": "routing", "currency": "USD", "forecast": [10, 50, 90], "realized": None, "periods_measured": 0}]
    m = dict(baseline_cost=100.0, measured_cost=80.0, running_cost=25.0, basis="invoices", by="ben", evidence=b"report")
    first = v.realized("routing", start="2025-01-01", stop="2025-02-01", **m)
    assert v.report()[0]["realized"] == -5 and v.report()[0]["forecast"] == [10, 50, 90]
    with pytest.raises(ValidationError, match="twice"):
        v.realized("routing", start="2025-01-15", stop="2025-03-01", **m)
    fixed = v.realized("routing", start="2025-01-01", stop="2025-02-01", **{**m, "running_cost": 5.0}, replaces=first)
    v.realized("routing", start="2025-02-01", stop="2025-03-01", **m)
    assert v.report()[0]["realized"] == 10 and v.report()[0]["periods_measured"] == 2 and len(v.entries()) == 4
    for bad in (dict(evidence=b""), dict(evidence="text"), dict(baseline_cost=-1), dict(measured_cost=math.nan), dict(replaces=first), dict(replaces=1), dict(replaces=99), dict(basis=" ")):
        with pytest.raises(ValidationError):
            v.realized("routing", start="2025-05-01", stop="2025-06-01", **{**m, **bad})
    with pytest.raises(ValidationError, match="forecast"):
        v.realized("routing", start="2025-05-01", stop="2999-01-01", **m)
    with pytest.raises(ValidationError):
        v.forecast("routing", low=5, expected=1, high=9, **f)
    v.realized("routing", start="2025-01-01", stop="2025-02-01", currency="EUR", **{**m, "running_cost": 0.0}, replaces=fixed)
    assert {(r["currency"], r["realized"]) for r in v.report()} == {("USD", -5.0), ("EUR", 20.0)}


# ------------------------------------------------------------------ claims
def runs(ratio=lambda size, k: 0.5, cost=0.0, sizes=(10, 20, 40), each=10, **k):
    return [{"instance": f"{s}-{i}", "size": s, "seconds": ratio(s, i), "baseline_seconds": 1.0, "cost": 5.0 + cost, "baseline_cost": 5.0, "valid": True, "baseline_valid": True, **k} for s in sizes for i in range(each)]


GOOD = dict(baseline="HiGHS 1.x, tuned", machine="quantum", whole_time=True, reproduced_by="another laboratory", job_ids=["j1"])


def test_an_unsupported_advantage_label_is_blocked():
    assert require_claim("quantum advantage", runs(), **GOOD)["supported"]
    cases = {"simulator": dict(machine="simulator"), "classical computer": dict(machine="classical"), "job ids": dict(job_ids=[]), "reproduced": dict(reproduced_by=" "), "parts of the work": dict(whole_time=False)}
    for reason, k in cases.items():
        with pytest.raises(ValidationError, match=reason):
            require_claim("quantum advantage", runs(), **{**GOOD, **k})
    data = {"worse": runs(cost=0.1), "break rules": runs(valid=False), "fair": runs(baseline_valid=False), "three sizes": runs(sizes=(10, 20), each=20), "ten instances": runs(each=9), "shrinks": runs(lambda s, k: s / 100),
            "not enough evidence": runs(lambda s, k: 0.5 if k % 2 else 2.0)}
    for reason, r in data.items():
        with pytest.raises(ValidationError, match=reason):
            require_claim("quantum advantage", r, **GOOD)
    assert not check_claim("quantum advantage", [], **GOOD)["supported"]


def test_faster_and_better_need_paired_evidence():
    k = dict(baseline="HiGHS", machine="classical", whole_time=True)
    assert check_claim("faster", runs(sizes=(1,), each=7), **k)["supported"] and not check_claim("faster", runs(sizes=(1,), each=6), **k)["supported"]  # 1/128 and 1/64
    assert check_claim("better", runs(lambda s, i: 1.0, cost=-1), **k)["supported"]
    assert "less time" in check_claim("better", runs(lambda s, i: 2.0, cost=-1), **k)["reasons"][0]
    assert not check_claim("better", runs(), **k)["supported"]  # equal results are not better
    one = runs(sizes=(1,), each=1)
    for bad in ([{"instance": "a", "size": 1}], runs(seconds=-1), runs(cost=math.nan), one * 12, [{**one[0], "instance": " "}], [{k: v for k, v in one[0].items() if k != "instance"}]):  # copies are no evidence
        with pytest.raises(ValidationError):
            check_claim("faster", bad, **k)
    with pytest.raises(ValidationError):
        check_claim("revolutionary", runs(), **k)
