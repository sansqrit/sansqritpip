"""The durable queue, with real processes: limits, crashes, lost workers, cancellation and dead letters."""
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

import sansqrit
from sansqrit.errors import JobStateError, ValidationError
from sansqrit.jobs import JobQueue

SRC = str(Path(sansqrit.__file__).resolve().parents[1])
KNAPSACK = {"values": [6, 5, 4], "weights": [3, 2, 2], "capacity": 4}
FUNCTIONS = '''
import os, pathlib, sys, time
from sansqrit.contracts import EvidencePassport, ExecutionMode, FunctionManifest, Plan, Result
from sansqrit.errors import InfeasibleProblemError
from sansqrit.registry import DecisionFunction, REGISTRY

class Act(DecisionFunction):
    manifest = FunctionManifest(name="test.act", version="1", title="Act", description="Acts as told", domain="test")
    def plan(self, inputs, request):
        return Plan(function="test.act", function_version="1", mode=ExecutionMode.CLASSICAL, solver="none", baseline_solver=None)
    def execute(self, inputs, request, plan):
        log = pathlib.Path(inputs["log"])
        with log.open("a") as f:
            f.write(f"{time.time()}\\n")
        n = len(log.read_text().splitlines())
        what = inputs["what"]
        if what == "sleep":
            time.sleep(inputs.get("seconds", 60))
        if what == "crash" or what == "crash once" and n == 1:
            sys.stderr.write("x" * 300000 + "going down")
            sys.stderr.flush()
            os._exit(7)
        if what == "error":
            raise RuntimeError("disk is on fire")
        if what == "infeasible":
            raise InfeasibleProblemError("no solution")
        return Result(function="test.act", status="ok", solution={"attempt": n, "fallback": request.allow_fallback, "tags": dict(request.tags)}, objective=1.0, feasible=True)

REGISTRY.register(Act())
'''


@pytest.fixture
def queue(tmp_path, monkeypatch):
    (tmp_path / "act_functions.py").write_text(FUNCTIONS)
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(tmp_path), SRC]))
    monkeypatch.syspath_prepend(str(tmp_path))
    from sansqrit.registry import REGISTRY
    if "test.act" not in REGISTRY.names(include_unavailable=True):
        import act_functions  # noqa: F401
    q = JobQueue(tmp_path / "state.db", lease_seconds=5, imports=("act_functions",))
    q.act = lambda what, name="log", **k: q.submit("test.act", {"what": what, "log": str(tmp_path / name), "seconds": k.pop("seconds", 60)}, backoff=k.pop("backoff", 0.05), **k)
    q.lines = lambda name="log": [float(x) for x in (tmp_path / name).read_text().split()]
    yield q
    q.state.close()
    REGISTRY._entries.pop("test.act", None)  # other tests count the registered functions
    sys.modules.pop("act_functions", None)


def names(status):
    return [e["event"] for e in status["events"]]


def test_a_real_job_and_its_key(queue):
    a = queue.submit("optimization.knapsack", KNAPSACK, key="k")
    assert queue.submit("optimization.knapsack", KNAPSACK, key="k") == a
    for other in (dict(KNAPSACK, capacity=5), None):
        with pytest.raises(ValidationError, match="different request"):
            queue.submit("optimization.knapsack", other or KNAPSACK, key="k", **({} if other else {"seed": 3}))
    with pytest.raises(JobStateError, match="waiting"):
        queue.result(a)
    assert queue.run_until_empty() == 1 and queue.work_one() is None
    r = queue.result(a)
    assert r.objective == 9 and r.passport.verified and queue.status(a)["attempts"] == 1
    assert queue.submit("optimization.knapsack", KNAPSACK, key="k") == a and queue.state.verify_audit_chain()
    with pytest.raises(JobStateError, match="already done"):
        queue.cancel(a)


def test_options_reach_the_attempt(queue):
    job = queue.act("ok", allow_fallback=True, tags={"team": "a"})
    queue.run_until_empty()
    assert queue.result(job).solution == {"attempt": 1, "fallback": True, "tags": {"team": "a"}}


def test_a_crash_is_repeated_and_the_job_recovers(queue):
    job = queue.act("crash once")
    assert queue.run_until_empty() == 2
    s = queue.status(job)
    assert s["state"] == "done" and names(s) == ["submitted", "started", "retry", "started", "done"]
    assert '"SQ-602"' in s["events"][2]["detail"] and "code 7" in s["events"][2]["detail"] and queue.result(job).solution["attempt"] == 2
    assert {j["state"] for j in queue.state.list_jobs()} == {"failed", "succeeded"}  # no record stays open


def test_unexpected_errors_back_off_then_become_dead_letters(queue):
    job = queue.act("error", max_attempts=3, backoff=0.4)
    assert queue.run_until_empty() == 3
    (dead,) = queue.dead_letters()
    assert dead["id"] == job and dead["error"]["code"] == "SQ-999" and "disk is on fire" in dead["error"]["message"]
    t = queue.lines()
    assert t[1] - t[0] >= 0.4 and t[2] - t[1] >= 0.8  # the wait doubles
    queue.requeue(job)
    assert queue.status(job)["attempts"] == 0 and queue.run_until_empty() == 3 and len(queue.lines()) == 6
    with pytest.raises(JobStateError):
        queue.requeue(queue.act("ok"))


def test_a_lasting_error_is_not_repeated(queue):
    job = queue.act("infeasible", max_attempts=5)
    bad = queue.submit("optimization.knapsack", dict(KNAPSACK, weights=[3]), max_attempts=5)
    assert queue.run_until_empty() == 2
    assert queue.status(job)["error"]["code"] == "SQ-500" and queue.status(bad)["error"]["code"] == "SQ-200" and len(queue.dead_letters()) == 2


def test_a_time_limit_ends_the_process(queue):
    job = queue.act("sleep", timeout=4, max_attempts=1)
    start = time.monotonic()
    queue.run_until_empty()
    assert queue.status(job)["error"]["code"] == "SQ-601" and time.monotonic() - start < 40
    assert [j["state"] for j in queue.state.list_jobs()] in (["failed"], [])


def test_cancel_waiting_and_running_jobs(queue):
    waiting = queue.act("ok", name="never")
    queue.cancel(waiting)
    assert queue.status(waiting)["state"] == "cancelled"
    job = queue.act("sleep")
    worker = threading.Thread(target=queue.run_until_empty)
    worker.start()
    while not (Path(queue.state.path).parent / "log").exists():
        time.sleep(0.05)
    queue.cancel(job)
    worker.join(30)
    assert not worker.is_alive() and queue.status(job)["state"] == "cancelled" and queue.status(job)["attempts"] == 1
    assert not (Path(queue.state.path).parent / "never").exists()


def test_a_killed_worker_loses_its_lease(queue):
    """Another worker repeats the attempt; the first attempt stays without effect."""
    job = queue.act("crash once", name="other")
    code = "from sansqrit.jobs import JobQueue; import os, sys\nq = JobQueue(sys.argv[1], lease_seconds=2, imports=('act_functions',))\nq._watch = lambda *a: os._exit(9)\nq.work_one()"
    assert subprocess.run([sys.executable, "-c", code, queue.state.path], timeout=120).returncode == 9
    assert queue.status(job)["state"] == "leased" and queue.work_one() is None  # still protected
    assert queue.run_until_empty() >= 1
    s = queue.status(job)
    assert s["state"] == "done" and "stopped renewing" in s["events"][2]["detail"]


def test_an_outcome_after_losing_the_lease_is_ignored(queue):
    job = queue.act("ok")
    real = queue._watch

    def stolen(child, row, order):
        out = real(child, row, order)
        with queue.state._write():  # what another worker does after this one was silent for too long
            queue.state._conn.execute("UPDATE queue SET token = 'other', lease_until = ? WHERE id = ?", (time.time() + 60, job))
        return out
    queue._watch = stolen
    s = queue.work_one()
    assert s["state"] == "leased" and names(s)[-1] == "outcome ignored" and s["job_id"] is None


def test_two_workers_share_the_jobs(queue):
    jobs = [queue.act("ok", name=f"n{k}") for k in range(6)]
    code = "from sansqrit.jobs import JobQueue; import sys\nprint(JobQueue(sys.argv[1], imports=('act_functions',)).run_until_empty())"
    workers = [subprocess.Popen([sys.executable, "-c", code, queue.state.path], stdout=subprocess.PIPE, text=True) for _ in range(2)]
    counts = [int(w.communicate(timeout=240)[0]) for w in workers]
    assert sum(counts) == 6 and all(queue.status(j)["state"] == "done" and len(queue.lines(f"n{k}")) == 1 for k, j in enumerate(jobs))


def test_wrong_settings(queue):
    for bad in ({"max_attempts": 0}, {"timeout": 0}, {"timeout": float("nan")}, {"backoff": -1}):
        with pytest.raises(ValidationError):
            queue.submit("optimization.knapsack", KNAPSACK, **bad)
    with pytest.raises(ValidationError):
        JobQueue(":memory:")
    with pytest.raises(JobStateError):
        queue.status("q_none")
    with pytest.raises(ValidationError, match="plain data"):
        queue.submit("optimization.knapsack", {"values": object()})
