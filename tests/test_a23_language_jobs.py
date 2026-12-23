"""Defects found by running the documentation: .sq syntax, and the job store under several processes."""
import ast
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import sansqrit as sq
from sansqrit import dsl
from sansqrit.contracts import JobState
from sansqrit.errors import JobStateError, ValidationError
from sansqrit.jobs import JobManager

SRC = str(Path(sq.__file__).resolve().parents[1])


@pytest.mark.parametrize("source,name,value", [
    ("let x = 5\nx += 1\nx -= 2\nx *= 6\nx /= 3", "x", 8.0),
    ("xs = [1, 2, 3, 4]\ny = xs |> map(fn(x) => x * x) |> filter(fn(x) => x >= 4)", "y", [4, 9, 16]),
    ("let y = [1, 2, 3] |> filter(fn(x) => x == 2)", "y", [2]),
    ("let y = max([1, 2] |> sum, 1)", "y", 3),
    ("let y = [[1, 2] |> sum, 7]", "y", [3, 7]),
    ('let y = "a |> b, fn(x) => true"', "y", "a |> b, fn(x) => true"),
    ('let y = "say \\"#1\\"" # a comment', "y", 'say "#1"'),
    ("let y = 0\nif 2 > 1 { y = 1; y += 1 } else { y = 9 }", "y", 2),
    ("let y = 0\nif false { y = 1 } else if true { y = 5 } else { y = 9 }", "y", 5),
    ("let y = 0\nfor i in {1, 2} { if i == 2 { y += i } }", "y", 2),
    ("let y = 0\nfor i in [1, 2] |> map(fn(x) => 10 * x) { y += i }", "y", 30),
    ("let true_count = 3\nlet y = true_count", "y", 3),
    ("fn f(x) { return x + 1 }\nlet y = f(1)", "y", 2),
    ("fn f(x) {\n}\nlet y = f(1)", "y", None),
    ('let y = {"a": 1, "b": [2]}', "y", {"a": 1, "b": [2]})])
def test_documented_syntax_works(source, name, value):
    assert dsl.run_code(source)[name] == value


def test_one_line_simulation():
    r = dsl.run_code('simulate(2, seed=1) { H(0); CNOT(0, 1); r = measure_all(shots=50) }\nsimulate(8, engine="sparse") { }')
    assert set(r["r"]) == {"00", "11"} and sum(r["r"].values()) == 50


def test_line_numbers_of_errors_survive_one_line_blocks():
    with pytest.raises(sq.errors.SansqritSyntaxError, match=":3:"):
        dsl.translate("if true { x = 1; y = 2 }\n\nshard bad")
    ast.parse(dsl.translate("if true { }"))


# ------------------------------------------------------------------ jobs
MAXCUT = {"edges": [(0, 1), (1, 2)]}


def test_a_key_is_never_reused_for_other_inputs():
    a = sq.jobs.submit("optimization.maxcut", **MAXCUT, idempotency_key="k")
    assert sq.jobs.submit("optimization.maxcut", **MAXCUT, idempotency_key="k").job_id == a.job_id
    with pytest.raises(ValidationError, match="different function or inputs"):
        sq.jobs.submit("optimization.maxcut", edges=[(0, 1)], idempotency_key="k")


def test_a_job_left_running_by_a_crash_can_be_abandoned_and_retried(monkeypatch):
    from sansqrit.registry import REGISTRY
    real = REGISTRY.execute_request

    def crash(request, on_state=None):
        for name in ("validated", "planned", "running"):
            on_state(name, "")
        raise KeyboardInterrupt  # like a killed process, this is not recorded
    monkeypatch.setattr(REGISTRY, "execute_request", crash)
    with pytest.raises(KeyboardInterrupt):
        sq.jobs.submit("optimization.maxcut", **MAXCUT, idempotency_key="k")
    monkeypatch.setattr(REGISTRY, "execute_request", real)
    with pytest.raises(JobStateError, match="running in another caller") as e:
        sq.jobs.submit("optimization.maxcut", **MAXCUT, idempotency_key="k")
    job_id = sq.jobs.list_jobs()[0]["id"]
    assert job_id in e.value.remediation
    assert sq.jobs.abandon(job_id).state == JobState.FAILED
    r = sq.jobs.submit("optimization.maxcut", **MAXCUT, idempotency_key="k")
    assert r.job_id == job_id and sq.jobs.get(job_id).state == JobState.SUCCEEDED
    with pytest.raises(JobStateError):
        sq.jobs.abandon(job_id)
    assert JobManager.default().state.verify_audit_chain()


def test_a_stale_view_cannot_overwrite_a_job():
    r = sq.jobs.submit("optimization.maxcut", **MAXCUT)
    with pytest.raises(JobStateError, match="another caller"):
        JobManager.default().state.update_job(r.job_id, state="cancelled", from_state="running")
    assert sq.jobs.get(r.job_id).state == JobState.SUCCEEDED


WORKER = """
import json, sys
import sansqrit as sq
from sansqrit.errors import JobStateError
sys.stdin.readline()
out = []
for k in range(12):
    try:
        out.append(sq.jobs.submit("optimization.maxcut", edges=[(0, 1), (1, 2)], idempotency_key=f"shared-{k}").job_id)
    except JobStateError as e:
        out.append("busy")
print(json.dumps(out))
"""


def test_competing_processes_run_each_key_once_and_keep_the_audit_chain(tmp_path):
    env = {**os.environ, "PYTHONPATH": SRC, "SANSQRIT_HOME": str(tmp_path / "shared"), "OMP_NUM_THREADS": "1"}
    workers = [subprocess.Popen([sys.executable, "-c", WORKER], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env) for _ in range(3)]
    for w in workers:
        w.stdin.write("go\n")
        w.stdin.flush()
    results = []
    for w in workers:
        out, err = w.communicate(timeout=180)
        assert w.returncode == 0, err[-2000:]
        results.append(json.loads(out))
    from sansqrit.jobs import StateStore
    store = StateStore(tmp_path / "shared" / "state.db")
    jobs = {j["idempotency_key"]: j for j in store.list_jobs()}
    assert len(jobs) == 12 and {j["state"] for j in jobs.values()} == {"succeeded"}
    for k in range(12):
        ids = {r[k] for r in results} - {"busy"}
        assert ids == {jobs[f"shared-{k}"]["id"]}
        assert [t["to_state"] for t in store.transitions(jobs[f"shared-{k}"]["id"])].count("running") == 1
    assert store.verify_audit_chain()
    store.close()
