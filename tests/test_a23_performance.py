"""The performance gate itself: a real slowdown is caught, identical code passes, different answers are never compared."""
import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(os.environ.get("SANSQRIT_SOURCE_TREE") or Path(__file__).resolve().parents[1])
if not (ROOT / "tools/performance_gate.py").exists():
    pytest.skip("needs the source tree", allow_module_level=True)
spec = importlib.util.spec_from_file_location("performance_gate_tool", ROOT / "tools/performance_gate.py")
gate = importlib.util.module_from_spec(spec)
sys.modules["performance_gate_tool"] = gate
spec.loader.exec_module(gate)

SUBJECT = "def work():\n    total = 0\n    for i in range({loops}):\n        total += i % 7\n    return {answer}\n"
WORKLOADS = "def workloads():\n    import gate_subject\n    return {'work': gate_subject.work}\n"


@pytest.fixture
def versions(tmp_path):
    def make(name, loops=20000, answer=1, body=None):
        d = tmp_path / name
        d.mkdir()
        (d / "gate_subject.py").write_text(body or SUBJECT.format(loops=loops, answer=answer), encoding="utf-8")
        return d
    (tmp_path / "w.py").write_text(WORKLOADS, encoding="utf-8")
    return make, str(tmp_path / "w.py")


def test_identical_code_passes_and_a_real_slowdown_fails(versions):
    make, path = versions
    old, same, slow = make("old"), make("same"), make("slow", loops=100000)
    assert gate.compare(old, same, path, limit=0.5, samples=3, inner=2)["passed"]
    report = gate.compare(old, slow, path, limit=0.5, samples=3, inner=2)
    row = report["results"]["work"]
    assert report["failed"] == ["work"] and row["status"] == "regression" and row["fastest_ratio"] > 1.5 and row["second_measurement"]["fastest_ratio"] > 1.5
    assert gate.compare(slow, old, path, limit=0.5, samples=3, inner=2)["passed"]  # getting faster is fine


def test_only_a_matching_approval_lets_a_slowdown_through(versions):
    make, path = versions
    old, slow = make("old"), make("slow", loops=600000)  # 30 times the work, so that other programs on the computer cannot hide it
    ok = {"workload": "work", "max_ratio": 100, "version": "9", "reason": "test", "approved_by": "someone"}
    run = lambda **change: gate.compare(old, slow, path, limit=0.5, samples=3, inner=1, version="9", policy={"approvals": [{**ok, **change}]})
    report = run()
    assert report["passed"] and report["results"]["work"]["approved"]["reason"] == "test" and report["results"]["work"]["status"] == "regression"
    assert not run(max_ratio=1.1)["passed"] and not run(version="8")["passed"]
    with pytest.raises(SystemExit, match="approval needs"):
        run(reason=" ")


def test_different_answers_and_failures_are_never_compared(versions):
    make, path = versions
    old = make("old")
    for other in (make("other", loops=10, answer=2), make("broken", body="def work():\n    raise RuntimeError('no')\n")):
        report = gate.compare(old, other, path, samples=3, inner=1)
        row = report["results"]["work"]
        assert not report["passed"] and row["status"] == "incomparable" and "median_ratio" not in row


def rows(old, new, answer="a"):
    return {"w": ([{"seconds": v, "answer": answer} for v in old], [{"seconds": v, "answer": answer} for v in new])}


def test_a_slowdown_that_does_not_repeat_is_uncertain(monkeypatch):
    quiet, loaded = rows([1, 1, 1], [1, 1, 1]), rows([1, 1.1, 1.2], [2, 2.1, 2.2])
    for series, status in (([loaded, quiet], "uncertain"), ([loaded, loaded], "regression"), ([rows([1, 1, 1], [1, 9, 9]), loaded], "uncertain")):
        series = iter(series)
        monkeypatch.setattr(gate, "measure", lambda *a, **k: next(series))
        report = gate.compare(Path("."), Path("."), samples=3)
        assert report["results"]["w"]["status"] == status and report["passed"] == (status == "uncertain")


def test_the_real_workloads_give_repeatable_answers():
    for name, call in gate.workloads().items():
        if name != "stabilizer_300_qubits":
            assert json.dumps(call()) == json.dumps(call()), name
    policy = json.loads((ROOT / "tools/performance_baseline.json").read_text(encoding="utf-8"))
    assert len(policy["baseline"]["commit"]) == 40 and gate.approvals(policy, "x") == {}
