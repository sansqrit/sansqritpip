"""V2-146 lessons, GL-084 bill of materials, V2-084 and V2-085 split runs."""
import copy
import json

import numpy as np
import pytest
from a41_circuits import random_circuit

from sansqrit import lessons_a42 as lessons
from sansqrit.distributed_a42 import ShardedRun
from sansqrit.errors import FeatureNotAvailableError, ResourceLimitExceeded, ValidationError, VerificationError
from sansqrit.quantum.circuit_ir import CircuitIR
from sansqrit.sbom_a42 import audit_sbom, build_sbom, license_report


@pytest.mark.parametrize("name", list(lessons.LESSONS))
def test_every_lesson_matches_the_textbook(name):
    out = lessons.run_lesson(name)
    assert out["assumptions"] and out["question"].endswith("?")
    want = out["expected"][out["answer_key"]]
    assert lessons.check_answer(name, str(want))["correct"] and not lessons.check_answer(name, want + 0.2)["correct"]


def test_lesson_settings_and_wrong_use(capsys, monkeypatch):
    for secret in range(8):
        assert lessons.run_lesson("deutsch-jozsa", secret=secret, bits=3)["computed"]["answer"] == secret
    assert lessons.run_lesson("grover", marked=13, bits=4)["computed"]["success"] > 0.9
    for name, settings in (("none", {}), ("grover", {"marked": 9}), ("grover", {"depth": 1}), ("bb84", {"shots": 1}), ("teleport", {"angle": float("nan")})):
        with pytest.raises(ValidationError):
            lessons.run_lesson(name, **settings)
    with pytest.raises(ValidationError):
        lessons.check_answer("chsh", "high")
    assert lessons.main([]) == 0 and lessons.main(["chsh"]) == 0 and lessons.main(["x"]) == 2
    assert "assumptions" in capsys.readouterr().out
    monkeypatch.setitem(lessons.LESSONS, "ghz", ("t", lambda: ({"quantum": 0.5}, {"quantum": 1.0}), "quantum", 0.0, ()))
    with pytest.raises(VerificationError):
        lessons.run_lesson("ghz")


def test_bill_of_materials_is_transitive_and_replayable():
    bom = json.loads(json.dumps(build_sbom("pytest")))
    names = {c["name"].lower() for c in bom["components"]}
    assert {"pytest", "pluggy", "packaging"} <= names and any(d["ref"] == "pytest" for d in bom["dependencies"])
    assert audit_sbom(bom) == {"matches": True, "components": len(bom["components"])}
    changed = copy.deepcopy(bom)
    changed["components"][0]["version"] = "0"
    with pytest.raises(VerificationError, match="changed after"):
        audit_sbom(changed)
    from sansqrit.sbom_a42 import _digest
    changed["properties"][0]["value"] = _digest(changed["components"], changed["dependencies"])
    with pytest.raises(VerificationError, match="version differs"):
        audit_sbom(changed)
    with pytest.raises(ValidationError):
        audit_sbom({})
    with pytest.raises(ValidationError):
        build_sbom("no-such-package-zz")
    with pytest.raises(ResourceLimitExceeded):
        build_sbom("pytest", max_components=1)


def test_license_rule_excludes_and_reports_unknown():
    def part(name, license_):
        return {"name": name, "version": "1", "licenses": [{"expression": license_}]}

    report = license_report({"components": [part("a", "MIT"), part("b", "GPL-3.0-only"), part("c", "see file"), part("d", "GPL-3.0-only OR MIT"),
                                            part("e", "MIT AND GPL-3.0-only")]},
                            datasets=[{"name": "ok", "source": "https://x", "license": "CC0-1.0"}, {"name": "no-source", "license": "MIT"}])
    assert [x["name"] for x in report["allowed"]] == ["a", "d", "ok"] and [x["name"] for x in report["excluded"]] == ["b", "e"]
    assert [x["name"] for x in report["unknown"]] == ["c", "no-source"] and report["passes"] is False
    assert license_report({"components": [part("a", "MIT")]})["passes"]
    with pytest.raises(ValidationError):
        license_report({"components": []}, datasets=[{}])


@pytest.mark.parametrize("workers", (2, 4))
def test_split_run_equals_the_exact_state(workers):
    c = random_circuit(6, 50, 3, "H T Rz Rx CNOT CZ Toffoli".split())
    with ShardedRun(c, workers=workers, every=20) as run:
        run.run()
        assert np.abs(run.state() - c.statevector()).max() < 1e-10
        assert run.bytes_exchanged > 0 and run.bytes_exchanged % 16 == 0 and run.restarts == 0


def test_a_lost_worker_is_replaced_and_a_stopped_run_resumes(tmp_path):
    c = random_circuit(5, 40, 1)
    path = str(tmp_path / "run.npz")
    with ShardedRun(c, workers=2, checkpoint=path, every=5) as run:
        run.run(stop_after=12)
        with pytest.raises(VerificationError):
            run.state()
        run.processes[1].kill()
        run.processes[1].join()
        run.run(stop_after=5)
        assert run.restarts == 1 and run.done == 17
    with ShardedRun(c, workers=2, checkpoint=path) as again:
        assert again.done == 17
        again.run()
        assert np.abs(again.state() - c.statevector()).max() < 1e-10
    with pytest.raises(VerificationError):
        ShardedRun(c, workers=4, checkpoint=path)


def test_repeated_loss_ends_with_an_error(monkeypatch):
    run = ShardedRun(CircuitIR(3).h(0).cx(0, 2), workers=2, max_restarts=1, timeout=30)
    real = ShardedRun._start

    def dead(self):
        real(self)
        self.processes[0].kill()
        self.processes[0].join()

    monkeypatch.setattr(ShardedRun, "_start", dead)
    with pytest.raises(VerificationError, match="lost 2 times"):
        run.run()


def test_split_run_refuses_wrong_inputs():
    for bad in ({"workers": 3}, {"every": 0}, {"max_restarts": -1}, {"timeout": 0}):
        with pytest.raises(ValidationError):
            ShardedRun(CircuitIR(3), **bad)
    with pytest.raises(ResourceLimitExceeded):
        ShardedRun(CircuitIR(5), max_qubits=4)
    with pytest.raises(FeatureNotAvailableError):
        ShardedRun(CircuitIR(2, 1).measure(0, 0))
    with pytest.raises(ValidationError):
        ShardedRun(CircuitIR(3).ccx(0, 1, 2), workers=4)
