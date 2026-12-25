"""AR-216, CG-005, GL-104: compile for a calibration snapshot, check it, and replay it."""
import json

import numpy as np
import pytest

from sansqrit.devices_a45 import check_conformance, compile_for, load_snapshot, run_snapshot, save_snapshot, snapshot
from sansqrit.errors import ResourceLimitExceeded, ValidationError, VerificationError
from sansqrit.quantum.circuit_ir import CircuitIR
from sansqrit.quantum.simulator import equivalent


def circuit():
    c = CircuitIR(4)
    c.h(0)
    c.cx(0, 3)
    c.append("Toffoli", [0, 1, 2])
    c.append("RZZ", [1, 3], [0.7])
    c.append("T", [2])
    c.append("SWAP", [0, 2])
    return c


def small(two="ECR", directed=True):
    """A hand-made five-qubit device, so that the checks run without qiskit."""
    edges = [(0, 1), (2, 1), (2, 3), (4, 3), (4, 0)]
    gates = {name: [[[q], error, 3e-8] for q in range(5)] for name, error in (("Rz", 0.0), ("SX", 2e-4), ("X", 2e-4))}
    gates["measure"] = [[[q], 0.01 * (q + 1), 1e-6] for q in range(5)]
    gates[two] = [[list(e), 0.005 * (k + 1), 4e-7] for k, e in enumerate(edges)]
    from sansqrit.devices_a45 import _digest
    body = {"schema": "sansqrit.device-snapshot/1", "name": "hand", "qubits": 5, "calibrated": "2026-12-01", "gates": gates}
    return {**body, "sha256": _digest(body)}


@pytest.mark.parametrize("two", ["ECR", "CZ", "CNOT"])
def test_compiled_circuits_are_equivalent_and_conform(two):
    snap = small(two)
    out = compile_for(circuit(), snap)
    report = out["report"]
    assert report["equivalence"].startswith("unitary equal") and equivalent(circuit(), out["circuit"])
    assert check_conformance(out["circuit"], snap, out["physical"]) == [] and len(set(out["physical"])) == 4
    assert {i.name for i in out["circuit"]} <= {"Rz", "SX", "X", two}
    assert report["compiled"]["gates"] > report["given"]["gates"] and report["compiled"]["depth"] > 0
    assert 0 < report["estimated_success"] < 1 and report["estimated_duration_seconds"] > 4e-7 and report["compile_seconds"] > 0
    # round trip through QASM keeps the circuit
    from sansqrit.circuit import Circuit
    text = out["circuit"].to_json()
    assert equivalent(out["circuit"], CircuitIR.from_json(text))


def test_the_checks_find_what_is_wrong():
    snap = small()
    wrong = CircuitIR(2)
    wrong.append("H", [0])
    wrong.append("ECR", [1, 0])
    found = check_conformance(wrong, snap, [0, 1])
    assert len(found) == 2 and "H" in found[0]
    with pytest.raises(VerificationError):
        compile_for(circuit(), {**snap, "name": "edited"})
    with pytest.raises(ValidationError):
        compile_for(circuit(), {})
    with pytest.raises(ResourceLimitExceeded):
        compile_for(CircuitIR(6), snap)
    with pytest.raises(ResourceLimitExceeded):
        run_snapshot(CircuitIR(15), snap)


def test_replay_is_repeatable_noisy_and_within_budget(tmp_path):
    bell = CircuitIR(2)
    bell.h(0)
    bell.cx(0, 1)
    snap = small()
    save_snapshot(snap, tmp_path / "s.json")
    again = load_snapshot(tmp_path / "s.json")
    a = run_snapshot(bell, snap, shots=4000, seed=3)
    b = run_snapshot(bell, again, shots=4000, seed=3, max_seconds=30)
    assert a["counts"] == b["counts"] and sum(a["counts"].values()) == 4000 and a["charge"] == 0.0 and a["seconds"] > 0
    assert set(a["ideal"]) == {"00", "11"} and abs(a["ideal"]["00"] - 0.5) < 1e-9
    wrong = sum(v for k, v in a["counts"].items() if k in ("01", "10")) / 4000
    assert 0.005 < wrong < 0.1
    assert run_snapshot(bell, snap, shots=4000, seed=4)["counts"] != a["counts"]
    with pytest.raises(ResourceLimitExceeded):
        run_snapshot(bell, snap, shots=100, max_seconds=0.0)
    edited = json.loads((tmp_path / "s.json").read_text())
    edited["gates"]["ECR"][0][1] = 0.0
    (tmp_path / "s.json").write_text(json.dumps(edited))
    with pytest.raises(VerificationError):
        load_snapshot(tmp_path / "s.json")


def test_published_ibm_calibrations():
    pytest.importorskip("qiskit_ibm_runtime")
    for name in ("fake_sherbrooke", "fake_torino", "fake_lima"):
        snap = snapshot(name)
        out = compile_for(circuit(), snap)
        assert out["report"]["equivalence"].startswith("unitary equal") and check_conformance(out["circuit"], snap, out["physical"]) == []
        assert 0.5 < out["report"]["estimated_success"] < 1 and snap["calibrated"]
        counts = run_snapshot(circuit(), snap, shots=500, seed=1)["counts"]
        assert sum(counts.values()) == 500
    with pytest.raises(ValidationError):
        snapshot("fake_nowhere")
