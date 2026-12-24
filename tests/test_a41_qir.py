"""V2-010 and GL-108: QIR for a target, validators, conformance with a device description and round trips."""
import sys

import pytest
from a41_circuits import random_circuit

from sansqrit import qir_a29
from sansqrit.errors import FeatureNotAvailableError, ResourceLimitExceeded, ValidationError, VerificationError
from sansqrit.qir_a41 import TARGET_GATES, QirDevice, check_conformance, qir_adapt, qir_round_trip
from sansqrit.quantum.circuit_ir import CircuitIR

LINE = QirDevice("line-5", 5, coupling=((0, 1), (1, 2), (2, 3), (3, 4)))
ANY = "H X T S Rz Ry CNOT CZ CP SWAP Toffoli SX RZZ".split()


def teleport():
    c = CircuitIR(3, 3).ry(0.7, 0).h(1).cx(1, 2).cx(0, 1).h(0).measure(0, 0).measure(1, 1)
    c.append("X", [2], condition=(1, 1))
    c.append("Z", [2], condition=(0, 1))
    return c.measure(2, 2)


def test_every_target_gives_a_program_of_its_instructions():
    c = random_circuit(3, 20, 4, ANY, measure=True)
    for target in TARGET_GATES:
        build = qir_adapt(c, target=target)
        assert build.checks["sansqrit"] == "passed"
        program = qir_a29.from_qir(build.text)
        assert {i.name for b in program.graph.blocks for i in b.section if i.is_gate} <= TARGET_GATES[target]


def test_llvm_verifier():
    pytest.importorskip("pyqir")
    build = qir_adapt(teleport(), require=("sansqrit", "llvm"))
    assert build.checks["llvm"] == "passed" and build.bitcode[:2] == b"BC"


def test_quantinuum_validator_accepts_helios_programs():
    pytest.importorskip("pyqir")
    pytest.importorskip("qir_qis")
    for seed in range(6):
        build = qir_adapt(random_circuit(4, 25, seed, ANY, measure=True), target="helios", require=("llvm", "qir-qis"))
        assert build.checks["qir-qis"] == "passed"
    assert qir_adapt(teleport(), target="helios").checks["qir-qis"] == "passed"


def test_quantinuum_validator_refusal_is_reported(monkeypatch):
    pytest.importorskip("pyqir")
    qir_qis = pytest.importorskip("qir_qis")

    def refuse(_):
        raise qir_qis.ValidationError("no")

    monkeypatch.setattr(qir_qis, "validate_qir", refuse)
    with pytest.raises(VerificationError):
        qir_adapt(teleport(), target="helios")


def test_missing_validators_are_named_not_passed(monkeypatch):
    monkeypatch.setitem(sys.modules, "pyqir", None)
    monkeypatch.setitem(sys.modules, "qir_qis", None)
    build = qir_adapt(teleport(), target="helios")
    assert build.bitcode is None and build.checks["llvm"].startswith("not run") and build.checks["qir-qis"].startswith("not run")
    for name in ("llvm", "qir-qis"):
        with pytest.raises(FeatureNotAvailableError):
            qir_adapt(teleport(), target="helios", require=(name,))


# the workload of the round-trip evidence: a Bell pair, teleportation and seeded random circuits; threshold 1e-9 total variation
WORKLOAD = [CircuitIR(2, 2).h(0).cx(0, 1).measure(0, 0).measure(1, 1), teleport()] + [random_circuit(2 + s % 3, 18, s, ANY, measure=True) for s in range(12)]


@pytest.mark.parametrize("device", [LINE, QirDevice("all-6", 6, profile="adaptive"),
                                    QirDevice("ring-4", 4, coupling=((0, 1), (1, 2), (2, 3), (3, 0)), gates=frozenset("Rz Ry CNOT".split()))],
                         ids=lambda d: d.name)
def test_round_trip_keeps_the_distribution_and_fits_the_device(device):
    for c in WORKLOAD:
        out = qir_round_trip(c, device)
        assert out["conforms"] and out["distance"] <= out["threshold"] == 1e-9 and set(out["instructions"]) <= device.gates


def test_every_violation_is_named():
    c = CircuitIR(3, 2).h(0).cx(0, 2).measure(0, 0)
    c.append("reset", [0])
    c.append("X", [1], condition=(0, 1))
    c.measure(1, 1)
    text = qir_adapt(c).text
    small = QirDevice("tiny", 2, profile="base", gates=frozenset({"H", "CNOT"}), coupling=((0, 1),), max_results=1,
                      reset=False, mid_circuit_measurement=False, branches=False)
    report = check_conformance(text, small)
    assert not report["conforms"]
    said = " | ".join(report["violations"])
    for part in ("adaptive profile", "3 qubits", "2 results", "branches", "no reset", "for X", "[0, 2] are not connected", "after it was measured"):
        assert part in said, part
    assert check_conformance(text, QirDevice("big", 3))["conforms"]
    toffoli = qir_adapt(CircuitIR(3, 1).ccx(0, 1, 2).measure(2, 0), target="helios").text
    assert any("more than two" in v for v in check_conformance(toffoli, QirDevice("l", 3, gates=TARGET_GATES["helios"], coupling=((0, 1), (1, 2))))["violations"])


def test_reads_programs_written_by_others():
    qsharp = pytest.importorskip("qsharp")
    qsharp.init(target_profile=qsharp.TargetProfile.Base)
    qsharp.eval("operation Pair() : Result[] { use q = Qubit[2]; H(q[0]); CNOT(q[0], q[1]); [MResetZ(q[0]), MResetZ(q[1])] }")
    text = str(qsharp.compile("Pair()"))
    probabilities = qir_a29.from_qir(text).probabilities()
    assert set(probabilities) == {"00", "11"} and abs(probabilities["11"] - 0.5) < 1e-9
    assert check_conformance(text, QirDevice("d", 2, profile="base", gates=TARGET_GATES["base"]))["conforms"]


def test_wrong_inputs_and_limits():
    with pytest.raises(ValidationError):
        qir_adapt(teleport(), target="ionq")
    with pytest.raises(ValidationError):
        qir_adapt(teleport(), require=("other",))
    for bad in ({"qubits": 0}, {"profile": "full"}, {"gates": {"CP"}}, {"coupling": ((0, 0),)}, {"coupling": ((0, 9),)}, {"max_results": -1}):
        with pytest.raises(ValidationError):
            QirDevice(**{"name": "d", "qubits": 2, **bad})
    with pytest.raises(ValidationError):
        qir_round_trip(CircuitIR(1).h(0), LINE)
    with pytest.raises(ValidationError):
        qir_round_trip(teleport(), LINE, threshold=1.0)
    with pytest.raises(ResourceLimitExceeded):
        qir_round_trip(teleport(), QirDevice("one", 2))
    with pytest.raises(ResourceLimitExceeded):
        qir_round_trip(CircuitIR(9, 1).measure(0, 0), QirDevice("wide", 9))
    with pytest.raises(Exception):
        check_conformance("define void @x() { ret void }", LINE)
