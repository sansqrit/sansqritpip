"""V2-154: TKET compiles for a coupling graph; connections, counts and equivalence are checked."""
import sys

import pytest
from a41_circuits import random_circuit

from sansqrit import tket_a41
from sansqrit.errors import FeatureNotAvailableError, ResourceLimitExceeded, ValidationError, VerificationError
from sansqrit.quantum.circuit_ir import CircuitIR

LINE = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)]
RING = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)]
ANY = "H X T S Rz Ry CNOT CZ CP SWAP Toffoli".split()


@pytest.mark.parametrize("seed", range(12))
def test_compiled_circuit_is_connected_counted_and_equal(seed):
    pytest.importorskip("pytket")
    c = random_circuit(2 + seed % 4, 15, seed, ANY, measure=seed % 3 == 0)
    for edges in (LINE, RING):
        out = tket_a41.tket_compile(c, edges, level=seed % 3)
        assert out["connected"] and out["equivalent"] is True, out["comparison"]
        links = {frozenset(e) for e in edges}
        assert all(len(i.qubits) == 1 or frozenset(i.qubits) in links for i in out["circuit"] if i.is_gate)
        assert {i.name for i in out["circuit"] if i.is_gate} <= {"CNOT", "Rz", "SX", "X"}
        assert out["before"]["gates"] > 0 and out["after"]["gates"] > 0 and len(set(out["initial"])) == c.n_qubits == len(set(out["final"]))


def test_measurement_in_the_middle_and_condition():
    pytest.importorskip("pytket")
    c = CircuitIR(3, 2).h(0).measure(0, 0)
    c.append("X", [2], condition=(0, 1))
    c.cx(2, 1).measure(1, 1)
    assert tket_a41.tket_compile(c, [(0, 1), (1, 2)])["equivalent"] is True


def test_wide_results_are_not_claimed_equal():
    pytest.importorskip("pytket")
    c = CircuitIR(12)
    for q in range(11):
        c.h(q).cx(q, q + 1)
    out = tket_a41.tket_compile(c, [(q, q + 1) for q in range(11)])
    assert out["equivalent"] is None and out["comparison"].startswith("not compared")


def test_a_wrong_answer_of_the_compiler_is_refused(monkeypatch):
    pytest.importorskip("pytket")
    import sansqrit.bridges_a29 as bridges
    real = bridges.from_pytket
    monkeypatch.setattr(bridges, "from_pytket", lambda tk: real(tk).x(0))
    with pytest.raises(VerificationError):
        tket_a41.tket_compile(CircuitIR(2).h(0).cx(0, 1), [(0, 1)])
    monkeypatch.setattr(bridges, "from_pytket", lambda tk: real(tk).cx(0, 2))
    with pytest.raises(VerificationError):
        tket_a41.tket_compile(CircuitIR(3).h(0).cx(0, 1), [(0, 1), (1, 2)])


def test_wrong_inputs():
    c = CircuitIR(2).h(0)
    for edges, options in (([], {}), ([(0, 0)], {}), ([(0, -1)], {}), ([(0, 1, 2)], {}), ([(0, 1)], {"level": 3}), ([(0, 1)], {"width": 1})):
        with pytest.raises(ValidationError):
            tket_a41.tket_compile(c, edges, **options)
    with pytest.raises(ResourceLimitExceeded):
        tket_a41.tket_compile(CircuitIR(3), [(0, 1)])


def test_missing_package_is_said(monkeypatch):
    monkeypatch.setitem(sys.modules, "pytket", None)
    with pytest.raises(FeatureNotAvailableError):
        tket_a41.tket_compile(CircuitIR(2).h(0), [(0, 1)])
