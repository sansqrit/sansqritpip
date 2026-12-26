"""Exchange with other compilers. Every form is read back or run by the program that owns it; tests of a program that is not installed are skipped."""
import importlib.util
import math
import os

import numpy as np
import pytest

os.environ.setdefault("QDK_PYTHON_TELEMETRY", "none")
os.environ.setdefault("QSHARP_PYTHON_TELEMETRY", "none")

from sansqrit.bridges_a29 import (check_equivalence, from_pytket, from_pyzx, pytket_report, run_qir, run_qsharp, to_pytket, to_pyzx, to_qsharp,
                                  zx_simplify)
from sansqrit.compiler_a7 import equivalent_instrument
from sansqrit.controlflow_a23 import Program, bit, execute_graph, lower, register_equals
from sansqrit.errors import FeatureNotAvailableError, ResourceLimitExceeded, SansqritError, UnboundParameterError, ValidationError, VerificationError
from sansqrit.mlir_a29 import check_mlir, lower_mlir, run_mlir, to_mlir
from sansqrit.qir_a29 import check_qir, from_qir, lower_gates, qir_bitcode, to_qir, verify_qir
from sansqrit.quantum.circuit_ir import INSTRUCTION_SET, CircuitIR, Parameter, qft_circuit
from sansqrit.quantum.simulator import equivalent


def installed(name):
    try:
        return importlib.util.find_spec(name) is not None
    except ModuleNotFoundError:
        return False


def needs(name):
    return pytest.mark.skipif(not installed(name), reason=f"needs {name}")


CLIFFORD_T = ["H", "S", "T", "Tdg", "CNOT", "CZ", "X", "Toffoli"]


def random_circuit(n, gates, seed, pool=None, measure=None):
    rng, pool = np.random.default_rng(seed), pool or list(INSTRUCTION_SET)
    c = CircuitIR(n, n if measure else 0, global_phase=0.3)
    for _ in range(gates):
        g = pool[rng.integers(len(pool))]
        k, p = INSTRUCTION_SET[g]
        c.append(g, rng.permutation(n)[:k or 3].tolist(), rng.uniform(-3, 3, p).tolist())
    if measure:
        c.measure(list(range(n)), measure)
    return c


def probabilities(p):
    p = p if isinstance(p, Program) else Program.from_circuit(p)
    return {k: v for k, v in execute_graph(lower(p)).probabilities().items() if v > 1e-15}


def distance(a, b):
    return sum(abs(a.get(k, 0) - b.get(k, 0)) for k in {*a, *b}) / 2


def shares(counts):
    n = sum(counts.values())
    return {k: v / n for k, v in counts.items()}


def branching():
    p = Program(3, 3)
    p.h(0)
    p.measure(0, 0)
    p.ry(0.7, 1)
    p.measure(1, 1)
    with p.if_((bit(0) & ~bit(1)) | register_equals((0, 1), 2)):
        p.x(2)
        p.h(1)
    with p.else_():
        p.ry(1.1, 2)
        with p.if_(bit(0)):
            p.z(1)
            p.reset(1)
    p.h(2)
    p.measure(2, 2)
    return p


def looping():
    p = Program(2, 2)
    p.h(0)
    p.measure(0, 0)
    with p.while_(bit(0), max_iterations=50):
        p.h(0)
        p.measure(0, 0)
        p.ry(0.4, 1)
    p.measure(1, 1)
    return p


# ------------------------------------------------------------------------- QIR
@pytest.mark.parametrize("name", sorted(INSTRUCTION_SET))
def test_lowering_keeps_the_exact_matrix(name):
    k, p = INSTRUCTION_SET[name]
    k = k or 4
    c = CircuitIR(k, global_phase=0.2).append(name, list(range(k))[::-1], [0.3, 0.7, -1.1][:p])
    low = lower_gates(c, {"Ry", "Rz", "CNOT"})
    assert {i.name for i in low} <= {"Ry", "Rz", "CNOT"} and np.abs(low.unitary_matrix() - c.unitary_matrix()).max() < 1e-9


@pytest.mark.parametrize("pointers", ["opaque", "typed"])
@pytest.mark.parametrize("profile", ["base", "adaptive"])
def test_qir_round_trip_is_exact(pointers, profile):
    for seed in range(4):
        c = random_circuit(4, 10, seed, measure=[2, 0, 3, 1])
        text = to_qir(c, profile=profile, pointers=pointers)
        assert check_qir(text, profile)["outputs"] == ["c[0]", "c[1]", "c[2]", "c[3]"]
        assert distance(probabilities(c), from_qir(text).probabilities()) < 1e-12


def test_qir_branches_and_what_the_profiles_refuse():
    p = branching()
    q = from_qir(to_qir(p, profile="adaptive"))
    assert distance(probabilities(p), q.probabilities()) < 1e-12 and q.report["blocks"] > 4
    with pytest.raises(FeatureNotAvailableError):
        q.to_circuit()
    with pytest.raises((FeatureNotAvailableError, ValidationError)):
        to_qir(p, profile="base")
    with pytest.raises((FeatureNotAvailableError, ValidationError)):
        check_qir(to_qir(p, profile="adaptive"), "base")
    with pytest.raises(FeatureNotAvailableError, match="backward"):
        to_qir(looping(), profile="adaptive")
    with pytest.raises(UnboundParameterError):
        to_qir(CircuitIR(1, 1).rx(Parameter("a"), 0).measure(0, 0))


def test_qir_reader_refuses_instead_of_guessing():
    text = to_qir(CircuitIR(2, 2).rx(0.5, 0).cx(0, 1).measure([0, 1], [0, 1]))
    changes = [("rx__body(double", "rxx9__body(double"), ("rx__body(double", "rx__body(float"), ("  ret i64 0", "  %z = alloca i64\n  ret i64 0"), ("  ret i64 0", "  br label %entry"),
               ("inttoptr (i64 1 to", "inttoptr (i64 7 to"), ("double 0.5", "double nan")]
    for old, new in changes:
        assert old in text, old
        with pytest.raises((ValidationError, FeatureNotAvailableError)):
            from_qir(text.replace(old, new))
    for bad in ("", "nonsense", text[:len(text) // 2]):
        with pytest.raises(ValidationError):
            from_qir(bad)


@needs("pyqir")
def test_llvm_accepts_the_text_and_the_bitcode_reads_back():
    for source, profile in ((random_circuit(3, 10, 1, measure=[2, 0, 1]), "base"), (branching(), "adaptive")):
        for pointers in ("opaque", "typed"):
            text = to_qir(source, profile=profile, pointers=pointers)
            assert isinstance(verify_qir(text), str)
            data = qir_bitcode(source, profile=profile, pointers=pointers)
            assert data[:2] == b"BC" and distance(probabilities(source), from_qir(verify_qir(data)).probabilities()) < 1e-12
    with pytest.raises(ValidationError):
        verify_qir(text.replace("ret i64 0", "ret i32 0"))


@needs("qdk")
def test_qir_runs_on_the_simulator_of_the_qdk():
    p = branching()
    r = run_qir(p, shots=20_000, seed=9)
    assert distance(probabilities(p), shares(r["counts"])) < 0.02
    c = CircuitIR(3, 4).x(0)  # bit 1 is never written, bits are written out of order
    c.measure(1, 3)
    c.measure(0, 2)
    c.x(1, condition=(2, 1))
    c.measure(1, 0)
    assert run_qir(c, shots=5)["counts"] == {"0101": 5}
    with pytest.raises((ValidationError, FeatureNotAvailableError)):
        run_qir(to_qir(c, profile="adaptive").replace("x__body", "warp__body"))


# ------------------------------------------------------------------------- MLIR
def test_mlir_text_without_its_compiler():
    text = to_mlir(branching())
    assert "qc." in text and "scf.if" in text
    with pytest.raises(FeatureNotAvailableError, match="loops"):
        to_mlir(looping())
    if not installed("mqt.core.mlir"):
        with pytest.raises(FeatureNotAvailableError, match="pip install"):
            check_mlir(text)


@needs("mqt.core.mlir")
def test_mlir_is_verified_lowered_and_run_by_mqt():
    from mqt.core import mlir
    order = [int(format(j, "03b")[::-1], 2) for j in range(8)]
    for seed in range(3):
        c = random_circuit(3, 10, seed)
        u, w = mlir.build_functionality(mlir.QCProgram.from_mlir_str(to_mlir(c))), c.unitary_matrix()
        assert min(np.abs(u - w).max(), np.abs(u[np.ix_(order, order)] - w).max()) < 1e-10
        m = random_circuit(3, 10, seed, measure=[2, 0, 1])
        for profile in ("base", "adaptive"):
            assert distance(probabilities(m), from_qir(lower_mlir(to_mlir(m), profile=profile)).probabilities()) < 1e-10
    text = to_mlir(branching())
    assert check_mlir(text)["valid"]
    assert distance(probabilities(branching()), from_qir(lower_mlir(text)).probabilities()) < 1e-10
    assert distance(probabilities(branching()), shares(run_mlir(text, shots=20_000, seed=3))) < 0.02
    with pytest.raises(FeatureNotAvailableError, match="base"):
        lower_mlir(text, profile="base")
    for bad in (text.replace("i1\n", "i2\n", 1), "nonsense"):
        with pytest.raises(ValidationError):
            check_mlir(bad)


# ------------------------------------------------------------------------- pytket
@needs("pytket")
@pytest.mark.parametrize("name", sorted(INSTRUCTION_SET))
def test_pytket_has_the_same_matrix_both_ways(name):
    k, p = INSTRUCTION_SET[name]
    k = k or 4
    c = CircuitIR(k, global_phase=0.2).append(name, list(range(k))[::-1], [0.3, 0.7, -1.1][:p])
    t, order = to_pytket(c), [int(format(j, f"0{k}b")[::-1], 2) for j in range(1 << k)]
    assert np.abs(t.get_unitary()[np.ix_(order, order)] - c.unitary_matrix()).max() < 1e-9
    assert np.abs(from_pytket(t).unitary_matrix() - c.unitary_matrix()).max() < 1e-9


@needs("pytket")
def test_pytket_predicates_and_conditions():
    line = [(0, 1), (1, 2)]
    good = pytket_report(CircuitIR(3).h(0).cx(0, 1), gates=["H", "CX"], connected=line, max_qubits=3, feedforward=False)
    bad = pytket_report(CircuitIR(3).t(0).cx(0, 2), gates=["H", "CX"], connected=line, max_qubits=2)
    assert all(good.values()) and not bad["gate_set"] and not bad["connectivity"] and not bad["qubits"]
    c = CircuitIR(2, 2).h(0)
    c.measure(0, 0)
    c.x(1, condition=(0, 1))
    c.measure(1, 1)
    assert equivalent_instrument(c, from_pytket(to_pytket(c)))
    assert not pytket_report(c, feedforward=False)["no_feedforward"]


# ------------------------------------------------------------------------- ZX calculus
@needs("pyzx")
def test_pyzx_round_trip():
    for seed in range(4):
        c = random_circuit(4, 15, seed)
        assert equivalent(c, from_pyzx(to_pyzx(c)), up_to_global_phase=True)
    with pytest.raises(FeatureNotAvailableError):
        to_pyzx(CircuitIR(1, 1).h(0).measure(0, 0))


@needs("pyzx")
@pytest.mark.parametrize("method", ["extract", "teleport"])
def test_zx_simplification_keeps_the_circuit_and_saves_t_gates(method):
    before = after = 0
    for seed in range(4):
        c = random_circuit(4, 60, seed, CLIFFORD_T)
        z = zx_simplify(c, method=method)
        assert equivalent(c, z.circuit, up_to_global_phase=False) and z.verification
        before += z.regions[0]["before"]["non_clifford"]
        after += z.regions[0]["after"]["non_clifford"]
    assert after < before


@needs("pyzx")
def test_zx_simplification_leaves_measurements_and_conditions_alone():
    c = random_circuit(3, 25, 0, CLIFFORD_T, measure=[0, 1, 2])
    c = CircuitIR(3, 3, global_phase=0.3)
    for i in random_circuit(3, 25, 0, CLIFFORD_T):
        c.append(i.name, i.qubits, i.params)
    c.measure(0, 0)
    c.x(1, condition=(0, 1))
    c.barrier()
    for i in random_circuit(3, 25, 1, CLIFFORD_T):
        c.append(i.name, i.qubits, i.params)
    c.reset(2)
    z = zx_simplify(c)
    assert equivalent_instrument(c, z.circuit) and len(z.regions) == 2
    kept = [i.name for i in z.circuit if not i.is_gate or i.condition is not None]
    assert kept == ["measure", "X", "barrier", "reset"]


# ------------------------------------------------------------------------- equivalence by MQT QCEC
@needs("mqt.qcec")
def test_equivalence_checker_tells_equal_different_and_unknown_apart():
    a = random_circuit(5, 30, 2)
    assert check_equivalence(a, a.copy()).status == "equivalent"
    assert check_equivalence(a, a.copy().t(2)).status == "not equivalent"
    turned = a.copy()
    turned.global_phase += 0.5
    assert check_equivalence(a, turned).status == "equivalent"  # a global phase is not looked at
    slow = check_equivalence(random_circuit(18, 700, 1), random_circuit(18, 700, 2), timeout=1.0, simulations=0)
    assert slow.status not in {"equivalent", "not equivalent"}


@needs("mqt.qcec")
@needs("pyzx")
def test_a_circuit_too_wide_for_matrices_is_confirmed_by_the_checker():
    w = CircuitIR(12)
    for q in range(11):
        w.h(q).append("T", [q]).cx(q, q + 1).append("T", [q + 1]).cx(q, q + 1).append("T", [q])
    z = zx_simplify(w, method="teleport", timeout=120)
    assert z.verification == "qcec" and z.regions[0]["after"]["non_clifford"] < z.regions[0]["before"]["non_clifford"] == 33
    assert check_equivalence(w, z.circuit, timeout=120).status == "equivalent"


@needs("mqt.qcec")
@needs("pyzx")
def test_a_wide_stretch_without_a_proof_stays_as_it_was(monkeypatch):
    from sansqrit import bridges_a29
    w = CircuitIR(12)
    for q in range(12):
        w.append("T", [q]).append("T", [q])
    for answer in ("timeout", "probably equivalent"):
        monkeypatch.setattr(bridges_a29, "check_equivalence", lambda *a, **k: bridges_a29.EquivalenceReport(answer, 0.0))
        z = zx_simplify(w)
        assert z.circuit.to_dict() == w.to_dict() and z.verification == "unchanged"
        assert z.regions[0]["check"] == f"not confirmed: {answer}" and z.regions[0]["after"] == z.regions[0]["before"]
    monkeypatch.setattr(bridges_a29, "check_equivalence", lambda *a, **k: bridges_a29.EquivalenceReport("not equivalent", 0.0))
    with pytest.raises(VerificationError):
        zx_simplify(w)


# ------------------------------------------------------------------------- Q#
def test_qsharp_source():
    text = to_qsharp(looping())
    assert "operation Main()" in text and "while" in text and 'fail "loop bound reached"' in text
    with pytest.raises(UnboundParameterError):
        to_qsharp(CircuitIR(1).rx(Parameter("a"), 0))


def test_only_generated_text_reaches_the_qsharp_compiler(monkeypatch):
    evil = 'x\n} operation Evil() : Unit { fail "evil"; } //'
    c = CircuitIR(1, 1, name=evil, metadata={"note": evil})
    c.append("H", [0], label=evil)
    c.measure(0, 0)
    assert "Evil" not in to_qsharp(c)
    with pytest.raises(ValidationError, match="plain name"):
        to_qsharp(c, name=evil)
    monkeypatch.setattr("sansqrit.bridges_a29._qsharp", lambda: pytest.fail("the compiler was called"))
    for text in ("operation Main() : Result[] { return []; }", "OPENQASM 3.0;", None, 5):
        with pytest.raises(SansqritError):
            run_qsharp(text)


@needs("qsharp")
def test_qsharp_compiles_and_samples_the_same_distribution():
    c = random_circuit(4, 14, 3, measure=[1, 0, 3, 2])
    exact = probabilities(c)
    chance = sum(math.sqrt(2 * p * (1 - p) / math.pi / 4000) for p in exact.values()) / 2
    assert distance(exact, shares(run_qsharp(c, shots=4000, seed=1)["counts"])) < 4 * chance
    for p in (looping(), branching()):
        assert distance(probabilities(p), shares(run_qsharp(p, shots=20_000, seed=2)["counts"])) < 0.02
    with pytest.raises(ResourceLimitExceeded):
        run_qsharp(CircuitIR(30, 1).measure(0, 0))


def test_missing_programs_are_named():
    c = CircuitIR(1, 1).h(0)
    for name, extra, call in (("pytket", "pytket", lambda: to_pytket(c)), ("pyzx", "pyzx", lambda: to_pyzx(c)), ("mqt.qcec", "qcec", lambda: check_equivalence(c, c)),
                              ("qsharp", "qsharp", lambda: run_qsharp(CircuitIR(1, 1).measure(0, 0))), ("pyqir", "qir", lambda: verify_qir(to_qir(CircuitIR(1, 1).measure(0, 0))))):
        if not installed(name):
            with pytest.raises(FeatureNotAvailableError, match=rf"sansqrit\[{extra}\]"):
                call()
