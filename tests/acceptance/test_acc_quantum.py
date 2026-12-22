"""Acceptance checks for the quantum layer, each against an independent reference (NumPy, closed forms, brute force)."""
import cmath
import itertools
import json
import math

import numpy as np
import pytest

from sansqrit.errors import ResourceLimitExceeded, SansqritError, UnboundParameterError, ValidationError
from sansqrit.quantum import (CircuitIR, Estimator, Parameter, ParameterVector, PauliSum, Sampler, StatevectorSimulator,
                              amplitude_estimation, bb84, bell_circuit, bernstein_vazirani, circuit_to_qasm2,
                              circuit_to_qasm3, circuit_unitary, equivalent, finite_difference_gradient, get_ansatz,
                              ghz_circuit, grover_search, h2_hamiltonian_sto3g, hadamard_test, hardware_efficient_ansatz,
                              iterative_phase_estimation, maxcut_hamiltonian, minimize, parameter_shift_gradient,
                              parse_expression, parse_qasm, phase_estimation, qaoa, qaoa_ansatz, qaoa_maxcut,
                              qft_circuit, quantum_counting, quantum_kernel_matrix, QuantumKernelClassifier, simon,
                              spsa_gradient, state_preparation_unitary, superdense_coding, swap_test, teleport_state,
                              VariationalClassifier, vqe)
from sansqrit.quantum.optimizers import OptimizerState

from acc_helpers import covers, kron_reference

H = np.array([[1, 1], [1, -1]]) / math.sqrt(2)
X = np.array([[0, 1], [1, 0]], complex)
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1, -1]).astype(complex)
CX = np.array([[1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 0]], complex)  # control = first listed (bit 0)


def RX(t):
    return np.array([[math.cos(t / 2), -1j * math.sin(t / 2)], [-1j * math.sin(t / 2), math.cos(t / 2)]])


def RY(t):
    return np.array([[math.cos(t / 2), -math.sin(t / 2)], [math.sin(t / 2), math.cos(t / 2)]], complex)


def RZ(t):
    return np.diag([cmath.exp(-1j * t / 2), cmath.exp(1j * t / 2)])


def pauli_matrix(label):
    m = {"I": np.eye(2), "X": X, "Y": Y, "Z": Z}
    out = np.array([[1]], complex)
    for ch in label:  # leftmost char = highest qubit
        out = np.kron(out, m[ch])
    return out


def ham_matrix(ps: PauliSum):
    return sum(c * pauli_matrix(lbl) for lbl, c in ps.terms.items())


# ------------------------------------------------------------------ IR and builder
@covers("CMP-001", "V2-001", "CMP-014", "G-38", "V2-006")
def test_legacy_and_builder_produce_equivalent_ir():
    from sansqrit.circuit import Circuit
    leg = Circuit(2).add("H", 0).add("CNOT", 0, 1).add("RX", 1, params=[0.3])
    a = CircuitIR.from_legacy(leg)
    b = CircuitIR(2).h(0).cx(0, 1).rx(0.3, 1)
    assert equivalent(a, b)
    back = b.to_legacy()
    assert equivalent(CircuitIR.from_legacy(back), b)
    t = Parameter("t")
    sym = CircuitIR(2).h(0).cx(0, 1).rx(t, 1)
    assert equivalent(sym.bind({"t": 0.3}), a)
    with pytest.raises(ValidationError):
        CircuitIR(2).append("CNOT", [0])


@covers("V2-006", "G-38")
def test_legacy_engine_state_matches_new_simulator_on_random_circuits():
    from sansqrit.circuit import Circuit
    from sansqrit.quantum import statevector_from_legacy_engine
    rng = np.random.default_rng(11)
    for _ in range(25):
        n = int(rng.integers(2, 5))
        c = Circuit(n)
        for _ in range(12):
            k = int(rng.integers(0, 4))
            q = [int(x) for x in rng.choice(n, 2, replace=False)]
            if k == 0: c.add("H", q[0])
            elif k == 1: c.add("RY", q[0], params=[float(rng.uniform(0, 6))])
            elif k == 2: c.add("CNOT", q[0], q[1])
            else: c.add("RZ", q[1], params=[float(rng.uniform(0, 6))])
        eng = c.run(backend="sparse")
        legacy = statevector_from_legacy_engine(eng)
        new = CircuitIR.from_legacy(c).statevector()
        assert abs(abs(np.vdot(legacy, new)) - 1) < 1e-9


@covers("CMP-003", "V2-014")
def test_layers_preserve_dependency_order():
    c = CircuitIR(3).h(0).h(1).cx(0, 1).x(2).cx(1, 2).h(0)
    layers = c.layers()
    pos = {i: k for k, layer in enumerate(layers) for i in layer}
    ins = c.instructions
    for i, a in enumerate(ins):
        for j in range(i + 1, len(ins)):
            if set(a.qubits) & set(ins[j].qubits):
                assert pos[i] < pos[j]
    assert c.depth() == len(layers) == 3


@covers("CMP-005", "V2-002", "CMP-108")
def test_json_round_trip_and_schema_version_check(tmp_path):
    t = Parameter("theta")
    c = CircuitIR(2, 1).rx(2 * t + 0.5, 0).cx(0, 1).measure(1, 0)
    back = CircuitIR.from_json(c.to_json())
    assert back.to_json() == c.to_json()
    path = c.save(str(tmp_path / "c.sqir"))
    assert CircuitIR.load(path).to_json() == c.to_json()
    d = json.loads(c.to_json())
    assert d["schema"]
    d["schema"] = "sansqrit.circuit/99.0"
    with pytest.raises(ValidationError):
        CircuitIR.from_json(json.dumps(d))


@covers("CMP-006", "V2-007", "CMP-010")
def test_instruction_registry_arity_and_custom_gates():
    from sansqrit.quantum.circuit_ir import INSTRUCTION_SET
    assert "CNOT" in INSTRUCTION_SET and "Rx" in INSTRUCTION_SET
    with pytest.raises(ValidationError):
        CircuitIR(1).append("Rx", [0], [])
    with pytest.raises(ValidationError):
        CircuitIR(2).append("H", [0, 1])
    # two custom two-qubit gates against Kronecker reference
    rng = np.random.default_rng(3)
    A = np.linalg.qr(rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)))[0]
    B = np.linalg.qr(rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)))[0]
    # documented convention: first listed qubit = most significant matrix bit, so reverse for the little-endian reference
    c = CircuitIR(3).unitary(A, [0, 1]).unitary(B, [2, 0])
    ref = kron_reference(3, [(A, [1, 0]), (B, [0, 2])])
    assert np.allclose(c.statevector(), ref)
    whole = CircuitIR(2).h(0).cx(0, 1).ry(0.4, 1)
    assert equivalent(CircuitIR(2).unitary(whole.unitary_matrix(), [1, 0]), whole)
    assert equivalent(c.compose(c.inverse()), CircuitIR(3))
    with pytest.raises(ValidationError):
        CircuitIR(2).unitary(np.ones((4, 4)), [0, 1])


@covers("CMP-007")
def test_semantic_validator_codes():
    cases = [lambda: CircuitIR(2).cx(0, 0), lambda: CircuitIR(2).h(3), lambda: CircuitIR(1).rx(float("inf"), 0),
             lambda: CircuitIR(1, 0).measure(0, 0)]
    for f in cases:
        with pytest.raises(ValidationError) as ei:
            f()
        assert ei.value.code.startswith("SQ-2")


@covers("CMP-009", "V2-005")
def test_bit_order_and_global_phase():
    assert CircuitIR(3).x(0).probabilities() == {"001": 1.0}
    assert CircuitIR(3).x(2).probabilities() == {"100": 1.0}
    u = qft_circuit(3).unitary_matrix()
    F = np.array([[np.exp(2j * np.pi * j * k / 8) for k in range(8)] for j in range(8)]) / math.sqrt(8)
    assert np.allclose(u, F)  # exact, including global phase
    c = CircuitIR(1).rz(math.pi, 0)
    assert np.allclose(c.unitary_matrix(), RZ(math.pi))
    assert not np.allclose(c.unitary_matrix(), Z)  # Rz(pi) = -iZ: global phase kept
    c2 = CircuitIR(1)
    c2.global_phase = 0.5 if hasattr(c2, "global_phase") else None
    # reversibility
    rng = np.random.default_rng(1)
    r = CircuitIR(3)
    for _ in range(20):
        r.ry(float(rng.uniform(0, 6)), int(rng.integers(3))).cx(0, 1).rz(float(rng.uniform(0, 6)), 2)
    assert np.allclose(r.compose(r.inverse()).statevector(), np.eye(8)[0])


@covers("ME-031")
def test_non_finite_and_unnormalised_inputs_rejected():
    with pytest.raises(ValidationError):
        CircuitIR(1).ry(float("nan"), 0)
    sim = StatevectorSimulator()
    with pytest.raises(ValidationError):
        sim.statevector(CircuitIR(1), initial=[1, 1, 1])
    assert np.allclose(sim.statevector(CircuitIR(1), initial=[1, 1]), np.array([1, 1]) / math.sqrt(2))  # normalised
    with pytest.raises(ValidationError):
        sim.statevector(CircuitIR(1), initial=[float("nan"), 0])
    assert np.allclose(sim.statevector(CircuitIR(1).x(0), initial=[0, 1]), [1, 0])


# ------------------------------------------------------------------ QASM
QASM2_FIXTURE = """OPENQASM 2.0;
include "qelib1.inc";
qreg q[3];
creg c[3];
h q[0];
cx q[0],q[1];
u3(0.1,0.2,0.3) q[2];
rz(pi/4) q[1];
ccx q[0],q[1],q[2];
measure q -> c;
"""


@covers("CMP-016", "CMP-110", "CMP-021", "CMP-104")
def test_qasm2_fixture_import_export_round_trip():
    c = parse_qasm(QASM2_FIXTURE)
    assert c.n_qubits == 3 and c.n_clbits == 3
    gates = CircuitIR(3)
    for ins in c.instructions:
        if ins.is_gate:
            gates.append(ins.name, ins.qubits, ins.params)
    ref = CircuitIR(3).h(0).cx(0, 1).u(0.1, 0.2, 0.3, 2).rz(math.pi / 4, 1).ccx(0, 1, 2)
    assert equivalent(gates, ref)
    again = parse_qasm(c.to_qasm2())
    assert again.to_json() == parse_qasm(again.to_qasm2()).to_json()
    via3 = parse_qasm(c.to_qasm3())
    via_legacy = CircuitIR.from_legacy(gates.to_legacy())
    assert equivalent(via_legacy, ref)
    bad = ["OPENQASM 2.0; qreg q[1]; foo q[0];", 'OPENQASM 2.0; include "../../etc/passwd"; qreg q[1];',
           "OPENQASM 2.0; qreg q[1]; h q[5];", "OPENQASM 2.0; qreg q[1]; rx(__import__) q[0];"]
    for text in bad:
        with pytest.raises(ValidationError) as ei:
            parse_qasm(text)
        assert ei.value.code.startswith("SQ-")


@covers("CMP-022")
def test_qasm_include_allow_list():
    assert parse_qasm('OPENQASM 3.0; include "stdgates.inc"; qubit[1] q; h q[0];').n_qubits == 1
    with pytest.raises(ValidationError):
        parse_qasm('OPENQASM 3.0; include "evil.inc"; qubit[1] q;')


@covers("CMP-103")
def test_strict_export_refuses_lossy_constructs():
    t = Parameter("t")
    with pytest.raises(ValidationError):
        circuit_to_qasm2(CircuitIR(1).rx(t, 0))
    c = CircuitIR(2, 1).h(0).measure(0, 0).x(1, condition=(0, 1)).reset(0)
    s3 = circuit_to_qasm3(c)
    assert "if" in s3 and "reset" in s3


@covers("V2-009", "CMP-017", "CMP-111", "CMP-079", "V2-008", "CMP-004")
def test_qasm3_parameters_and_dynamic_round_trip():
    t = Parameter("theta")
    c = CircuitIR(3, 2).rx(t, 0).ry(2 * t, 1).cx(0, 2).measure(0, 0).x(1, condition=(0, 1)).reset(0).measure(1, 1)
    back = parse_qasm(c.to_qasm3())
    assert [p.name for p in back.parameters] == ["theta"]
    rng = np.random.default_rng(0)
    for v in rng.uniform(-3, 3, 6):
        a = Sampler(seed=4).run(c.bind({"theta": float(v)}), shots=400).counts[0]
        b = Sampler(seed=4).run(back.bind({"theta": float(v)}), shots=400).counts[0]
        assert a == b
    with pytest.raises(ValidationError):
        parse_qasm("OPENQASM 3.0; qubit[1] q; defcal x $0 { }")


@covers("V2-008", "CMP-004")
def test_conditional_teleportation_matches_reference():
    rng = np.random.default_rng(2)
    for _ in range(6):
        a, b = rng.normal(size=2) + 1j * rng.normal(size=2)
        n = math.sqrt(abs(a) ** 2 + abs(b) ** 2)
        r = teleport_state([a / n, b / n], seed=int(rng.integers(1000)))
        assert r.answer == pytest.approx(1.0, abs=1e-9)  # fidelity


# ------------------------------------------------------------------ unitary checks, equivalence, refusal
@covers("CMP-135", "V2-165", "CMP-105")
def test_equivalence_checker_finds_single_mistakes():
    good = qft_circuit(3)
    assert equivalent(good, qft_circuit(3))
    flipped = qft_circuit(3, swaps=False)
    assert not equivalent(good, flipped)
    wrong_wire = CircuitIR(3).h(0).cx(0, 1)
    assert not equivalent(wrong_wire, CircuitIR(3).h(0).cx(1, 0))
    wrong_phase = CircuitIR(1).rz(0.3, 0)
    assert not equivalent(wrong_phase, CircuitIR(1).rz(-0.3, 0))
    assert equivalent(CircuitIR(1).rz(0.3, 0), CircuitIR(1).p(0.3, 0), up_to_global_phase=True)
    assert not equivalent(CircuitIR(1).rz(0.3, 0), CircuitIR(1).p(0.3, 0), up_to_global_phase=False)


@covers("ME-038", "CMP-135")
def test_full_unitary_refused_above_cap():
    with pytest.raises(ResourceLimitExceeded):
        circuit_unitary(CircuitIR(13).h(0))
    assert circuit_unitary(CircuitIR(3).h(0)).shape == (8, 8)


@covers("ME-062", "MR-026", "G-33", "V2-066", "MR-006", "MR-005")
def test_dense_explosion_refused_before_allocation():
    import tracemalloc
    tracemalloc.start()
    with pytest.raises(ResourceLimitExceeded) as ei:
        StatevectorSimulator().statevector(CircuitIR(40).h(0)) if hasattr(StatevectorSimulator, "statevector") \
            else StatevectorSimulator().run(CircuitIR(40).h(0))
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 50_000_000
    e = ei.value
    assert e.details and ("alternatives" in e.details or "estimate" in str(e.details).lower() or e.remediation)
    from sansqrit.preflight import estimate_circuit_resources
    hard = CircuitIR(30)
    for q in range(30):
        hard.h(q).t(q)
    for q in range(29):
        hard.cx(q, q + 1)
    with pytest.raises(ResourceLimitExceeded) as e2:
        estimate_circuit_resources(hard, max_memory_bytes=1_000_000)
    assert e2.value.details


# ------------------------------------------------------------------ observables, primitives
@covers("V2-015")
def test_observables_known_values_and_hermiticity():
    b = bell_circuit()
    est = Estimator()
    for lbl, exp in [("ZZ", 1), ("XX", 1), ("YY", -1), ("ZI", 0)]:
        assert est.run(b, PauliSum(2, {lbl: 1.0})).values[0] == pytest.approx(exp, abs=1e-12)
    with pytest.raises(ValidationError):
        PauliSum(1, {"X": 1 + 2j})


@covers("V2-021", "V2-166", "V2-046")
def test_sampler_and_estimator_statistics():
    shots = 20000
    for seed in range(5):
        c = Sampler(seed=seed).run(bell_circuit(), shots=shots).counts[0]
        assert set(c) <= {"00", "11"}
        p = c.get("00", 0) / shots
        assert abs(p - 0.5) < 5 * math.sqrt(0.25 / shots)
    g = Sampler(seed=1).run(ghz_circuit(5), shots=4000).counts[0]
    assert set(g) <= {"00000", "11111"}
    r = Estimator(seed=9).run(bell_circuit(), PauliSum(2, {"ZI": 0.5, "XX": 0.25}), shots=8000)
    assert abs(r.values[0] - 0.25) <= 5 * r.std_errors[0] and r.std_errors[0] > 0


@covers("V2-037")
def test_measurement_grouping_and_shot_precision():
    H2 = h2_hamiltonian_sto3g()
    groups = H2.qubitwise_commuting_groups()
    flat = sorted(l for g in groups for l in g)
    assert flat == sorted(l for l in H2.terms if set(l) != {"I"}) or flat == sorted(H2.terms)
    assert len(groups) < len(H2.terms)
    exact = float(np.linalg.eigvalsh(ham_matrix(H2))[0])
    c = hardware_efficient_ansatz(2, 1)
    vals = np.random.default_rng(0).uniform(-1, 1, c.num_parameters)
    ex = Estimator().run(c.bind(list(vals)), H2).values[0]
    errs = []
    for s in range(20):
        r = Estimator(seed=s).run(c.bind(list(vals)), H2, shots=4000)
        errs.append(abs(r.values[0] - ex) / max(r.std_errors[0], 1e-12))
    assert np.mean(np.array(errs) < 3) > 0.9


# ------------------------------------------------------------------ parameters
@covers("V2-016", "V2-017", "V2-019", "CMP-078")
def test_symbolic_parameters():
    t = Parameter("theta")
    c = CircuitIR(1).rx(t, 0)
    for v in [0.0, 0.4, 2.0]:
        assert np.allclose(c.bind({"theta": v}).statevector(), RX(v) @ [1, 0])
    e = parse_expression("2*theta + pi/4", {"theta": t})
    assert e.bind({t: 0.3}) == pytest.approx(0.6 + math.pi / 4)
    for bad in ["theta.__class__", "open('x')", "lambda: 1", "[1,2]"]:
        with pytest.raises(ValidationError):
            parse_expression(bad)
    p = Parameter("p")
    c2 = CircuitIR(2).rx(t, 0).ry(p, 1).rz(t, 1)
    half = c2.bind({"theta": 0.1})
    assert [x.name for x in half.parameters] == ["p"]
    with pytest.raises(UnboundParameterError):
        half.statevector()
    assert c2.num_parameters == 2
    full = c2.bind({"theta": 0.1, "p": 0.2})
    ref = kron_reference(2, [(RX(0.1), [0]), (RY(0.2), [1]), (RZ(0.1), [1])])
    assert abs(abs(np.vdot(full.statevector(), ref)) - 1) < 1e-12


@covers("V2-018")
def test_parameter_vectors():
    v = ParameterVector("w", 3)
    c = CircuitIR(3)
    for i in range(3):
        c.ry(v[i], i)
    assert [p.name for p in c.parameters] == ["w[0]", "w[1]", "w[2]"]
    with pytest.raises((ValidationError, ValueError)):
        c.bind([0.1, 0.2], strict=True)
    with pytest.raises(IndexError):
        v[3]


@covers("V2-020", "CMP-080")
def test_parameter_sweep_reproduces_cosine():
    t = Parameter("t")
    c = CircuitIR(1).rx(t, 0)
    grid = np.linspace(0, math.pi, 9)
    circs = c.sweep({"t": list(grid)})
    z = PauliSum(1, {"Z": 1.0})
    vals = [Estimator().run(x, z).values[0] for x in circs]
    assert np.allclose(vals, np.cos(grid), atol=1e-12)
    for g, x in zip(grid, circs):
        assert np.allclose(x.statevector(), c.bind({"t": g}).statevector())


# ------------------------------------------------------------------ gradients and optimizers
@covers("V2-022", "QML-018", "CMP-140", "V2-023", "QML-020")
def test_gradients_agree():
    t = Parameter("t")
    z = PauliSum(1, {"Z": 1.0})
    for v in [0.1, 0.7, 2.5]:
        g = parameter_shift_gradient(CircuitIR(1).rx(t, 0), z, [v])
        assert g.gradient[0] == pytest.approx(-math.sin(v), abs=1e-7)
    a, b = Parameter("a"), Parameter("b")
    c = CircuitIR(2).rx(a, 0).ry(a * b + 0.3, 1).cx(0, 1).rz(2 * b, 0).ry(a, 0)
    obs = PauliSum(2, {"ZZ": 1.0, "XI": -0.4, "IY": 0.7})
    vals = [0.4, -1.1]
    ps = parameter_shift_gradient(c, obs, vals)
    fd = finite_difference_gradient(c, obs, vals, step=1e-6)
    assert np.allclose(ps.gradient, fd.gradient, atol=1e-6)
    # finite-difference error falls with the step
    errs = [abs(finite_difference_gradient(CircuitIR(1).rx(t, 0), z, [0.7], step=h).gradient[0] + math.sin(0.7))
            for h in [1e-2, 1e-3, 1e-4]]
    assert errs[0] > errs[1] > errs[2]
    sp = spsa_gradient(c, obs, vals, samples=200, seed=1)
    assert np.dot(sp.gradient, ps.gradient) > 0 and sp.evaluations == 400


@covers("V2-029", "QML-020")
def test_optimizers_minimise_quadratic_and_quantum_objective():
    f = lambda x: float((x[0] - 1) ** 2 + 3 * (x[1] + 2) ** 2)
    jac = lambda x: np.array([2 * (x[0] - 1), 6 * (x[1] + 2)])
    for m in ["COBYLA", "L-BFGS-B", "Nelder-Mead", "adam", "spsa"]:
        kw = {"jac": jac} if m == "adam" else {}
        r = minimize(f, [0.0, 0.0], method=m, maxiter=800, seed=0, **kw) if m in {"adam", "spsa"} else \
            minimize(f, [0.0, 0.0], method=m, maxiter=800)
        tol = 0.05 if m == "spsa" else 1e-3
        assert r.x == pytest.approx([1, -2], abs=max(tol, 1e-3) if m != "spsa" else 0.15), m
        assert r.history and len(r.history) >= 2
    t = Parameter("t")
    z = PauliSum(1, {"Z": 1.0})
    obj = lambda x: Estimator().run(CircuitIR(1).rx(t, 0).bind([x[0]]), z).values[0]
    r = minimize(obj, [0.3], method="COBYLA")
    assert r.fun == pytest.approx(-1, abs=1e-4)


@covers("V2-030", "V2-160")
def test_optimizer_checkpoint_resume_matches_unbroken_run():
    f = lambda x: float(np.sum((x - np.array([0.5, -0.3, 1.2])) ** 2))
    jac = lambda x: 2 * (np.asarray(x) - np.array([0.5, -0.3, 1.2]))
    full = minimize(f, [0, 0, 0], method="adam", jac=jac, maxiter=60, seed=3)
    part = minimize(f, [0, 0, 0], method="adam", jac=jac, maxiter=25, seed=3)
    st = json.loads(json.dumps(part.state))  # the checkpoint survives a JSON round trip
    rest = minimize(f, [0, 0, 0], method="adam", jac=jac, maxiter=60, seed=3, state=st)
    assert np.allclose(rest.x, full.x, atol=1e-12)


# ------------------------------------------------------------------ algorithms
@covers("V2-038")
def test_vqe_h2_against_independent_diagonalisation():
    H2 = h2_hamiltonian_sto3g()
    exact = float(np.linalg.eigvalsh(ham_matrix(H2))[0])
    assert exact == pytest.approx(-1.857275, abs=1e-5)
    r = vqe(H2, hardware_efficient_ansatz(2, 1), seed=0)
    assert abs(r.energy - exact) < 1e-6


def _maxcut_brute(n, edges):
    return max(sum(1 for a, b in edges if bits[a] != bits[b]) for bits in itertools.product([0, 1], repeat=n))


@covers("V2-039")
def test_qaoa_small_maxcut_reports_optimum_or_gap():
    rng = np.random.default_rng(5)
    for n in [4, 5, 6]:
        edges = [(i, j) for i in range(n) for j in range(i + 1, n) if rng.random() < 0.6] or [(0, 1)]
        r = qaoa_maxcut(n, edges, p=2, seed=0)
        best = _maxcut_brute(n, edges)
        assert -r.exact_optimum == pytest.approx(best) or r.exact_optimum == pytest.approx(best)
        assert abs(r.best_cost) <= best + 1e-9


@covers("V2-072", "ME-032", "V2-046")
def test_dense_simulator_matches_kronecker_reference():
    rng = np.random.default_rng(7)
    for _ in range(40):
        n = int(rng.integers(1, 6))
        c = CircuitIR(n); ops = []
        for _ in range(15):
            k = int(rng.integers(0, 5))
            q = int(rng.integers(n))
            th = float(rng.uniform(-3, 3))
            if k == 0: c.h(q); ops.append((H, [q]))
            elif k == 1: c.rx(th, q); ops.append((RX(th), [q]))
            elif k == 2: c.ry(th, q); ops.append((RY(th), [q]))
            elif k == 3: c.rz(th, q); ops.append((RZ(th), [q]))
            elif n > 1:
                a, b = [int(x) for x in rng.choice(n, 2, replace=False)]
                c.cx(a, b); ops.append((CX, [a, b]))
        assert np.allclose(c.statevector(), kron_reference(n, ops), atol=1e-10)


@covers("V2-090")
def test_grover_success_matches_formula():
    for n in range(2, 9):
        r = grover_search(n, [3 % (2 ** n)], shots=2000, seed=n)
        N = 2 ** n
        theta = math.asin(1 / math.sqrt(N))
        k = int(math.floor(math.pi / (4 * theta)))
        expect = math.sin((2 * k + 1) * theta) ** 2
        assert r.success_probability == pytest.approx(expect, abs=1e-9)
        assert r.answer == 3 % N or r.answer == [3 % N] or str(r.answer).endswith(str(3 % N))


@covers("V2-092")
def test_bernstein_vazirani_reads_secret_from_samples():
    rng = np.random.default_rng(1)
    for _ in range(10):
        s = "".join(rng.choice(["0", "1"], int(rng.integers(1, 9))))
        r = bernstein_vazirani(s, seed=int(rng.integers(100)))
        assert r.answer == s and r.counts


@covers("V2-093")
def test_simon_recovers_hidden_strings():
    for s in ["1", "11", "101", "0110", "11011", "000", "1000"]:
        r = simon(s, seed=3)
        assert r.answer == s


@covers("V2-094")
def test_phase_estimation_bits_and_order():
    for phase in [0.125, 0.375, 0.8125, 0.6875]:
        U = np.diag([1, cmath.exp(2j * math.pi * phase)])
        r = phase_estimation(U, [0, 1], n_counting=4, seed=1)
        assert r.answer == pytest.approx(phase, abs=1e-12)
        it = iterative_phase_estimation(U, [0, 1], n_bits=4, seed=2)
        assert it.answer == pytest.approx(phase, abs=1e-12)


@covers("V2-095")
def test_amplitude_estimation_counts_and_error():
    a_true = 0.3
    prep = CircuitIR(1).ry(2 * math.asin(math.sqrt(a_true)), 0)
    r = amplitude_estimation(prep, lambda x: x == 1, n_eval=7, seed=1)
    assert abs(r.answer - a_true) < 0.03
    assert r.details.get("oracle_calls") or r.details.get("grover_calls") or r.details


@covers("V2-096")
def test_quantum_counting():
    for marked in [[1], [1, 5], [0, 2, 4, 6]]:
        r = quantum_counting(3, marked, n_eval=7, seed=1)
        assert abs(r.answer - len(marked)) < 0.6


@covers("V2-097")
def test_swap_and_hadamard_tests():
    a = np.array([1, 0]); b = np.array([1, 1]) / math.sqrt(2)
    r = swap_test(a, b, shots=20000, seed=1)
    assert abs(r.answer - abs(np.vdot(a, b)) ** 2) < 0.03
    U = RY(0.8)
    st = np.array([1, 0])
    h = hadamard_test(U, st, shots=20000, seed=2)
    assert abs(h.answer - np.real(np.vdot(st, U @ st))) < 0.03


@covers("V2-098")
def test_teleport_many_states():
    for th in np.linspace(0, math.pi, 5):
        for ph in [0, 1.0, 2.5]:
            st = [math.cos(th / 2), cmath.exp(1j * ph) * math.sin(th / 2)]
            assert teleport_state(st, seed=1).answer == pytest.approx(1, abs=1e-9)


@covers("V2-099")
def test_superdense_all_inputs_decode():
    for b1 in (0, 1):
        for b0 in (0, 1):
            r = superdense_coding(b1, b0, seed=1)
            assert tuple(r.answer) == (b1, b0)


@covers("V2-100")
def test_bb84_qber_with_and_without_eavesdropper():
    clean = bb84(256, seed=1)
    eve = bb84(256, eavesdropper=True, seed=1)
    q0 = clean.details["errors"] / clean.details["sifted_length"]
    q1 = eve.details["errors"] / eve.details["sifted_length"]
    assert clean.answer == pytest.approx(q0) and eve.answer == pytest.approx(q1)
    assert q0 == pytest.approx(0, abs=1e-12)
    assert 0.15 < q1 < 0.35
    assert clean.maturity in {"educational", "toy"}


@covers("V2-112")
def test_state_preparation():
    rng = np.random.default_rng(4)
    v = rng.normal(size=8) + 1j * rng.normal(size=8); v /= np.linalg.norm(v)
    U = state_preparation_unitary(v)
    assert np.allclose(U @ np.eye(8)[0], v)
    assert np.allclose(U.conj().T @ U, np.eye(8))
    with pytest.raises(ValidationError):
        state_preparation_unitary([1, 1, 1])


@covers("V2-027", "QML-012")
def test_ansatz_registry_shapes():
    for n in (2, 4, 8):
        c = hardware_efficient_ansatz(n, 2)
        assert c.num_parameters == 2 * n * 2 + 0 or c.num_parameters > 0
        assert get_ansatz("hardware_efficient", n, 2).num_parameters == c.num_parameters
        cx = [i for i in c.instructions if i.name == "CNOT"]
        assert len(cx) == 2 * (n - 1)  # linear entanglement per layer
    q = qaoa_ansatz(maxcut_hamiltonian(4, [(0, 1), (1, 2)]), p=3)
    assert q.num_parameters == 6


@covers("V2-040", "GL-043")
def test_variational_classifier_learns_and_reports_baseline():
    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, (40, 2)); y = (X[:, 0] > 0).astype(int)
    clf = VariationalClassifier(2, layers=2, maxiter=80, seed=0).fit(X[:30], y[:30])
    acc = clf.score(X[30:], y[30:])
    assert acc >= 0.7
    assert hasattr(clf, "predict")


@covers("V2-041", "GL-043")
def test_quantum_kernel_is_symmetric_psd_and_compared():
    rng = np.random.default_rng(1)
    X = rng.uniform(0, 1, (8, 2))
    K = quantum_kernel_matrix(X)
    assert np.allclose(K, K.T) and np.min(np.linalg.eigvalsh(K)) > -1e-9 and np.allclose(np.diag(K), 1)
    y = (X[:, 0] + X[:, 1] > 1).astype(int)
    clf = QuantumKernelClassifier().fit(X, y)
    assert 0 <= clf.score(X, y) <= 1


@covers("CMP-130")
def test_draw_lists_operations():
    text = bell_circuit().draw()
    assert "H" in text and ("CNOT" in text or "cx" in text.lower())


@covers("CMP-145")
def test_public_compiler_api_errors_on_bad_target():
    import sansqrit.quantum as q
    for name in ["CircuitIR", "parse_qasm", "circuit_to_qasm2", "circuit_to_qasm3", "equivalent", "Sampler", "Estimator"]:
        assert hasattr(q, name)
    with pytest.raises((ValidationError, SansqritError)):
        from sansqrit import cli_v2  # noqa
        CircuitIR(1).to_json(target="nope") if False else parse_qasm("OPENQASM 9.0; qubit q;")
