import math

import numpy as np
import pytest

from sansqrit.errors import ResourceLimitExceeded, UnboundParameterError, ValidationError
from sansqrit.quantum import (CircuitIR, Estimator, Parameter, ParameterVector, PauliSum, Sampler, bell_circuit,
                              circuit_unitary, equivalent, finite_difference_gradient, ghz_circuit,
                              h2_hamiltonian_sto3g, hardware_efficient_ansatz, minimize, parameter_shift_gradient,
                              parse_expression, parse_qasm, qaoa_maxcut, qft_circuit, vqe)
from sansqrit.quantum import textbook as tb
from sansqrit.quantum.optimizers import OptimizerState


def test_bell_and_ghz_probabilities():
    assert bell_circuit().probabilities() == pytest.approx({"00": 0.5, "11": 0.5})
    p = ghz_circuit(4).probabilities()
    assert set(p) == {"0000", "1111"}


def test_qft_equals_dft_and_inverse_is_identity():
    n = 3
    u = qft_circuit(n).unitary_matrix()
    F = np.array([[np.exp(2j * np.pi * j * k / 2 ** n) for k in range(2 ** n)] for j in range(2 ** n)]) / math.sqrt(2 ** n)
    assert np.allclose(u, F)
    assert equivalent(qft_circuit(4).compose(qft_circuit(4).inverse()), CircuitIR(4))


def test_bit_ordering_little_endian():
    c = CircuitIR(3).x(0)
    assert c.probabilities() == {"001": 1.0}


def test_symbolic_parameters_bind_partial_and_serialise():
    t, p = Parameter("theta"), Parameter("phi")
    c = CircuitIR(2).rx(2 * t + math.pi / 4, 0).ry(p, 1).cx(0, 1)
    assert [x.name for x in c.parameters] == ["phi", "theta"]
    half = c.bind({"theta": 0.3})
    assert [x.name for x in half.parameters] == ["phi"]
    with pytest.raises(UnboundParameterError):
        half.statevector()
    again = CircuitIR.from_json(c.to_json())
    assert np.allclose(again.bind({"theta": 0.3, "phi": 1.1}).statevector(), c.bind({"theta": 0.3, "phi": 1.1}).statevector())
    assert len(c.parameters) == 2  # template unchanged by bind


def test_shared_parameter_identity_after_round_trip():
    t = Parameter("t")
    c = CircuitIR(1).rx(t, 0).rz(t, 0)
    back = CircuitIR.from_json(c.to_json())
    assert back.num_parameters == 1


def test_expression_parser_is_safe():
    e = parse_expression("2*theta + pi/4")
    assert e.bind({next(iter(e.parameters)): 1.0}) == pytest.approx(2 + math.pi / 4)
    with pytest.raises(ValidationError):
        parse_expression("__import__('os').system('echo hi')")
    with pytest.raises(ValidationError):
        parse_expression("theta.real")


def test_rejects_bad_circuits():
    with pytest.raises(ValidationError):
        CircuitIR(2).cx(0, 0)
    with pytest.raises(ValidationError):
        CircuitIR(2).h(5)
    with pytest.raises(ValidationError):
        CircuitIR(1).rx(float("nan"), 0)
    with pytest.raises(ValidationError):
        CircuitIR(1).unitary(np.array([[1, 1], [0, 1]]), [0])


def test_qasm2_and_qasm3_round_trip():
    q = qft_circuit(3)
    assert equivalent(parse_qasm(q.to_qasm2()), q)
    t = Parameter("theta")
    c = CircuitIR(2, 2).rx(2 * t, 0).cx(0, 1).measure([0, 1], [0, 1]).x(1, condition=(0, 1))
    back = parse_qasm(c.to_qasm3())
    assert [p.name for p in back.parameters] == ["theta"]
    assert back.instructions[-1].condition == (0, 1)


def test_qasm_strictness():
    with pytest.raises(ValidationError):
        parse_qasm('OPENQASM 2.0; include "other.inc"; qreg q[1];')
    with pytest.raises(ValidationError):
        parse_qasm('OPENQASM 2.0; qreg q[1]; gate foo a { x a; } foo q[0];')
    with pytest.raises(ValidationError):
        CircuitIR(1).rx(Parameter("a"), 0).to_qasm2()


def test_estimator_exact_and_sampled():
    b = bell_circuit()
    est = Estimator(seed=3)
    zz = PauliSum(2, {"ZZ": 1.0}); xx = PauliSum(2, {"XX": 1.0})
    assert est.run(b, zz).values[0] == pytest.approx(1.0)
    assert est.run(b, xx).values[0] == pytest.approx(1.0)
    r = est.run(b, PauliSum(2, {"ZI": 0.5, "XX": 0.25}), shots=4000)
    assert abs(r.values[0] - 0.25) < 5 * r.std_errors[0] + 1e-9


def test_non_hermitian_observable_rejected():
    with pytest.raises(ValidationError):
        PauliSum(1, {"Z": 1j})


def test_sampler_counts_and_mid_circuit_measurement():
    res = Sampler(seed=1).run(bell_circuit(), shots=2000)
    c = res.counts[0]
    assert set(c) <= {"00", "11"} and abs(c.get("00", 0) / 2000 - 0.5) < 0.05
    tel = tb.teleport_state([0.6, 0.8j], seed=2)
    assert tel.answer == pytest.approx(1.0)


def test_parameter_shift_matches_analytic_and_finite_difference():
    t = Parameter("t")
    g = parameter_shift_gradient(CircuitIR(1).rx(t, 0), PauliSum(1, {"Z": 1}), [0.7])
    assert g.gradient[0] == pytest.approx(-math.sin(0.7), abs=1e-9)
    c = CircuitIR(2).rx(2 * t + math.pi / 4, 0).ry(t, 1).cx(0, 1).rz(t * t, 1).rzz(3 * t, 0, 1)
    obs = PauliSum(2, {"ZZ": 1.0, "XI": 0.5, "IY": -0.3})
    ps = parameter_shift_gradient(c, obs, [0.37])
    fd = finite_difference_gradient(c, obs, [0.37])
    assert ps.method == "parameter_shift"
    assert ps.gradient == pytest.approx(fd.gradient, abs=1e-6)


def test_vqe_h2_reaches_exact_ground_energy():
    H = h2_hamiltonian_sto3g()
    r = vqe(H, hardware_efficient_ansatz(2, 1), seed=0)
    assert r.exact_energy == pytest.approx(-1.857275, abs=1e-5)
    assert r.error < 1e-4 and r.converged


def test_qaoa_maxcut_ring_finds_optimum():
    r = qaoa_maxcut(4, [(0, 1), (1, 2), (2, 3), (3, 0)], p=2, seed=1)
    assert r.best_cost == pytest.approx(r.exact_optimum)


def test_optimizer_resume_matches_unbroken_run():
    f = lambda x: float(np.sum((x - 1.5) ** 2))
    g = lambda x: 2 * (x - 1.5)
    full = minimize(f, [0.0, 0.0], method="adam", jac=g, maxiter=40, learning_rate=0.1, tol=0)
    part = minimize(f, [0.0, 0.0], method="adam", jac=g, maxiter=20, learning_rate=0.1, tol=0)
    st = OptimizerState.from_json(OptimizerState(**part.state).to_json())
    rest = minimize(f, [0.0, 0.0], method="adam", jac=g, maxiter=40, learning_rate=0.1, tol=0, state=st)
    assert np.allclose(full.x, rest.x)


@pytest.mark.parametrize("secret", ["1", "101", "0110", "11111"])
def test_bernstein_vazirani_from_samples(secret):
    assert tb.bernstein_vazirani(secret, seed=4).answer == secret


@pytest.mark.parametrize("secret", ["000", "011", "110", "1011"])
def test_simon_from_samples(secret):
    assert tb.simon(secret, seed=5).answer == secret


def test_grover_and_counting_and_qpe():
    r = tb.grover_search(4, [9], seed=1)
    assert r.answer == 9 and r.success_probability > 0.9
    assert tb.quantum_counting(4, [1, 2, 3], 6, seed=1).answer == 3
    U = np.diag([1, np.exp(2j * np.pi * 0.3125)])
    assert tb.phase_estimation(U, [0, 1], 5, seed=1).answer == pytest.approx(0.3125)
    assert tb.iterative_phase_estimation(U, [0, 1], 5, seed=1).answer == pytest.approx(0.3125)
    assert tb.deutsch_jozsa(3, "constant").answer == "constant"
    assert tb.deutsch_jozsa(3, "balanced").answer == "balanced"


def test_swap_and_hadamard_tests_statistical():
    s = tb.swap_test([1, 1j], [1, 0], shots=20000, seed=3)
    assert abs(s.answer - 0.5) < 0.03
    v = np.array([0.6, 0.8])
    U = np.array([[0, 1], [1, 0]])
    h = tb.hadamard_test(U, v, shots=20000, seed=2)
    assert abs(h.answer - h.details["exact"]) < 0.03


def test_superdense_coding_all_messages():
    for b1 in (0, 1):
        for b0 in (0, 1):
            assert tb.superdense_coding(b1, b0).answer == (b1, b0)


def test_bb84_detects_eavesdropper():
    assert tb.bb84(64, seed=1).answer == 0.0
    assert tb.bb84(400, eavesdropper=True, seed=1).answer > 0.1


def test_resource_refusal_before_allocation():
    from sansqrit.quantum.simulator import StatevectorSimulator
    with pytest.raises(ResourceLimitExceeded) as e:
        StatevectorSimulator(max_qubits=20).statevector(CircuitIR(40).h(0))
    assert "alternatives" in e.value.details
    with pytest.raises(ResourceLimitExceeded):
        circuit_unitary(CircuitIR(13))


def test_parameter_vector_and_sweep():
    v = ParameterVector("w", 3)
    c = CircuitIR(1)
    for p in v:
        c.ry(p, 0)
    sweeps = c.sweep({"w[0]": [0, 1], "w[1]": [0.5], "w[2]": [0.0, 0.2]})
    assert len(sweeps) == 4 and all(s.is_bound() for s in sweeps)


def test_legacy_migration_round_trip():
    from sansqrit.circuit import Circuit
    legacy = Circuit(3).H(0).CNOT(0, 1).add("Rz", 2, params=(0.3,))
    ir = CircuitIR.from_legacy(legacy)
    assert ir.to_legacy().operations == legacy.operations


def test_quantum_kernel_classifier_separates_simple_data():
    from sansqrit.quantum import QuantumKernelClassifier
    X = [[0.1, 0.1], [0.2, 0.1], [2.8, 2.9], [3.0, 2.7]]
    y = [0, 0, 1, 1]
    clf = QuantumKernelClassifier().fit(X, y)
    assert clf.score(X, y) == 1.0
