"""Alpha 22 algorithm circuits against analytic or dense classical references."""
import math

import numpy as np
import pytest
from numpy.polynomial import chebyshev as cheb

from sansqrit.algorithms_a22 import (chebyshev_coefficients, coined_walk, continuous_walk, controlled, count_marked, counting_problem,
                                     dense_block, eigenvalue_filter, expectation_problem, gate_cost, generalized_phases,
                                     iterative_amplitude, likelihood_amplitude, monte_carlo_study, pauli_block, pauli_decomposition,
                                     qsp_phases, qubitization_walk, qubitized_energy, simulate_hamiltonian, solve_linear_qsvt,
                                     transform_eigenvalues, transform_singular_values, _sequence)
from sansqrit.errors import ResourceLimitExceeded, ValidationError
from sansqrit.quantum import CircuitIR, PauliSum
from sansqrit.synthesis_a22 import lower_to_cnot

ISING = PauliSum(2, {"ZZ": 1.0, "XI": 0.5, "IX": 0.5})
MIXED = PauliSum(2, {"ZZ": -0.7, "XI": 0.4, "YX": 0.3, "II": 0.2, "IY": -0.5})


# ------------------------------------------------------------------ encodings
def test_pauli_block_encoding_is_exact_and_costed():
    for h in (ISING, MIXED, PauliSum(1, {"Y": -2.0}), PauliSum(3, {"XYZ": 0.3, "ZIZ": -0.4, "III": 1.0, "IXI": 0.2, "YYI": 0.1})):
        b = pauli_block(h)
        assert np.allclose(b.matrix(), h.to_matrix(), atol=1e-10)
        assert b.alpha == pytest.approx(sum(abs(v) for v in h.terms.values()))
        u = b.circuit.unitary_matrix()
        assert b.hermitian and np.allclose(u @ u, np.eye(len(u)), atol=1e-9)
        cost = b.cost()
        assert cost["cnots"] == lower_to_cnot(b.circuit).count_ops()["CNOT"] if b.m > 1 else True
        assert np.allclose(lower_to_cnot(b.circuit).unitary_matrix(), u, atol=1e-8)
    with pytest.raises(ResourceLimitExceeded):
        pauli_block(PauliSum(9, {"Z" * 9: 1.0}))


def test_dense_block_encoding():
    rng = np.random.default_rng(1)
    for n in (1, 2, 3):
        a = rng.normal(size=(1 << n, 1 << n)) + 1j * rng.normal(size=(1 << n, 1 << n))
        b = dense_block(a)
        assert np.allclose(b.matrix(), a, atol=1e-7) and b.alpha == pytest.approx(np.linalg.norm(a, 2))
        assert b.cost()["cnots"] > 0
    with pytest.raises(ValidationError):
        dense_block(np.eye(2) * 2, alpha=1)


def test_controlled_circuit():
    rng = np.random.default_rng(2)
    c = CircuitIR(2).h(0).cp(0.4, 0, 1).ry(0.3, 1).swap(0, 1)
    c.global_phase = 0.7
    u = controlled(c, 2).unitary_matrix()
    want = np.block([[np.eye(4), np.zeros((4, 4))], [np.zeros((4, 4)), c.unitary_matrix()]])
    assert np.allclose(u, want, atol=1e-9)


# ------------------------------------------------------------------ signal processing
@pytest.mark.parametrize("function,degree,parity", [
    (lambda x: 0.5 * x, 1, 1), (lambda x: 0.9 * np.sin(6 * x), 25, 1), (lambda x: 0.95 * np.cos(9 * x), 32, 0),
    (lambda x: 0.8 * np.exp(-4 * np.asarray(x) ** 2), 24, 0), (lambda x: 0.9 * np.tanh(3 * np.asarray(x)), 61, 1)])
def test_phase_finding_reproduces_the_polynomial(function, degree, parity):
    c = chebyshev_coefficients(function, degree, parity=parity)
    r = qsp_phases(c)
    assert r["residual"] < 1e-9 and r["signal_queries"] == r["degree"] <= degree
    assert np.allclose(r["phases"], r["phases"][::-1])
    x = np.linspace(-1, 1, 41)
    assert np.allclose(_sequence(x, r["phases"]).imag, cheb.chebval(x, c), atol=1e-9)


def test_phase_finding_refuses_what_is_impossible():
    with pytest.raises(ValidationError, match="infeasible"):
        qsp_phases([0, 1.2])
    with pytest.raises(ValidationError, match="even or purely odd"):
        qsp_phases([0.2, 0.3])
    with pytest.raises(ValidationError):
        chebyshev_coefficients(np.exp, 10, parity=0)


def test_singular_value_transformation():
    rng = np.random.default_rng(3)
    odd = chebyshev_coefficients(lambda x: 0.9 * np.sin(3 * x), 13, parity=1)
    even = chebyshev_coefficients(lambda x: 0.9 * np.cos(4 * x), 14, parity=0)
    a = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    for block, matrix in ((dense_block(a), a), (pauli_block(MIXED), MIXED.to_matrix())):
        for c in (odd, even):
            r = transform_singular_values(block, c)
            assert r["error"] < 1e-7
            u, s, vh = np.linalg.svd(matrix / block.alpha)
            f = cheb.chebval(s, c)
            assert np.allclose(r["block"], ((u if len(c) % 2 == 0 else vh.conj().T) * f) @ vh, atol=1e-7)
            assert r["queries"] == len(np.trim_zeros(c, "b")) - 1 and r["cost"]["cnots"] > 0


def test_linear_solver():
    a = np.array([[1.0, 0.3], [0.1, 0.6]])
    r = solve_linear_qsvt(a, [1, -1], condition=2.5, precision=0.01)
    assert r["relative_error"] < 0.02 and r["relative_residual"] < 0.02 and 0 < r["success_probability"] <= 1
    loose = solve_linear_qsvt(a, [1, -1], condition=2.5, precision=0.3)
    assert loose["queries"] < r["queries"] and loose["relative_error"] > r["relative_error"]
    with pytest.raises(ValidationError, match="condition number"):
        solve_linear_qsvt(np.diag([1, 0.1]), [1, 1], condition=2)


def test_eigenvalue_filter_converges_with_degree():
    values = np.linalg.eigvalsh(ISING.to_matrix())
    start = np.ones(4) + 0.3 * np.arange(4)
    miss = []
    for degree in (10, 30, 70):
        r = eigenvalue_filter(ISING, values[0], gap=values[1] - values[0], degree=degree, state=start)
        miss.append(r["infidelity"])
        assert r["queries"] == degree
        # Everything outside the target eigenspace is damped by at least the Chebyshev bound.
        assert r["infidelity"] <= (r["suppression"] ** 2) * (1 / r["input_overlap"]) + 1e-9
    assert r["success_probability"] == pytest.approx(0.95 ** 2 * r["input_overlap"], rel=0.01)
    assert miss[0] > miss[1] > miss[2] and miss[2] < 1e-4
    with pytest.raises(ValidationError):
        eigenvalue_filter(ISING, 9.0, gap=0.5, degree=6, state=start)


# ------------------------------------------------------------------ qubitization
def test_walk_spectrum_is_arccos_of_the_energies():
    for h in (ISING, MIXED):
        b = pauli_block(h)
        phases = np.angle(np.linalg.eigvals(qubitization_walk(b).unitary_matrix()))
        for e in np.linalg.eigvalsh(h.to_matrix()):
            t = math.acos(e / b.alpha)
            assert np.abs(phases - t).min() < 1e-7 and np.abs(phases + t).min() < 1e-7
        w = qubitization_walk(b).unitary_matrix()
        c = qubitization_walk(b, control=b.n + b.m).unitary_matrix()
        assert np.allclose(c[len(w):, len(w):], w, atol=1e-8) and np.allclose(c[:len(w), :len(w)], np.eye(len(w)), atol=1e-8)


def test_walk_phase_estimation():
    values, vectors = np.linalg.eigh(ISING.to_matrix())
    errors = []
    for bits in (4, 7):
        r = qubitized_energy(ISING, bits, vectors[:, 0])
        errors.append(abs(r["energy"] - values[0]))
        assert errors[-1] <= r["resolution"] and sum(r["distribution"].values()) == pytest.approx(1)
        assert r["walk_queries"] == 2 ** bits - 1 and r["cnots"] > 0
    assert errors[1] <= errors[0] and errors[1] < 0.06


def test_generalized_phases_against_direct_products():
    from sansqrit.algorithms_a22 import _rotation
    rng = np.random.default_rng(4)
    p = rng.normal(size=9) + 1j * rng.normal(size=9)
    p *= 0.9 / np.abs(np.fft.fft(p, 4096)).max()
    a = generalized_phases(p)
    for w in np.exp(1j * rng.uniform(0, 6, 5)):
        m = _rotation(a["theta"][0], a["phi"][0], a["lambda"])
        for t, f in zip(a["theta"][1:], a["phi"][1:]):
            m = _rotation(t, f, 0) @ np.diag([w, 1]) @ m
        assert m[0, 0] == pytest.approx(np.polyval(p[::-1], w), abs=1e-9)
    with pytest.raises(ValidationError):
        generalized_phases([0.8, 0.8])


def test_hamiltonian_simulation_error_falls_with_degree():
    from scipy.linalg import expm
    errors = []
    for degree in (4, 8, 14):
        r = simulate_hamiltonian(MIXED, 1.3, degree)
        errors.append(r["error"])
        assert np.allclose(r["reference"], expm(-1.3j * MIXED.to_matrix()), atol=1e-9)
        assert r["error"] <= r["truncation_error"] * 2 + 1e-7 and r["walk_queries"] == 3 * degree
    assert errors[0] > 10 * errors[1] > 100 * errors[2]


def test_mixed_parity_eigenvalue_transform():
    r = transform_eigenvalues(ISING, lambda x: 0.5 * np.exp(-(1 + np.asarray(x))) + 0.1j * np.asarray(x), 16)
    v, w = np.linalg.eigh(ISING.to_matrix())
    want = (w * (0.5 * np.exp(-(1 + v / 2)) + 0.1j * v / 2)) @ w.T
    assert np.allclose(r["block"], want, atol=1e-8) and r["cost"]["cnots"] > 0


# ------------------------------------------------------------------ amplitude estimation
def test_grover_probabilities_follow_the_sine_law():
    p = np.array([0.1, 0.2, 0.3, 0.4]); g = np.array([0.0, 0.5, 1.0, 0.25])
    problem = expectation_problem(p, g)
    a = float(p @ g)
    t = math.asin(math.sqrt(a))
    for k in range(7):
        assert problem.probability(k) == pytest.approx(math.sin((2 * k + 1) * t) ** 2, abs=1e-9)
    assert problem.cost()["grover_step"]["cnots"] > problem.cost()["state_preparation"]["cnots"]
    with pytest.raises(ValidationError):
        expectation_problem([0.5, 0.6], [1, 1])


def test_iterative_estimation_precision_and_coverage():
    problem = expectation_problem([0.1, 0.2, 0.3, 0.4], [0.0, 0.5, 1.0, 0.25])
    covered = 0
    for seed in range(40):
        r = iterative_amplitude(problem, epsilon=0.01, seed=seed)
        low, high = r["interval"]
        assert high - low <= 0.02 + 1e-9 and r["preparations"] == r["rounds"] * 100 + 2 * r["oracle_queries"]
        covered += low <= 0.5 <= high
    assert covered >= 36  # nominal 95 percent
    q = [iterative_amplitude(problem, epsilon=e, seed=1)["oracle_queries"] for e in (0.02, 0.0025)]
    assert q[0] < q[1] < 40 * q[0]  # sampling would need 64 times as many


def test_iterative_estimation_starts_again_after_a_miss():
    problem = expectation_problem([0.1, 0.2, 0.3, 0.4], [0.0, 0.5, 1.0, 0.25])
    runs = [iterative_amplitude(problem, epsilon=0.01, alpha=0.6, shots=20, seed=seed) for seed in range(200)]
    again = [r for r in runs if r["restarts"]]
    assert again and all(r["interval"][1] - r["interval"][0] <= 0.02 + 1e-9 for r in again)
    for r in again:
        assert sum(h["interval"][1] < h["interval"][0] for h in r["history"]) == r["restarts"]
        assert r["preparations"] == r["rounds"] * 20 + 2 * r["oracle_queries"]
    assert sum(r["interval"][0] <= 0.5 <= r["interval"][1] for r in runs) >= 0.4 * 200  # confidence 1 - alpha


@pytest.mark.parametrize("marked", [[], [5], [0, 3, 9], list(range(16)), [1, 2, 4, 7, 8, 11, 13]])
def test_counting(marked):
    hits = 0
    for seed in range(5):
        r = count_marked(4, marked, seed=seed)
        hits += r["count"] == len(marked)
        assert r["oracle_queries"] >= 0 and r["cost"]["grover_step"]["cnots"] > 0
    assert hits >= 4


def test_likelihood_estimation_error_bars():
    problem = expectation_problem([0.25] * 4, [0.1, 0.4, 0.2, 0.5])
    runs = [likelihood_amplitude(problem, seed=s) for s in range(60)]
    z = np.array([(r["estimate"] - 0.3) / r["standard_error"] for r in runs])
    assert np.mean(np.abs(z) < 2) > 0.85 and abs(z.mean()) < 0.5 and 0.6 < z.std() < 1.6
    assert runs[0]["oracle_queries"] == 1500


def test_monte_carlo_error_table():
    x = np.arange(16)
    p = np.exp(-(x - 7) ** 2 / 10); p /= p.sum()
    r = monte_carlo_study(p, np.maximum(0, x - 8) / 7)
    assert r["exact"] == pytest.approx(float(p @ (np.maximum(0, x - 8) / 7)))
    assert all(row["quantum_rmse"] < row["epsilon"] and row["coverage"] >= 0.75 for row in r["rows"])
    assert -1.4 < r["precision_slope"] < -0.7  # close to 1/queries; sampling gives -0.5
    assert "not an advantage claim" in r["note"]


# ------------------------------------------------------------------ walks
def test_pauli_decomposition_round_trip():
    rng = np.random.default_rng(5)
    a = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8)); a = a + a.conj().T
    assert np.allclose(pauli_decomposition(a).to_matrix(), a)


def test_walks_match_exact_distributions():
    size = 8
    cycle = np.zeros((size, size)); line = np.zeros((size, size))
    for k in range(size):
        cycle[k, (k + 1) % size] = cycle[(k + 1) % size, k] = 1
        if k < size - 1:
            line[k, k + 1] = line[k + 1, k] = 1
    for a in (cycle, line):
        coarse, fine = (continuous_walk(a, 1.5, start=3, steps=s) for s in (10, 40))
        assert fine["total_variation"] < 0.003 and fine["total_variation"] < coarse["total_variation"] / 8
        assert fine["cost"]["cnots"] > coarse["cost"]["cnots"] > 0
    r = coined_walk(3, 9, start=2)
    assert r["total_variation"] < 1e-10
    r = coined_walk(6, 20, start=30, line=True)
    assert r["total_variation"] < 1e-9 and r["standard_deviation"] > 1.5 * math.sqrt(20)  # faster than diffusion
    # First three steps of the Hadamard walk by hand: 5/8 on one side, 1/8 on three other sites.
    p = coined_walk(4, 3, start=8, line=True)["probabilities"]
    assert sorted(np.round(p[p > 1e-12], 12)) == [0.125, 0.125, 0.125, 0.625]
    with pytest.raises(ValidationError):
        coined_walk(3, 6, start=2, line=True)


def test_wide_gate_costs_are_real_circuits():
    for n in (4, 5, 6, 7):
        c = CircuitIR(n).append("MCX", range(n))
        low = lower_to_cnot(c)
        assert {i.name for i in low} <= {"CNOT", "U3", "Rz", "Ry"} and np.allclose(low.unitary_matrix(), c.unitary_matrix(), atol=1e-8)
        assert gate_cost(c)["cnots"] == low.count_ops()["CNOT"] <= 2 ** n - 2
