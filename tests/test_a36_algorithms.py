"""Matrix, thermal and equation algorithms against exact classical answers."""
import math

import numpy as np
import pytest
from scipy.linalg import expm

from sansqrit.algorithms_a22 import run_state
from sansqrit.algorithms_a36 import SingularValues, exponentiate_density, fast_forward, gibbs_state, kernel_estimation, multilevel_poisson, overlap_circuit, principal_components, quantum_metropolis, recommend, rejection_sampling, solve_ode, solve_sdp
from sansqrit.errors import ResourceLimitExceeded, ValidationError
from sansqrit.quantum.circuit_ir import CircuitIR

X, Z, I = np.array([[0, 1], [1, 0]]), np.diag([1, -1]), np.eye(2)
CHAIN = np.kron(Z, Z) + 0.7 * (np.kron(X, I) + np.kron(I, X)) + 0.2 * np.kron(Z, I)


def ring(n):
    p = np.eye(n) / 2
    for i in range(n):
        p[i, (i + 1) % n] += 0.25
        p[i, i - 1] += 0.25
    return p


def random_density(n, seed, weights):
    rng = np.random.default_rng(seed)
    u = np.linalg.qr(rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)))[0]
    return (u * np.array(weights) / sum(weights)) @ u.conj().T


def test_walk_is_fast_forwarded():
    p, start = ring(8), np.eye(8)[0]
    rows = [fast_forward(p, t, start, precision=1e-3) for t in (16, 64, 256)]
    for r, t in zip(rows, (16, 64, 256)):
        assert r["error"] < 1e-3 and np.allclose(r["state"], np.linalg.matrix_power(p, t)[0], atol=1e-3)
        assert r["uses"] <= math.sqrt(2 * t * math.log(4e3)) + 3
    assert rows[2]["uses"] / rows[0]["uses"] < 5  # 16 times the steps
    assert rows[0]["cost"]["cnots"] == pytest.approx(rows[0]["uses"] * rows[0]["cost"]["cnots_per_use"], rel=0.5)
    with pytest.raises(ValidationError):
        fast_forward(np.array([[0, 1], [0.5, 0.5]]), 3, [1, 0])


def test_rejection_sampling_reaches_the_target():
    have, want = np.full(16, 1 / 16), np.array([0.5] + [0.5 / 15] * 15)
    r = rejection_sampling(have, want)
    assert r["error"] < 1e-9 and r["success_probability"] == pytest.approx(r["predicted_probability"]) and r["success_probability"] > 0.8
    assert r["ratio"] == pytest.approx(8) and r["classical_draws"] == pytest.approx(8, rel=0.1) and r["uses"] < 8
    with pytest.raises(ValidationError):
        rejection_sampling([1, 0], [0.5, 0.5])


@pytest.mark.parametrize("beta", [0, 0.5, 2.0])
def test_gibbs_state(beta):
    r = gibbs_state(CHAIN, beta)
    want = expm(-beta * CHAIN)
    assert np.allclose(r["state"], want / np.trace(want), atol=1e-3) and r["error"] < 1e-3
    assert r["log_partition_function"] == pytest.approx(math.log(np.trace(want)), abs=2e-3)
    low = np.linalg.eigvalsh(CHAIN)[0]
    assert r["success_probability"] == pytest.approx(0.98 * np.trace(want) * math.exp(beta * low) / 4, rel=0.01)


def test_metropolis_sampling():
    runs = [quantum_metropolis(CHAIN, 0.7, bits=4, moves=2500, seed=s) for s in range(3)]
    mean, error = np.mean([r["energy"] for r in runs]), math.sqrt(sum(r["standard_error"] ** 2 for r in runs)) / 3
    e = np.linalg.eigvalsh(CHAIN)
    want = float(e @ np.exp(-0.7 * e) / np.exp(-0.7 * e).sum())
    assert runs[0]["reference"] == pytest.approx(want) and abs(mean - want) < 4 * error + 0.02
    assert want - e.mean() < -8 * error  # the result is far from infinite temperature
    assert all(0.3 < r["accepted"] < 0.95 and r["lost"] < 25 and 1 <= r["undo_rounds"] < 10 for r in runs)
    hot = quantum_metropolis(CHAIN, 0.0, bits=3, moves=300)
    assert hot["accepted"] == 1 and hot["undo_rounds"] == 0
    with pytest.raises(ResourceLimitExceeded):
        quantum_metropolis(CHAIN, 1, bits=9)


def test_differential_equation():
    a, b, x0 = np.array([[-1, 0.5], [0, -0.5]]), np.array([1, 0]), np.array([0, 1])
    r = solve_ode(a, b, x0, time=1, steps=3)
    shift = np.linalg.solve(a, b)
    want = expm(a) @ (x0 + shift) - shift
    assert np.allclose(r["reference"], want) and np.allclose(r["final"], want, atol=0.01)
    coarse = solve_ode(a, b, x0, time=1, steps=1)
    assert coarse["step_error"] / r["step_error"] == pytest.approx(9, rel=0.3)  # second order in the step
    turn = solve_ode([[0, 1], [-1, 0]], [0, 0], [1, 0], time=1, steps=2, hold=1)
    assert np.allclose(turn["final"], [math.cos(1), -math.sin(1)], atol=0.03) and turn["chance_of_last_time"] > 0.4
    with pytest.raises(ResourceLimitExceeded):
        solve_ode(a, b, x0, time=1, steps=4)
    with pytest.raises(ResourceLimitExceeded):
        solve_ode(np.diag([-50.0, -1]), b, x0, time=1, steps=3)


def test_all_grids_at_once_need_fewer_uses():
    rows = [multilevel_poisson(k) for k in (2, 3)]
    for r in rows:
        assert r["error"] < 0.01 and r["classical_error"] < 0.02 and r["classical_cycles"] <= 5
    x = np.arange(1, 8) / 8
    assert np.allclose(rows[1]["reference"], x * (1 - x) / 2) and np.allclose(rows[1]["solution"], x * (1 - x) / 2, atol=2e-3)
    assert rows[1]["condition"] / rows[0]["condition"] < 1.6 and rows[1]["plain_condition"] / rows[0]["plain_condition"] > 4
    assert rows[1]["uses"] < rows[1]["plain_uses"] / 5
    with pytest.raises(ResourceLimitExceeded):
        multilevel_poisson(9)


def test_density_matrix_as_a_generator():
    rho, sigma = random_density(4, 1, [5, 1, 1, 0.5]), np.diag([1.0, 0, 0, 0])
    r = [exponentiate_density(rho, sigma, 2.0, n) for n in (50, 500)]
    v = expm(-2j * rho)
    assert np.allclose(r[1]["reference"], v @ sigma @ v.conj().T)
    assert r[0]["error"] / r[1]["error"] == pytest.approx(10, rel=0.3) and all(k["error"] <= k["limit"] for k in r)
    # one short exchange by the full matrices
    swap = np.eye(16)[[4 * (k % 4) + k // 4 for k in range(16)]]
    both = expm(-0.1j * swap) @ np.kron(rho, sigma) @ expm(0.1j * swap)
    one = np.trace(both.reshape(4, 4, 4, 4), axis1=0, axis2=2)
    assert np.allclose(exponentiate_density(rho, sigma, 0.1, 1)["state"], one)


def test_principal_components():
    rho = random_density(8, 2, [20, 3, 1, 1, 0.5, 0.2, 0.1, 0.1])
    r = principal_components(rho, bits=7)
    assert r["error"] < 1.5 * r["resolution"] and r["overlap"] > 0.98 and r["counts"].sum() == 2000
    assert r["copies"] > 1e6  # the price is stated
    with pytest.raises(ValidationError):
        principal_components(np.eye(4))


def test_singular_values_from_the_walk():
    a = np.random.default_rng(3).normal(size=(5, 4))
    sv = SingularValues(a, bits=9)
    s = np.linalg.svd(a)[1]
    turns = np.sort(abs(np.angle(np.linalg.eigvals(sv.walk()))))
    for x in 2 * np.arccos(s / np.linalg.norm(a)):
        assert abs(turns - x).min() < 1e-9 or abs(turns - (2 * math.pi - x)).min() < 1e-9
    assert np.allclose(sv.m.T @ sv.n * sv.norm, a) and np.allclose(sv.m.T @ sv.m, np.eye(5)) and np.allclose(sv.n.T @ sv.n, np.eye(4))
    r = sv.estimate([1, 2, 3, 4], shots=3000)
    assert r["within_limit"] > 0.78 and np.allclose(r["reference"], s) and 0 < r["median_error"] < r["limit"]
    assert SingularValues(a, bits=5).estimate([1, 2, 3, 4])["median_error"] > r["median_error"]


def test_recommendations():
    rng = np.random.default_rng(0)
    likes = np.kron(np.array([[0.8, 0.1], [0.1, 0.7]]), np.ones((10, 15)))
    ratings = (rng.random((20, 30)) < likes).astype(float)
    r = recommend(ratings, 1, rank=2, bits=7)
    vh = np.linalg.svd(ratings)[2][:2]
    exact = (vh @ ratings[1]) @ vh
    assert np.allclose(r["reference"], exact**2 / (exact @ exact)) and r["error"] < 0.05 and r["classical_error"] < 0.4
    assert r["products"][:15].sum() > 0.8 * r["products"].sum() and r["products"].sum() == 2000  # the group that this user likes
    assert 0 < r["success_probability"] <= 1 and r["gap"] > r["resolution"]
    with pytest.raises(ValidationError):
        recommend(ratings, 99, rank=2)


def test_semidefinite_program_with_known_answer():
    # largest <X, rho> with <Z, rho> <= -0.6: a point on the circle, 0.8
    r = solve_sdp(X, [(Z, -0.6)], rounds=1500)
    assert r["value"] <= 0.8 + 1e-9 <= r["limit"] + 1e-6 and r["gap"] < 0.03
    assert np.trace(Z @ r["x"]).real <= -0.6 + 1e-9 and np.trace(r["x"]).real == pytest.approx(1) and np.linalg.eigvalsh(r["x"])[0] > -1e-12


def test_semidefinite_program_with_limits_on_the_diagonal():
    rng = np.random.default_rng(1)
    c = rng.normal(size=(6, 6))
    c = c + c.T
    conditions = [(np.diag(np.eye(6)[k]), 0.3) for k in range(6)]
    exact, sampled = solve_sdp(c, conditions, rounds=800), solve_sdp(c, conditions, rounds=800, copies=300)
    for r in (exact, sampled):
        assert r["value"] <= r["limit"] and r["gap"] < 0.05 * abs(r["limit"]) and r["largest_violation"] < 1e-9
        assert max(np.diag(r["x"]).real) <= 0.3 + 1e-9
    assert exact["value"] <= sampled["limit"] and sampled["value"] <= exact["limit"] and sampled["copies"] == 300 * 6 * 800
    assert solve_sdp(X, [(Z, -5.0)], rounds=20)["x"] is None  # no state can do this


def test_kernel_estimation():
    circuits = []
    for x in np.random.default_rng(1).random((5, 3)):
        c = CircuitIR(3)
        for k in range(3):
            c.h(k).rz(2 * x[k], k)
        c.rzz(x[0] * x[1], 0, 1)
        for k in range(3):
            c.rx(x[k], k)
        circuits.append(c)
    a, b = run_state(circuits[0]), run_state(circuits[1])
    want = abs(np.vdot(a, b)) ** 2
    assert abs(run_state(overlap_circuit(circuits[0], circuits[1]))[0]) ** 2 == pytest.approx(want)
    v = run_state(overlap_circuit(circuits[0], circuits[1], method="swap"))
    assert 2 * np.linalg.norm(v[:len(v) // 2]) ** 2 - 1 == pytest.approx(want)
    for method in ("inversion", "swap"):
        r = kernel_estimation(circuits, shots=4000, method=method)
        assert r["reference"][0, 1] == pytest.approx(want) and r["largest_error"] < 4 * r["expected_error"]
        assert np.linalg.eigvalsh(r["kernel"])[0] > -1e-9 and np.allclose(np.diag(r["kernel"]), 1) and r["shots"] == 40_000
    few = kernel_estimation(circuits, shots=10, method="swap", seed=2)
    assert few["smallest_eigenvalue"] < 0 <= np.linalg.eigvalsh(few["kernel"])[0] + 1e-9
    with pytest.raises(ValidationError):
        kernel_estimation(circuits, method="other")


# ------------------------------------------------------------------ the release
def test_version_and_rows():
    import importlib

    import sansqrit as sq
    from sansqrit import catalog
    from sansqrit.catalog.status_a36 import CHANGES
    rows = {r["id"]: r for r in catalog.rows()}
    assert sq.__version__ == "2.0.0a36" and len(CHANGES) == 28
    assert all(rows[k]["status"] == v[0] == "available" and rows[k]["apis"] == v[1] and rows[k]["note"] == v[2] and len(v[2]) <= 240 for k, v in CHANGES.items())
    for _, apis, _ in CHANGES.values():
        for a in apis:
            _, module, name = a.split(".")
            assert getattr(importlib.import_module("sansqrit." + module), name)
    for name in ("Cultivation", "Experiment", "compile_logical", "gibbs_state", "surface_memory"):
        assert callable(getattr(sq, name))
