"""Open systems: exact solutions first, then QuTiP as an independent solver."""
import math

import numpy as np
import pytest
from scipy.linalg import expm

from sansqrit.errors import ResourceLimitExceeded, ValidationError
from sansqrit.open_a33 import DrudeBath, ProcessTensor, checks, converged_hierarchy, crab, dimer, hierarchy, lindblad_study, redfield, telegraph

X, Y, Z = np.array([[0, 1], [1, 0]], complex), np.array([[0, -1j], [1j, 0]]), np.diag([1.0, -1.0]).astype(complex)
DOWN = np.array([[0, 1], [0, 0]], complex)  # from |1> to |0>


# ------------------------------------------------------------------ without memory
def test_damping_of_two_levels_follows_the_formula_and_the_steps_converge():
    g, d, w, t = 0.7, 0.3, 1.9, 1.3
    rho = np.array([[0.3, 0.4 - 0.1j], [0.4 + 0.1j, 0.7]])
    r = lindblad_study(rho, w * Z / 2, [math.sqrt(g) * DOWN, math.sqrt(d / 2) * Z], t)
    assert r["state"][1, 1] == pytest.approx(0.7 * math.exp(-g * t)) and r["state"][0, 1] == pytest.approx((0.4 - 0.1j) * np.exp(-1j * w * t - (g / 2 + d) * t))
    r = lindblad_study(rho, w * X + 0.4 * Z, [math.sqrt(g) * DOWN], t)
    assert r["trace_error"] < 1e-12 and r["smallest_eigenvalue"] > 0 and all(o == pytest.approx(2, abs=0.1) for o in r["orders"]) and r["rows"][-1]["error"] < 1e-3


# ------------------------------------------------------------------ with memory
def test_memory_function_and_detailed_balance():
    b = DrudeBath(Z, 0.4, 1.3, 0.9)
    for w in (0.2, 1.0, 2.7):
        n = 1 / math.expm1(w / 0.9)
        j = 2 * 0.4 * 1.3 * w / (w * w + 1.3**2)
        assert 2 * b.one_sided(w).real == pytest.approx(2 * j * (n + 1), rel=1e-6) and 2 * b.one_sided(-w).real == pytest.approx(2 * j * n, rel=1e-6)
    # the memory is the integral of J(w) (coth(w/2T) cos(wt) - i sin(wt)) / pi
    w = (np.arange(4_000_000) + 0.5) * 5e-4
    j = 2 * 0.4 * 1.3 * w / (w * w + 1.3**2)
    c, rate = b.terms(400)
    for t in (0.6, 1.5):
        got = (c * np.exp(-rate * t)).sum()
        assert got.real == pytest.approx(np.sum(j / np.tanh(w / 1.8) * np.cos(w * t)) * 5e-4 / math.pi, abs=2e-3)
        assert got.imag == pytest.approx(-0.4 * 1.3 * math.exp(-1.3 * t))


def test_pure_loss_of_phase_is_exact():
    b, t = DrudeBath(Z / 2, 0.5, 1.0, 0.8), np.array([0.0, 0.3, 1.0, 2.5])
    r = converged_hierarchy(np.full((2, 2), 0.5), 0.8 * Z / 2, [b], t, tolerance=1e-4)
    exact = 0.5 * np.exp(-0.8j * t) * np.exp([-b.line_shape(x) for x in t])
    assert r["converged"] and np.allclose(r["states"][:, 0, 1], exact, atol=4e-4) and np.allclose(r["states"][:, 0, 0], 0.5)
    assert r["trace_error"] < 1e-10 and r["smallest_eigenvalue"] > -1e-9
    # without memory the loss would be exponential from the start; with memory it starts flat
    assert abs(exact[1]) / 0.5 > math.exp(-2 * 0.5 * 0.8 / 1.0 * 0.3) + 0.03


def test_a_long_time_brings_equilibrium_and_weak_contact_brings_redfield():
    h, t = 0.5 * Z + 0.3 * X, [2.0, 40.0]
    start = np.diag([1.0, 0.0])
    errors = []
    for strength in (0.04, 0.02, 0.01):
        b = DrudeBath(X, strength, 3.0, 1.1)
        times = [0.2 / strength]
        exact, weak = hierarchy(start, h, [b], times, depth=5, extra=2), redfield(start, h, [b], times)
        errors.append(np.abs(exact["states"] - weak["states"]).max())
    assert errors[0] > 1.6 * errors[1] > 2.5 * errors[2]  # the error of Redfield falls with the strength of the contact
    b = DrudeBath(X, 0.02, 3.0, 1.1)
    thermal = expm(-h / 1.1)
    thermal /= np.trace(thermal)
    late = redfield(start, h, [b], [t[0], 400.0], secular=True)
    assert np.allclose(late["states"][-1], thermal, atol=1e-6) and late["smallest_eigenvalue"] > 0
    assert np.abs(hierarchy(start, h, [b], [400.0], depth=4, extra=1)["states"][-1] - thermal).max() < 0.02


def test_redfield_reports_states_that_do_not_exist():
    h, b = np.diag([0.0, 1.0]), DrudeBath(X, 1.0, 5.0, 0.3)
    psi = np.array([math.cos(0.8), math.sin(0.8) * 1j])
    times = np.linspace(0.05, 2, 30)
    plain, safe = redfield(psi, h, [b], times), redfield(psi, h, [b], times, secular=True)
    assert plain["smallest_eigenvalue"] < -1e-3 and safe["smallest_eigenvalue"] > -1e-10 and plain["trace_error"] < 1e-10


def test_the_hierarchy_converges_and_says_when_it_has_not():
    h, baths = dimer(1.0, 0.8, (0.6, 0.7, 1.0))
    t = [0.5, 1.5, 3.0]
    r = converged_hierarchy(np.diag([1.0, 0.0]), h, baths, t, tolerance=1e-3)
    assert r["converged"] and r["changes"][0]["change_with_depth"] > 10 * r["changes"][-1]["change_with_depth"]
    assert not converged_hierarchy(np.diag([1.0, 0.0]), h, baths, t, tolerance=1e-9, max_depth=4)["converged"]
    with pytest.raises(ResourceLimitExceeded, match="matrices"):
        hierarchy(np.diag([1.0, 0.0]), h, baths, t, depth=20, extra=5)


def test_against_qutip():
    qutip = pytest.importorskip("qutip")
    heom = pytest.importorskip("qutip.solver.heom")
    options = {"nsteps": 100_000, "rtol": 1e-10, "atol": 1e-12, "progress_bar": False}
    h, baths = dimer(1.0, 0.8, (0.35, 0.7, 1.0))
    t = np.linspace(0, 6, 7)
    start = np.diag([1.0, 0.0])
    ours = hierarchy(start, h, baths, t, depth=6, extra=1)
    other = []
    for b in baths:
        other.append(heom.DrudeLorentzBath(qutip.Qobj(b.coupling), lam=b.strength, gamma=b.cutoff, T=b.temperature, Nk=1))
    generator = qutip.liouvillian(qutip.Qobj(h)) + sum(b.terminator()[1] for b in other)
    r = heom.HEOMSolver(generator, other, max_depth=6, options=options).run(qutip.Qobj(start), t)
    assert max(np.abs(a.full() - s).max() for a, s in zip(r.states, ours["states"])) < 1e-6
    w, g = 1.9 * X + 0.4 * Z, 0.7
    r = qutip.mesolve(qutip.Qobj(w), qutip.Qobj(start), [0, 1.3], c_ops=[qutip.Qobj(math.sqrt(g) * DOWN)], options=options)
    assert np.allclose(r.states[-1].full(), lindblad_study(start, w, [math.sqrt(g) * DOWN], 1.3)["state"], atol=1e-7)


# ------------------------------------------------------------------ jumping noise
@pytest.mark.parametrize("size, rate, memory", [(2.0, 0.3, True), (0.5, 1.5, False), (1.0, 1.0, False)])
def test_jumping_noise_follows_its_exact_solution(size, rate, memory):
    r = telegraph(size, rate, np.linspace(0, 6, 13)[1:], samples=20_000, seed=3)
    assert (np.abs(r["mean"] - r["exact"]) < 4.5 * r["error"] + 1e-9).all() and (r["memory"] > 0.1) == memory and (memory or r["memory"] < 1e-9)
    # the solution solves D'' + 2 rate D' + size^2 D = 0 with D(0) = 1, D'(0) = 0
    t = np.linspace(1e-3, 2, 2001)
    d, dt = telegraph(size, rate, t, samples=2)["exact"], t[1] - t[0]
    second, first = (d[2:] - 2 * d[1:-1] + d[:-2]) / dt**2, (d[2:] - d[:-2]) / (2 * dt)
    assert np.abs(second + 2 * rate * first + size**2 * d[1:-1]).max() < 1e-4 and d[0] == pytest.approx(1, abs=1e-5)


# ------------------------------------------------------------------ process tensors
def random_unitary(rng, n):
    q, r = np.linalg.qr(rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)))
    return q * (np.diag(r) / np.abs(np.diag(r)))


def random_operation(rng, d, trace_preserving=True):
    v = random_unitary(rng, 2 * d)[:, :d]
    ks = [v[:d], v[d:]]
    return ks if trace_preserving else ks[:1]


def run_model(us, joint, d, operations):
    env = len(joint) // d
    for u, op in zip(us, operations):
        joint = sum(np.kron(k, np.eye(env)) @ joint @ np.kron(k, np.eye(env)).conj().T for k in op)
        joint = u @ joint @ u.conj().T
    return np.trace(joint.reshape(d, env, d, env), axis1=1, axis2=3)


def test_a_process_tensor_predicts_every_sequence():
    rng, d = np.random.default_rng(1), 2
    psi = rng.normal(size=6) + 1j * rng.normal(size=6)
    joint = np.outer(psi, psi.conj()) / np.vdot(psi, psi)  # system and environment start entangled
    us = [random_unitary(rng, 6) for _ in range(2)]
    p = ProcessTensor.from_model(us, joint, d)
    c = p.checks()
    assert max(c.values()) < 1e-9 and p.memory() > 0.05
    for preserving in (True, False):
        for _ in range(5):
            ops = [random_operation(rng, d, preserving) for _ in us]
            got, exact = p.predict(ops), run_model(us, joint, d, ops)
            assert np.allclose(got, exact, atol=1e-10)
            if preserving:
                assert checks(got[None])["trace_error"] < 1e-9
    # rebuilt from answers to 16 x 16 fixed operations, it predicts sequences that were never asked
    q = ProcessTensor.from_answers(lambda ops: run_model(us, joint, d, ops), d, 2)
    assert np.allclose(q.matrix, p.matrix, atol=1e-9)


def test_memory_is_zero_when_the_environment_is_fresh():
    rng = np.random.default_rng(4)
    alone = [np.kron(random_unitary(rng, 2), random_unitary(rng, 2)) for _ in range(2)]
    joint = np.kron(np.diag([0.6, 0.4]), np.diag([0.9, 0.1]))
    assert ProcessTensor.from_model(alone, joint, 2).memory() < 1e-9
    swap = np.eye(4)[[0, 2, 1, 3]]
    kept = ProcessTensor.from_model([swap, swap], np.kron(np.diag([1.0, 0]), np.diag([1.0, 0])), 2)
    assert kept.memory() == pytest.approx(2)  # the first input comes back at the end: two bits
    first, final = np.array([[0, 0], [1, 0]]), kept.predict([[X], [np.eye(2)]])
    assert np.allclose(final, np.diag([0, 1])) and first.shape == (2, 2)


def test_finite_counts_give_an_error_that_shrinks():
    rng, d = np.random.default_rng(7), 2
    us, joint = [random_unitary(rng, 4)], np.kron(np.diag([0.8, 0.2]), np.eye(2) / 2)
    exact = ProcessTensor.from_model(us, joint, d)
    errors = []
    for shots in (400, 40_000):
        def answer(ops):
            m = run_model(us, joint, d, ops)
            out = np.trace(m).real * 0
            values = [float(np.clip(np.trace(o @ m).real, 0, 1)) for o in ((np.eye(2) + X) / 2, (np.eye(2) + Y) / 2, np.diag([1, 0]), np.diag([0, 1]))]
            px, py, a, b = (rng.binomial(shots, v) / shots for v in values)
            return out + np.array([[a, 0], [0, b]]) + (2 * px - a - b) * X / 2 + (2 * py - a - b) * Y / 2
        errors.append(np.abs(ProcessTensor.from_answers(answer, d, 1).matrix - exact.matrix).max())
    assert errors[1] < errors[0] / 4


# ------------------------------------------------------------------ control
def test_pulses_reach_the_limit_that_no_pulse_can_beat():
    # H = w X + f(t) Z: from |0> to |1> no f does better than sin^2(w T) before T = pi / (2 w)
    w = 1.0
    short = crab(w * X, Z, [1, 0], [0, 1], 1.0, seed=1, restarts=2)
    assert short["fidelity"] <= math.sin(1.0) ** 2 + 1e-9 and short["fidelity"] == pytest.approx(math.sin(1.0) ** 2, abs=1e-3) and short["check"] == pytest.approx(short["fidelity"])
    # a case where the pulse has work to do: between the ground states on both sides of a crossing
    def ground(f):
        return np.linalg.eigh(w * X + f * Z)[1][:, 0]
    nothing = crab(w * X, Z, ground(-5), ground(5), 2.2, waves=1, restarts=1, seed=0)
    r = crab(w * X, Z, ground(-5), ground(5), 2.2, seed=2)
    assert r["fidelity"] > 0.999 and r["fidelity"] >= max(r["tried"]) - 1e-12 and len(r["tried"]) == 4 and nothing["fidelity"] <= 1
    steps = [expm(-1j * (w * X + f * Z) * 2.2 / 100) for f in r["pulse"]]
    v = ground(-5).astype(complex)
    for u in steps:
        v = u @ v
    assert abs(np.vdot(ground(5), v)) ** 2 == pytest.approx(r["fidelity"], abs=1e-9)


def test_wrong_input_is_refused():
    good = DrudeBath(Z, 0.1, 1.0, 1.0)
    for f in (lambda: DrudeBath(DOWN, 0.1, 1, 1), lambda: DrudeBath(Z, -1, 1, 1), lambda: DrudeBath(Z, 1, 2 * math.pi, 1.0), lambda: hierarchy(np.eye(2), Z, [good], [1]), lambda: hierarchy([1, 0], Z, [], [1]),
              lambda: hierarchy([1, 0], Z, [good], [2, 1]), lambda: hierarchy([1, 0], Z, [good], [1], depth=0), lambda: redfield([1, 0], np.eye(3), [good], [1]), lambda: telegraph(0, 1, [1]),
              lambda: ProcessTensor.from_model([np.ones((4, 4))], np.eye(4) / 4, 2), lambda: ProcessTensor.from_model([np.eye(4)], np.eye(4) / 4, 2).predict([]), lambda: crab(X, Z, [1, 0], [0, 1], -1)):
        with pytest.raises(ValidationError):
            f()
