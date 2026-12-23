"""Light and oscillators: exact formulas, and two calculations of the same circuit that share no code."""
import math
from itertools import permutations, product

import numpy as np
import pytest

from sansqrit.errors import FeatureNotAvailableError, ResourceLimitExceeded, ValidationError
from sansqrit.light_a33 import (GATES, GaussianState, LightCircuit, LightDevice, cutoff_study, fock_state, fuse, gaussian_boson_sampling, loop_hafnian, loss_kraus, number_probabilities,
                                permanent, photon_amplitude, postselected_cz)


def some_circuit(rng, modes, strength=0.35, loss=True):
    c = LightCircuit(modes)
    for _ in range(3):
        for m in range(modes):
            c.squeeze(m, *rng.uniform(-strength, strength, 1), rng.uniform(0, 6)).displace(m, complex(*rng.uniform(-strength, strength, 2))).rotate(m, rng.uniform(0, 6))
            if loss:
                c.loss(m, rng.uniform(0.6, 1))
        for m in range(modes - 1):
            c.beamsplitter(m, m + 1, rng.uniform(0, 3), rng.uniform(0, 6))
    return c


# ------------------------------------------------------------------ formulas
def test_squeezed_and_bright_light_follow_the_formulas():
    r, alpha = 0.8, 1.2 - 0.7j
    s = GaussianState.of(LightCircuit(1).squeeze(0, r))
    assert s.quadrature(0) == pytest.approx((0, math.exp(-2 * r) / 2)) and s.quadrature(0, math.pi / 2)[1] == pytest.approx(math.exp(2 * r) / 2)
    assert s.photons()[0] == pytest.approx(math.sinh(r) ** 2)
    for n in range(0, 9):
        exact = 0 if n % 2 else math.factorial(n) / (2 ** (n / 2) * math.factorial(n // 2)) ** 2 * math.tanh(r) ** n / math.cosh(r)
        assert s.number_probability((n,)) == pytest.approx(exact, abs=1e-12)
    s = GaussianState.of(LightCircuit(1).displace(0, alpha).loss(0, 0.4))
    m = abs(alpha) ** 2 * 0.4
    for n in range(7):
        assert s.number_probability((n,)) == pytest.approx(math.exp(-m) * m**n / math.factorial(n))
    # two squeezed modes on a beam splitter: photons come in equal numbers
    s = GaussianState.of(LightCircuit(2).squeeze(0, r).squeeze(1, -r).beamsplitter(0, 1))
    for a, b in product(range(4), repeat=2):
        assert s.number_probability((a, b)) == pytest.approx(math.tanh(r) ** (2 * a) / math.cosh(r) ** 2 if a == b else 0, abs=1e-12)


def test_both_calculations_agree_and_the_cutoff_converges():
    rng = np.random.default_rng(5)
    for modes in (1, 2):
        for loss in (False, True):
            c = some_circuit(rng, modes, loss=loss)
            s = GaussianState.of(c)
            assert s.smallest_symplectic() > 0.5 - 1e-9
            cut = 16 if modes == 2 else 40
            p = number_probabilities(fock_state(c, cut), modes)
            for pattern in product(range(4), repeat=modes):
                assert p[pattern] == pytest.approx(s.number_probability(pattern), abs=2e-6)
    rows = cutoff_study(some_circuit(np.random.default_rng(1), 1), (6, 10, 16, 24, 40))
    for key in ("lost", "photon_error", "dark_error"):
        errors = [abs(r[key]) for r in rows]
        assert errors[0] > 1e-6 and errors[-1] < 1e-8 and all(b <= a + 1e-9 for a, b in zip(errors, errors[1:]))


def test_states_that_pure_light_cannot_reach_are_noticed():
    c = LightCircuit(3).squeeze(0, 1).beamsplitter(0, 1).beamsplitter(1, 2, 0.3, 1)
    assert GaussianState.of(c).smallest_symplectic() == pytest.approx(0.5)
    assert GaussianState.of(c.loss(1, 0.5)).smallest_symplectic() == pytest.approx(0.5, abs=1e-6)  # two directions stay pure
    s = GaussianState(1)
    s.cov = np.diag([0.1, 0.1])
    assert s.smallest_symplectic() < 0.2


def test_many_modes_without_a_cutoff():
    n = 200
    c = LightCircuit(n)
    for m in range(n):
        c.squeeze(m, 0.5)
    for m in range(n - 1):
        c.beamsplitter(m, m + 1, 0.7, 0.2)
    assert GaussianState.of(c).photons().sum() == pytest.approx(n * math.sinh(0.5) ** 2)  # beam splitters keep the number of photons


def test_gates_that_are_not_gaussian():
    c = LightCircuit(1).displace(0, 0.6).kerr(0, 0.3)
    with pytest.raises(FeatureNotAvailableError, match="fock_state"):
        GaussianState.of(c)
    v = fock_state(c, 30)
    alpha = np.exp(-0.18) * 0.6 ** np.arange(30) / np.sqrt([float(math.factorial(k)) for k in range(30)])
    assert np.allclose(v, alpha * np.exp(0.3j * np.arange(30) ** 2), atol=1e-12)
    # the cubic gate moves p by gamma x^2 and leaves x alone
    cut = 60
    v = fock_state(LightCircuit(1).cubic(0, 0.2), cut)
    a = np.diag(np.sqrt(np.arange(1, cut)), 1)
    x, p = (a + a.T) / math.sqrt(2), (a - a.T) / (1j * math.sqrt(2))
    assert (v.conj() @ p @ v).real == pytest.approx(0.2 * 0.5, abs=1e-6) and (v.conj() @ x @ x @ v).real == pytest.approx(0.5, abs=1e-6)


# ------------------------------------------------------------------ measuring
def test_measured_quadratures_follow_the_state_and_steer_the_partner():
    c = LightCircuit(2).squeeze(0, 1.0).squeeze(1, -1.0).beamsplitter(0, 1).displace(1, 0.5)
    s, rng = GaussianState.of(c), np.random.default_rng(3)
    mean, var = s.quadrature(0, 0.4)
    values = np.array([s.homodyne(0, 0.4, seed=rng)[0] for _ in range(4000)])
    assert abs(values.mean() - mean) < 4 * math.sqrt(var / 4000) and abs(values.var() / var - 1) < 4 * math.sqrt(2 / 4000)
    value, left = s.homodyne(0, 0.0, outcome=0.7)
    # textbook rule for two correlated normal values
    mean, var = left.quadrature(1)
    before = s.cov[1, 1] - s.cov[0, 1] ** 2 / s.cov[0, 0]
    assert value == 0.7 and var == pytest.approx(before) and var < s.quadrature(1)[1] and mean == pytest.approx(s.mean[1] + s.cov[0, 1] / s.cov[0, 0] * (0.7 - s.mean[0]))
    assert left.smallest_symplectic() > 0.5 - 1e-9 and left.quadrature(0) == (0, 0.5)
    # averaged over all outcomes, measuring one mode changes nothing for the other
    points, weights = np.polynomial.hermite_e.hermegauss(40)
    m0, v0 = s.quadrature(0)
    after = [s.homodyne(0, outcome=m0 + math.sqrt(v0) * x)[1].quadrature(1) for x in points]
    weights = weights / weights.sum()
    average = sum(w * m for w, (m, _) in zip(weights, after))
    assert average == pytest.approx(s.mean[1]) and sum(w * (v + m * m) for w, (m, v) in zip(weights, after)) - average**2 == pytest.approx(s.cov[1, 1])


def test_photon_patterns_are_sampled_with_their_probabilities():
    c = LightCircuit(3).squeeze(0, 0.6).squeeze(1, 0.5).beamsplitter(0, 1).beamsplitter(1, 2, 0.6, 0.4).loss(2, 0.7)
    r = gaussian_boson_sampling(c, shots=20_000, max_photons=6, seed=4)
    assert sum(r["counts"].values()) == 20_000 and 0 < r["above_limit"] < 0.05
    assert sum(r["probabilities"].values()) + r["above_limit"] == pytest.approx(1)
    for pattern, p in r["probabilities"].items():
        assert abs(r["counts"].get(pattern, 0) - 20_000 * p) < 5 * math.sqrt(20_000 * p + 1)
    p = number_probabilities(fock_state(c, 9), 3)
    assert max(abs(p[k] - v) for k, v in r["probabilities"].items() if sum(k) <= 4) < 1e-3
    with pytest.raises(ResourceLimitExceeded):
        gaussian_boson_sampling(LightCircuit(5))


def test_hafnian_and_permanent_against_their_definitions():
    rng = np.random.default_rng(0)
    for n in (1, 2, 3, 4, 5):
        a = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
        assert permanent(a) == pytest.approx(sum(np.prod([a[i, p[i]] for i in range(n)]) for p in permutations(range(n))))
        s = a + a.T

        def matchings(left):
            if not left:
                return 1
            i, *rest = left
            return s[i, i] * matchings(rest) + sum(s[i, j] * matchings([k for k in rest if k != j]) for j in rest)
        assert loop_hafnian(s) == pytest.approx(matchings(list(range(n))))
    assert loop_hafnian(np.ones((8, 8)) - np.eye(8)) == pytest.approx(105) and permanent(np.ones((6, 6))) == pytest.approx(720)


# ------------------------------------------------------------------ single photons
def test_two_photons_leave_together():
    half = np.array([[1, 1], [1, -1]]) / math.sqrt(2)
    assert abs(photon_amplitude(half, (1, 1), (1, 1))) < 1e-15 and abs(photon_amplitude(half, (1, 1), (2, 0))) ** 2 == pytest.approx(0.5)
    v = fock_state(LightCircuit(2).beamsplitter(0, 1), 4, start={(1, 1): 1})
    assert abs(v[1, 1]) < 1e-12 and abs(v[2, 0]) ** 2 == pytest.approx(0.5) and abs(v[0, 2]) ** 2 == pytest.approx(0.5)
    theta, phi = 0.4, 1.1  # the same beam splitter as a matrix for single photons
    u = np.array([[math.cos(theta), -np.exp(-1j * phi) * math.sin(theta)], [np.exp(1j * phi) * math.sin(theta), math.cos(theta)]])
    v = fock_state(LightCircuit(2).beamsplitter(0, 1, theta, phi), 6, start={(2, 1): 1})
    for end in product(range(4), repeat=2):
        assert v[end] == pytest.approx(photon_amplitude(u, (2, 1), end), abs=1e-10)


def test_the_gate_of_two_photons_works_in_one_of_nine_cases():
    r = postselected_cz()
    phase = r["gate"][0, 0] / abs(r["gate"][0, 0])
    assert np.allclose(r["gate"] / phase * 3, r["wanted"], atol=1e-12) and r["success"] == pytest.approx(1 / 9)


def test_fusion_joins_two_pairs_in_half_of_the_cases():
    r = fuse()
    assert sum(p["chance"] for p in r["patterns"]) == pytest.approx(1) and r["success"] == pytest.approx(0.5)
    for p in r["patterns"]:
        assert p["concurrence"] == pytest.approx(1 if p["success"] else 0, abs=1e-9)
    uneven = np.diag([math.cos(0.4), math.sin(0.4)])
    bad = fuse(uneven)
    assert sum(p["chance"] for p in bad["patterns"]) == pytest.approx(1) and bad["success"] == pytest.approx(math.sin(0.8) ** 2 / 2)


# ------------------------------------------------------------------ files, devices, wrong input
def test_round_trip_and_devices():
    c = some_circuit(np.random.default_rng(2), 3).kerr(0, 0.1).cubic(2, 0.05)
    assert LightCircuit.from_json(c.to_json()) == c and {g[0] for g in c.gates} == set(GATES)
    for bad in ("{}", "[]", '{"schema": "sansqrit.light/1", "modes": 1, "gates": [["squeeze", [0], [1]]]}', '{"schema": "x", "modes": 1, "gates": []}', "nonsense"):
        with pytest.raises(ValidationError):
            LightCircuit.from_json(bad)
    chip = LightDevice("chip", 3, links=((0, 1), (1, 2)), max_squeezing=0.8, transmission=0.95)
    good = LightCircuit(3).squeeze(0, 0.7).beamsplitter(1, 0).beamsplitter(1, 2).rotate(2, 1)
    assert chip.problems(good) == []
    run = chip.with_loss(good)
    assert sum(g[0] == "loss" for g in run.gates) == 6 and GaussianState.of(run).photons().sum() < GaussianState.of(good).photons().sum()
    bad = LightCircuit(4).squeeze(0, 0.9).beamsplitter(0, 2).kerr(0, 0.1).displace(1, 4)
    assert len(chip.problems(bad)) == 5
    with pytest.raises(FeatureNotAvailableError, match="not neighbours"):
        chip.with_loss(bad)


def test_wrong_input_is_refused():
    c = LightCircuit(2)
    for f in (lambda: LightCircuit(0), lambda: c.add("nothing", [0]), lambda: c.squeeze(2, 1), lambda: c.beamsplitter(0, 0), lambda: c.loss(0, 1.1), lambda: c.squeeze(0, math.nan), lambda: c.add("rotate", [0]),
              lambda: fock_state(c, 1), lambda: GaussianState(2).number_probability((1,)), lambda: GaussianState(1).number_probability((-1,)), lambda: fuse(np.eye(2))):
        with pytest.raises(ValidationError):
            f()
    for f in (lambda: fock_state(LightCircuit(8), 16), lambda: GaussianState(1).number_probability((15,)), lambda: permanent(np.eye(21)), lambda: loop_hafnian(np.eye(29))):
        with pytest.raises(ResourceLimitExceeded):
            f()
    assert not c.gates and np.allclose(sum(k.T @ k for k in loss_kraus(0.3, 9)), np.eye(9)) and len(loss_kraus(1.0, 5)) == 1


# ------------------------------------------------------------------ the release
def test_version_and_rows():
    import importlib

    import sansqrit as sq
    from sansqrit import catalog
    from sansqrit.catalog.status_a33 import CHANGES
    rows = {r["id"]: r for r in catalog.rows()}
    assert sq.__version__ == "2.0.0a33" and len(CHANGES) == 43
    assert all(rows[k]["status"] == v[0] == "available" and rows[k]["apis"] == v[1] and rows[k]["note"] == v[2] and len(v[2]) <= 240 for k, v in CHANGES.items())
    for _, apis, _ in CHANGES.values():
        for a in apis:
            _, module, name = a.split(".")
            assert getattr(importlib.import_module("sansqrit." + module), name)
    for name in ("GaussianState", "AtomProgram", "quantum_anneal", "cancel_errors", "Peps"):
        assert callable(getattr(sq, name))
