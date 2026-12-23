"""Contextuality, discord and capacities against known values, and estimates from counts against the exact numbers."""
import math
from itertools import product

import numpy as np
import pytest
from scipy.optimize import minimize_scalar

from sansqrit.errors import ResourceLimitExceeded, ValidationError
from sansqrit.links_a34 import density as pair_state
from sansqrit.links_a34 import werner
from sansqrit.qkd_a34 import chsh_value
from sansqrit.quantum.information import amplitude_damping
from sansqrit.resources_a34 import (assisted_capacity, capacity_from_counts, classical_capacity, contextual_fraction, discord, fraction_from_counts, magic_square, pentagon, quantum_capacity, table_of)
from sansqrit.tomography_a34 import with_bootstrap, word_matrix

X, Y, Z, I = (word_matrix(a) for a in "XYZI")


def h(p):
    return 0.0 if p <= 0 or p >= 1 else -p * math.log2(p) - (1 - p) * math.log2(1 - p)


def depolarizing(p):
    return [math.sqrt(1 - 3 * p / 4) * I, *(math.sqrt(p / 4) * m for m in (X, Y, Z))]


def bell(rho):
    s = math.sqrt(0.5)
    ops = {"a0": np.kron(Z, I), "a1": np.kron(X, I), "b0": np.kron(I, s * (Z + X)), "b1": np.kron(I, s * (Z - X))}
    return table_of(rho, ops, [("a0", "b0"), ("a0", "b1"), ("a1", "b0"), ("a1", "b1")])


# ------------------------------------------------------------------ contextuality
def test_known_fractions():
    assert contextual_fraction(bell(pair_state(werner(1))))["fraction"] == pytest.approx(math.sqrt(2) - 1)
    box = {(a, b): {(x, y): 0.5 * ((x ^ y) == (a == "a1" and b == "b1")) for x, y in product((0, 1), repeat=2)} for a in ("a0", "a1") for b in ("b0", "b1")}
    assert contextual_fraction(box)["fraction"] == pytest.approx(1)
    for f in (0.9, 0.8, 0.6):  # half of the violation of the inequality, zero below 2
        s = chsh_value(werner(f))
        assert contextual_fraction(bell(pair_state(werner(f))))["fraction"] == pytest.approx(max(0, (s - 2) / 2), abs=1e-9)
    state, ops, contexts = pentagon()
    t = table_of(state, ops, contexts)
    total = sum(p[1, 0] + p[0, 1] for p in t.values())  # neighbours that differ: at most 4 for fixed results
    assert contextual_fraction(t)["fraction"] == pytest.approx(total - 4) and total == pytest.approx(2 * math.sqrt(5))
    ops, contexts = magic_square()
    for rho in (np.eye(4) / 4, np.eye(4)[0]):
        assert contextual_fraction(table_of(rho, ops, contexts))["fraction"] == pytest.approx(1)


def test_the_inequality_holds_for_every_fixed_assignment():
    r = contextual_fraction(bell(pair_state(werner(0.95))))
    for fixed in product((0, 1), repeat=4):
        value = dict(zip(r["measurements"], fixed))
        assert sum(w[tuple(value[a] for a in c)] for c, w in r["test"].items()) >= 1 - 1e-9
    t = bell(pair_state(werner(0.95)))
    assert sum(w * t[c][o] for c, row in r["test"].items() for o, w in row.items()) == pytest.approx(1 - r["fraction"])


def test_fractions_from_counts():
    t = bell(pair_state(werner(0.95)))
    out = [fraction_from_counts(t, 400, seed=k) for k in range(150)]
    exact = out[0]["exact"]
    for name, side in (("at_least", 1), ("raw", -1)):  # not above, and not below, up to the scatter of the mean
        v = np.array([r[name] for r in out])
        assert side * (v.mean() - exact) < 3 * v.std() / math.sqrt(len(v))
    assert sum(r["at_least"] - 2 * r["error"] > exact for r in out) <= 9 and fraction_from_counts(t, 100_000)["at_least"] == pytest.approx(exact, abs=0.02)
    none = [fraction_from_counts(bell(np.eye(4) / 4), 100, seed=k) for k in range(100)]  # noise looks contextual in raw counts only
    assert np.mean([r["raw"] for r in none]) > 0.02 and np.mean([r["at_least"] for r in none]) < 0.01


# ------------------------------------------------------------------ discord
def test_discord_against_known_formulas():
    rng = np.random.default_rng(1)
    for _ in range(6):
        while True:
            c = rng.uniform(-1, 1, 3)
            rho = (np.eye(4) + sum(a * np.kron(m, m) for a, m in zip(c, (X, Y, Z)))) / 4
            w = np.linalg.eigvalsh(rho)
            if w[0] >= 0:
                break
        k = max(abs(c))
        classical = (1 + k) / 2 * math.log2(1 + k) + ((1 - k) / 2 * math.log2(1 - k) if k < 1 else 0)
        r = discord(rho)
        total = 2 + sum(x * math.log2(x) for x in w if x > 1e-15)
        assert r["classical"] == pytest.approx(classical, abs=1e-7) and r["discord"] == pytest.approx(total - classical, abs=1e-7)
    # results of the measured qubit that are already classical: no discord, although the qubits are correlated
    plus = np.full((2, 2), 0.5)
    rho = 0.6 * np.kron(plus, np.diag([1, 0])) + 0.4 * np.kron(np.diag([0.3, 0.7]), np.diag([0, 1]))
    assert discord(rho)["discord"] == pytest.approx(0, abs=1e-8) and discord(rho)["correlation"] > 0.1
    # the other way round it is not zero, without any entanglement
    swapped = rho.reshape(2, 2, 2, 2).transpose(1, 0, 3, 2).reshape(4, 4)
    assert discord(swapped)["discord"] > 0.01
    v = np.array([math.cos(0.4), 0, 0, math.sin(0.4)])
    assert discord(v)["discord"] == pytest.approx(h(math.cos(0.4) ** 2), abs=1e-7)


def test_discord_from_counts():
    r = with_bootstrap(lambda s: discord(s)["discord"], pair_state(werner(0.85)), 40_000, repeats=25, seed=2)
    assert r["interval"][0] < r["exact"] < r["interval"][1] and r["interval"][1] - r["interval"][0] < 0.1


# ------------------------------------------------------------------ capacities
def test_capacities_of_standard_channels():
    for p in (0.05, 0.2):
        flip = [math.sqrt(1 - p) * I, math.sqrt(p) * Z]
        assert classical_capacity(flip)["value"] == pytest.approx(1, abs=1e-5) and quantum_capacity(flip)["value"] == pytest.approx(1 - h(p), abs=1e-7) and quantum_capacity(flip)["exact"] and assisted_capacity(flip)["value"] == pytest.approx(2 - h(p), abs=1e-7)
        c = classical_capacity(depolarizing(p))
        assert c["value"] <= 1 - h(p / 2) + 1e-9 <= c["at_most"] + 2e-9 and c["at_most"] - c["value"] < 1e-5
        q = np.array([1 - 3 * p / 4, *[p / 4] * 3])
        assert assisted_capacity(depolarizing(p))["value"] == pytest.approx(2 + q @ np.log2(q), abs=1e-7) and not quantum_capacity(depolarizing(p))["exact"]
        assert quantum_capacity(depolarizing(p))["value"] == pytest.approx(max(0, 1 + q @ np.log2(q)), abs=1e-7)


def test_capacities_of_energy_loss():
    for g in (0.1, 0.35, 0.6):
        ks = amplitude_damping(g)
        best = lambda f: -minimize_scalar(lambda x: -f(x), bounds=(0, 1), method="bounded", options={"xatol": 1e-10}).fun
        q = best(lambda x: h((1 - g) * x) - h(g * x)) if g < 0.5 else 0
        c = best(lambda x: h((1 - g) * x) - h((1 + math.sqrt(1 - 4 * g * (1 - g) * x * x)) / 2))
        r = classical_capacity(ks)
        assert quantum_capacity(ks)["value"] == pytest.approx(q, abs=1e-6) and r["value"] == pytest.approx(c, abs=2e-5) and r["value"] <= r["at_most"]
        e = best(lambda x: h(x) + h((1 - g) * x) - h(g * x))
        assert assisted_capacity(ks)["value"] == pytest.approx(e, abs=1e-6) and r["value"] < e


def test_no_ensemble_beats_the_upper_limit():
    rng = np.random.default_rng(3)
    m = rng.normal(size=(6, 2)) + 1j * rng.normal(size=(6, 2))
    q, _ = np.linalg.qr(m)
    ks = [q[2 * k:2 * k + 2] for k in range(3)]
    r = classical_capacity(ks)
    entropy = lambda s: -sum(x * math.log2(x) for x in np.linalg.eigvalsh(s) if x > 1e-14)
    send = lambda n: sum(k @ ((I + n[0] * X + n[1] * Y + n[2] * Z) / 2) @ k.conj().T for k in ks)
    weights, signals = np.array([w for w, _ in r["signals"]]), [n for _, n in r["signals"]]
    assert weights.sum() == pytest.approx(1, abs=1e-3) and all(np.linalg.norm(n) == pytest.approx(1) for n in signals)
    # the stated signals reach the value
    mean = sum(w * send(n) for w, n in zip(weights / weights.sum(), signals))
    assert entropy(mean) - sum(w * entropy(send(n)) for w, n in zip(weights / weights.sum(), signals)) == pytest.approx(r["value"], abs=1e-3)
    # no signal at all is farther from their mean than the upper limit, which proves that limit
    values, vectors = np.linalg.eigh(mean)
    log = (vectors * np.log2(values)) @ vectors.conj().T
    points = rng.normal(size=(4000, 3))
    far = max(-entropy(send(n)) - np.trace(send(n) @ log).real for n in points / np.linalg.norm(points, axis=1)[:, None])
    assert far <= r["at_most"] + 1e-3 and r["at_most"] - r["value"] < 1e-4


def test_capacity_from_counts():
    r = capacity_from_counts(amplitude_damping(0.15), 200_000, kind="quantum", repeats=12, seed=4)
    assert abs(r["value"] - r["exact"]) < 0.05 and r["interval"][0] < r["interval"][1] < 1.05
    a = capacity_from_counts([math.sqrt(0.9) * I, math.sqrt(0.1) * Z], 100_000, kind="assisted", repeats=12, seed=5)
    assert a["exact"] == pytest.approx(2 - h(0.1), abs=1e-6) and abs(a["value"] - a["exact"]) < 0.08


def test_wrong_input_is_refused():
    for f in (lambda: contextual_fraction({}), lambda: contextual_fraction({("a",): {(0,): 0.5}}), lambda: table_of(np.eye(2) / 2, {"x": X, "z": Z}, [("x", "z")]), lambda: table_of(np.eye(2), {"x": X}, [("x",)]), lambda: fraction_from_counts({("a",): {(0,): 1.0}}, 1),
              lambda: discord(np.eye(2) / 2), lambda: classical_capacity([np.eye(4)]), lambda: quantum_capacity([X, X]), lambda: capacity_from_counts([I], 1000, kind="x")):
        with pytest.raises(ValidationError):
            f()
    with pytest.raises(ResourceLimitExceeded):
        contextual_fraction({(f"m{k}",): {(0,): 1.0} for k in range(17)})
