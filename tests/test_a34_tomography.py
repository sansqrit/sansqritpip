"""Learning states and operations from counts: against the true ones, and against simpler methods at equal cost."""
import math

import numpy as np
import pytest
from scipy.linalg import expm

from sansqrit.errors import ResourceLimitExceeded, ValidationError
from sansqrit.quantum.information import amplitude_damping, choi_to_kraus, kraus_to_choi, pauli_transfer
from sansqrit.tomography_a34 import (GateSet, adaptive_tomography, averages_from_settings, chosen_settings, direct_fidelity, few_settings, gate_set_tomography, nearest_channel, nearest_state, process_tomography, random_settings,
                                     with_bootstrap, word_matrix)

X, Y, Z = word_matrix("X"), word_matrix("Y"), word_matrix("Z")


def vector(rng, d):
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    return v / np.linalg.norm(v)


def ghz(n):
    v = np.zeros(1 << n)
    v[[0, -1]] = 2**-0.5
    return v


def turn(axis, angle):
    return expm(-0.5j * angle * axis)


# ------------------------------------------------------------------ states
def test_nearest_state():
    rng = np.random.default_rng(0)
    m = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    m = m + m.conj().T
    r = nearest_state(m)
    assert np.trace(r).real == pytest.approx(1) and np.linalg.eigvalsh(r)[0] > -1e-12
    for _ in range(200):  # no other state is closer
        g = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
        s = g @ g.conj().T
        s /= np.trace(s).real
        near = 0.9 * r + 0.1 * s
        assert np.linalg.norm(near - m) >= np.linalg.norm(r - m) - 1e-12


def test_few_settings_are_enough_for_pure_states():
    rng = np.random.default_rng(1)
    for seed in range(3):
        v = vector(rng, 16)
        few, many = (few_settings(v, 100, n, seed=seed) for n in (1_000_000, 100_000_000))
        # what is left is shot noise: a hundred times more shots, about ten times less error; the simple estimate stays wrong
        assert 5 < (1 - few["fidelity"]) / (1 - many["fidelity"]) < 20 and many["fidelity"] > 0.995 > 0.9 > many["plain_fidelity"] and many["settings"] < many["all_settings"] / 2
    # rank three has 87 free numbers: 60 settings cannot find them, however many shots are spent
    w = np.array([vector(rng, 16) for _ in range(3)])
    rho = (w.T @ w.conj()) / 3
    few, more = few_settings(rho, 60, 400_000_000, seed=1)["fidelity"], few_settings(rho, 200, 400_000_000, seed=1)["fidelity"]
    assert more > 0.995 and few < 0.95


def test_turned_directions_help_for_almost_pure_states():
    rng, shots, means = np.random.default_rng(2), (3000, 30_000, 300_000), []
    for n in shots:
        r = [adaptive_tomography(vector(rng, 2), n, seed=k) for k in range(25)]
        means.append((np.mean([x["infidelity"] for x in r]), np.mean([x["fixed_infidelity"] for x in r])))
    a, f = np.array(means).T
    slope = lambda y: np.polyfit(np.log(shots), np.log(y), 1)[0]
    assert slope(a) < -0.85 and slope(f) > slope(a) + 0.15 and f[-1] > 3 * a[-1]
    two = [adaptive_tomography(vector(rng, 4), 60_000, seed=k) for k in range(5)]
    assert np.mean([x["infidelity"] for x in two]) < np.mean([x["fixed_infidelity"] for x in two])


def test_direct_fidelity_keeps_its_promise():
    v = ghz(4)
    rho = 0.85 * np.outer(v, v) + 0.15 * np.eye(16) / 16
    exact = 0.85 + 0.15 / 16
    out = [direct_fidelity(v, rho, error=0.05, risk=0.1, seed=k) for k in range(40)]
    assert sum(abs(r["fidelity"] - exact) > r["within"] for r in out) <= 8 and out[0]["exact"] == pytest.approx(exact)
    assert np.mean([r["fidelity"] for r in out]) == pytest.approx(exact, abs=0.01) and out[0]["settings"] <= 16  # only the words that the target has
    rng = np.random.default_rng(3)
    w = vector(rng, 8)
    r = direct_fidelity(w, vector(rng, 8), seed=1)
    assert abs(r["fidelity"] - r["exact"]) < 0.1


# ------------------------------------------------------------------ many averages
def test_chosen_settings_beat_random_ones():
    rng = np.random.default_rng(4)
    n = 8
    words = ["".join(w) for w in rng.choice(list("IXYZ"), (40, n), p=[0.4, 0.2, 0.2, 0.2])] + ["Z" * n, "X" * n]
    count = 600
    chosen, plain = chosen_settings(words, count), random_settings(n, count, seed=1)
    seen = lambda s: [sum(all(b in ("I", a) for a, b in zip(x, w)) for x in s) for w in words]
    assert min(seen(chosen)) >= 8 and min(seen(plain)) <= 1
    v = vector(rng, 1 << n)
    a, b = averages_from_settings(v, words, chosen, seed=2), averages_from_settings(v, words, plain, seed=2)
    true = [np.vdot(v, _apply(w, v)).real for w in words]
    err = lambda r: math.sqrt(np.mean([(1.0 if m is None else m - t) ** 2 for m, t in zip(r["means"], true)]))
    assert err(a) < 0.6 * err(b) and a["times"] == seen(chosen) and a["shots"] == count
    # a word that is in every setting is measured in every shot
    assert chosen_settings(["ZZ"], 5) == ["ZZ"] * 5 and averages_from_settings(ghz(2), ["XX", "YY"], ["XX"] * 10)["means"] == [1.0, None]


def _apply(word, v):
    n = len(word)
    t = v.reshape((2,) * n)
    for q, a in enumerate(word):
        t = np.moveaxis(np.tensordot(word_matrix(a), t, axes=(1, q)), 0, q)
    return t.ravel()


# ------------------------------------------------------------------ operations
def test_operations_are_recovered():
    u = turn(X, math.pi / 2)
    ks = [u @ k for k in amplitude_damping(0.08)]
    r = process_tomography(ks, target=u, shots=300_000, seed=1)
    assert r["distance"] < 0.02 and r["interval"][0] < r["exact"] < r["interval"][1] and r["interval"][1] - r["interval"][0] < 0.02
    choi_to_kraus(r["choi"])  # a valid operation
    cz = np.diag([1, 1, 1, -1]).astype(complex)
    noisy = [math.sqrt(0.94) * cz, math.sqrt(0.04) * cz @ word_matrix("XI"), math.sqrt(0.02) * cz @ word_matrix("ZY")]
    r = process_tomography(noisy, target=cz, shots=500_000, repeats=30, seed=2)
    assert r["exact"] == pytest.approx(0.94) and abs(r["process_fidelity"] - 0.94) < 0.02 and r["distance"] < 0.06 and r["settings"] == 144
    inside = sum(lo < 0.9 < hi for lo, hi in (process_tomography([math.sqrt(0.9) * u, math.sqrt(0.1) * u @ Z], target=u, shots=12_000, repeats=60, seed=k)["interval"] for k in range(40)))
    assert inside >= 33


def test_nearest_channel():
    rng = np.random.default_rng(5)
    c = kraus_to_choi(amplitude_damping(0.3))
    assert np.allclose(nearest_channel(c), c, atol=1e-8)
    e = rng.normal(size=(4, 4))
    out = nearest_channel(c + 0.2 * (e + e.T))
    assert np.linalg.eigvalsh(out)[0] > -1e-9 and np.allclose(np.trace(out.reshape(2, 2, 2, 2), axis1=1, axis2=3), np.eye(2))


def device():
    shrink = lambda p: [math.sqrt(1 - 3 * p / 4) * np.eye(2), *(math.sqrt(p / 4) * m for m in (X, Y, Z))]
    gates = {"X": [k @ turn(X, math.pi / 2 + 0.03) for k in shrink(0.01)], "Y": [k @ turn(Y + 0.02 * Z, math.pi / 2 - 0.02) for k in shrink(0.006)], "I": [k @ turn(Z, 0.015) for k in amplitude_damping(0.004)]}
    ideal = {"X": [turn(X, math.pi / 2)], "Y": [turn(Y, math.pi / 2)], "I": [np.eye(2)]}
    return GateSet.of(gates, wrong_start=0.03, reads_1_for_0=0.02, reads_0_for_1=0.06), GateSet.of(ideal), gates


def test_gate_sets_without_trusting_anything():
    real, ideal, gates = device()
    assert np.allclose(real.gates["X"], pauli_transfer(gates["X"])[1])
    r = gate_set_tomography(real, ideal, shots=2000, seed=1)
    assert 0.8 < r["fit"] < 1.2
    rng, z = np.random.default_rng(6), []
    for _ in range(40):  # sequences that were not measured
        q = rng.choice(["X", "Y", "I"], int(rng.integers(5, 40))).tolist()
        p, s = r["predict"](q)
        z.append((p - real.chance(q)) / s)
        assert s < 0.02
    assert np.sqrt(np.mean(np.square(z))) < 2.5
    for g in "XYI":  # quantities that every description shares
        a, b = (np.sort_complex(np.linalg.eigvals(m[g])) for m in (r["gates"], real.gates))
        assert np.allclose(a, b, atol=2.5e-3)
    # the turn of the gate is found much better than a single shot number allows
    angle = max(np.angle(np.linalg.eigvals(r["gates"]["X"])))
    assert abs(angle - (math.pi / 2 + 0.03)) < 1.5e-3
    # the usual method blames the gate for errors of preparation and reading
    wrong = 1 - r["fidelity"]["I"]
    seen = GateSet.of({"I": [np.eye(2)]}, wrong_start=0.03, reads_1_for_0=0.02, reads_0_for_1=0.06).chance([])
    assert seen > 0.04 > 5 * wrong


def test_long_sequences_make_angles_sharper():
    real, ideal, _ = device()
    errors = []
    for depths in ((1,), (1, 2, 4, 8, 16, 32)):
        e = [max(np.angle(np.linalg.eigvals(gate_set_tomography(real, ideal, depths=depths, shots=500, seed=k)["gates"]["X"]))) - math.pi / 2 - 0.03 for k in range(4)]
        errors.append(np.sqrt(np.mean(np.square(e))))
    assert errors[1] < errors[0] / 4


def test_ranges_for_any_number():
    v = np.array([1, 0, 0, 1]) / math.sqrt(2)
    rho = 0.8 * np.outer(v, v) + 0.2 * np.eye(4) / 4
    purity = lambda r: float(np.sum(abs(r) ** 2))
    out = [with_bootstrap(purity, rho, 9000, repeats=40, seed=k) for k in range(20)]
    assert sum(r["interval"][0] <= r["exact"] <= r["interval"][1] for r in out) >= 16 and out[0]["exact"] == pytest.approx(purity(rho))


def test_wrong_input_is_refused():
    v = ghz(2)
    real, ideal, _ = device()
    for f in (lambda: word_matrix("Q"), lambda: few_settings(v, 16, 100), lambda: adaptive_tomography(v, 10), lambda: direct_fidelity(v, v, error=0), lambda: chosen_settings(["XX", "X"], 3), lambda: averages_from_settings(v, ["XXX"], ["XX"]),
              lambda: process_tomography([np.eye(2)], shots=3), lambda: GateSet({"X": np.zeros((4, 4))}, [1, 0, 0, 1], [0, 0, 0, 0]), lambda: gate_set_tomography(real, ideal, shots=1), lambda: with_bootstrap(np.trace, v, 10)):
        with pytest.raises(ValidationError):
            f()
    with pytest.raises(ResourceLimitExceeded):
        few_settings(ghz(6), 10, 100)


def test_uncertainty_of_the_other_methods():
    from sansqrit.tomography_a34 import error_radius
    rng, inside, distance = np.random.default_rng(6), 0, lambda a, b: np.abs(np.linalg.eigvalsh(a - b)).sum() / 2
    for k in range(12):
        v = rng.normal(size=4) + 1j * rng.normal(size=4)
        v /= np.linalg.norm(v)
        rho = 0.97 * np.outer(v, v.conj()) + 0.03 * np.eye(4) / 4
        for method in (lambda s, j: few_settings(s, 12, 24_000, seed=j)["state"], lambda s, j: adaptive_tomography(s, 6000, seed=j)["state"]):
            got = method(rho, 1000 + k)
            r = error_radius(method, got, repeats=20, seed=50 * k)
            assert 0 < r["mean"] < r["radius"] < 0.2
            inside += distance(got, rho) <= r["radius"]
    assert inside >= 19  # of 24
    # means of words: the stated error is the scatter
    state = np.array([1, 0, 0, 1]) / math.sqrt(2)
    runs = [averages_from_settings(state, ["ZZ", "ZI"], ["ZZ"] * 50, seed=k) for k in range(300)]
    assert np.std([r["means"][1] for r in runs]) == pytest.approx(np.mean([r["errors"][1] for r in runs]), rel=0.15)
    assert all(r["means"][0] == 1 and 0 < r["errors"][0] < 0.06 for r in runs)
    assert averages_from_settings(state, ["XX"], ["ZZ"])["errors"] == [None]
    with pytest.raises(ValidationError):
        error_radius(lambda s, k: s, np.eye(2) / 2, repeats=3)
