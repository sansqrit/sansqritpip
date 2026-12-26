"""Leakage, neighbours, crosstalk and systematic rotations: against formulas, full simulation and complete enumeration."""
import math
from itertools import product

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from sansqrit.errors import ResourceLimitExceeded, ValidationError
from sansqrit.leakage_a33 import CorrelatedNoise, LeakyMemory, Transmons, coherent_memory, crosstalk_memory, leakage_run, leaky_memory, spectator_phase
from sansqrit.qec_a22 import UnionFindDecoder, logical_error_rate, phenomenological_model, rotated_surface

TAU = 2 * math.pi


# ------------------------------------------------------------------ levels
def test_unwanted_coupling_agrees_with_the_formula_when_it_is_small():
    pair = lambda j, gap=0.12, levels=4: Transmons((TAU * 5.0, TAU * (5.0 - gap)), (TAU * -0.33, TAU * -0.33), {(0, 1): TAU * j}, levels)
    for j in (0.0005, 0.001, 0.002):
        assert pair(j).zz() == pytest.approx(pair(j).zz_formula(), rel=0.01)
    off = [abs(pair(j).zz() / pair(j).zz_formula() - 1) for j in (0.005, 0.01, 0.02)]
    assert all(b / a == pytest.approx(4, rel=0.05) for a, b in zip(off, off[1:]))  # the next term grows with the square of the coupling
    assert pair(0.002).zz(1, 0) == pytest.approx(pair(0.002).zz()) and pair(0.002).zz_formula(1, 0) == pytest.approx(pair(0.002).zz_formula())
    assert pair(0.003, levels=3).zz() == pytest.approx(pair(0.003, levels=6).zz(), rel=1e-3)  # more levels change nothing
    with pytest.raises(ValidationError, match="resonance"):
        pair(0.005, gap=0.0).zz()
    # a transmon in between carries the coupling to a pair without a direct one
    three = Transmons((TAU * 5.0, TAU * 5.6, TAU * 4.9), (TAU * -0.33,) * 3, {(0, 1): TAU * 0.03, (1, 2): TAU * 0.03})
    assert abs(three.zz(0, 2)) > 0 and three.zz_formula(0, 2) == 0


def test_leakage_follows_an_independent_solver_and_all_levels_are_kept():
    alpha, duration = TAU * -0.3, 9.0
    r = leakage_run(alpha, duration, pulses=3)
    k, a = np.arange(5), np.diag(np.sqrt(np.arange(1, 5)), 1)

    def slope(t, y):
        w = math.pi / duration * (1 - math.cos(TAU * t / duration))
        return -1j * ((np.diag(alpha / 2 * k * (k - 1)) + w * (a + a.T) / 2) @ y)
    y = np.eye(5, dtype=complex)[0]
    for n in range(3):
        y = solve_ivp(slope, (0, duration), y, method="DOP853", rtol=1e-10, atol=1e-12).y[:, -1]
        assert (np.abs(y[2:]) ** 2).sum() == pytest.approx(r["leaked"][n], rel=2e-3)
    assert r["norm_error"] < 1e-12 and np.allclose(r["pulse"].conj().T @ r["pulse"], np.eye(5)) and len(r["assumptions"]) == 4
    # more time or a derivative on the other quadrature leaks less; the number of levels converges
    assert leakage_run(alpha, 14.0)["per_pulse"] < r["per_pulse"] and leakage_run(alpha, duration, drag=1.0)["per_pulse"] < r["per_pulse"] / 5
    off = [abs(leakage_run(alpha, duration, levels=n)["per_pulse"] / leakage_run(alpha, duration, levels=8)["per_pulse"] - 1) for n in (3, 4, 5, 6)]
    assert off[0] > 1 and off[1] > 0.01 and off[2] < 1e-3 and off[3] < 1e-5  # three levels alone are wrong by more than a factor of two
    many = leakage_run(alpha, duration, pulses=200)["leaked"]  # it does not simply add up: amplitudes interfere
    assert max(many) > 2 * many[0] and any(b < a for a, b in zip(many, many[1:])) and max(many) <= 1


# ------------------------------------------------------------------ neighbours
def test_echo_of_one_qubit_removes_what_echo_of_all_keeps():
    zz, t = [0.7, -0.4, 1.1], 1.7
    for neighbours in ("ground", "excited", "plus"):
        for echo in ("none", "together", "alone"):
            r = spectator_phase(zz, t, neighbours=neighbours, echo=echo)
            assert r["simulated"] == pytest.approx(r["coherence"], abs=1e-12)
            if echo == "alone":
                assert r["coherence"] == 1
            elif neighbours == "plus":
                assert r["coherence"].real == pytest.approx(np.prod([math.cos(z * t / 2) for z in zz]))  # entangled with the neighbours, not only rotated
            else:
                assert abs(r["coherence"]) == pytest.approx(1) and abs(np.angle(r["coherence"])) == pytest.approx(abs(sum(zz)) * t / 2)


# ------------------------------------------------------------------ correlated noise
EVENTS = [(0.08, {0: "X", 1: "X"}), (0.05, {1: "Z", 2: "Y"}), (0.03, {0: "Y"}), (0.04, {0: "Z", 1: "Y", 2: "X"})]


def test_correlations_are_exact_and_visible_in_samples():
    noise, rng = CorrelatedNoise(EVENTS), np.random.default_rng(0)
    v = rng.normal(size=8) + 1j * rng.normal(size=8)
    rho = np.outer(v, v.conj()) / np.vdot(v, v)
    after = noise.apply(rho)
    m = {"I": np.eye(2), "X": np.array([[0, 1], [1, 0]]), "Y": np.array([[0, -1j], [1j, 0]]), "Z": np.diag([1, -1])}
    for word in product("IXYZ", repeat=3):
        o = np.kron(np.kron(m[word[2]], m[word[1]]), m[word[0]])
        assert np.trace(o @ after) == pytest.approx(noise.damping(dict(enumerate(word))) * np.trace(o @ rho), abs=1e-12)
    flips = noise.flips(3, 200_000, seed=1)
    for a, b in ((0, 1), (0, 2), (1, 2)):
        assert np.corrcoef(flips[:, a], flips[:, b])[0, 1] == pytest.approx(noise.flip_correlation(a, b), abs=0.012)
    assert noise.flip_correlation(0, 1) > 0.5


def test_a_description_per_qubit_misses_the_correlation():
    noise = CorrelatedNoise(EVENTS)
    alone = noise.without_correlation()
    for q in range(3):
        for s in "XYZ":
            assert alone.damping({q: s}) == pytest.approx(noise.damping({q: s}))
    assert abs(alone.flip_correlation(0, 1)) < 1e-12 and alone.damping({0: "Z", 1: "Z"}) < noise.damping({0: "Z", 1: "Z"}) - 0.05


# ------------------------------------------------------------------ systematic rotations in a code
@pytest.mark.parametrize("d, angle, rounds", [(3, 0.5, 1), (3, 0.5, 4), (5, 0.8, 3)])
def test_rotations_in_the_code_against_the_whole_state(d, angle, rounds):
    turn = np.array([[math.cos(angle / 2), -1j * math.sin(angle / 2)], [-1j * math.sin(angle / 2), math.cos(angle / 2)]])
    u = np.eye(1)
    for _ in range(d):
        u = np.kron(turn, u)
    k = np.arange(2**d)
    rho = np.zeros((2**d, 2**d), complex)
    rho[0, 0] = 1
    for _ in range(rounds):
        rho, new = u @ rho @ u.conj().T, 0
        for error in range(2 ** (d - 1)):  # every syndrome: keep the two states that fit, then flip the smaller error back
            smaller = min(error, 2**d - 1 - error, key=lambda e: bin(e).count("1"))
            keep = np.isin(k, (error, 2**d - 1 - error))
            part = np.where(np.outer(keep, keep), rho, 0)
            new = new + part[np.ix_(k ^ smaller, k ^ smaller)]
        rho = new
    r = coherent_memory(d, angle, rounds, shots=20_000, seed=1)
    assert rho[-1, -1].real == pytest.approx(r["exact"], abs=1e-12) and rho[0, 0].real + rho[-1, -1].real == pytest.approx(1)
    assert abs(r["rate"] - r["exact"]) < 4.5 * math.sqrt(r["exact"] / 20_000) and r["interval"][0] <= r["rate"] <= r["interval"][1] and 0 < r["decoder_seconds"] < 1e-2


def test_systematic_rotations_add_up_and_random_flips_do_not():
    one = coherent_memory(3, 0.1, 1, shots=10)
    assert one["exact"] == pytest.approx(one["as_random_flips"])  # one round: no difference
    many = coherent_memory(3, 0.1, 2000, shots=10)
    assert many["exact"] > 1.5 * many["as_random_flips"]
    assert coherent_memory(5, 0.1, 2000, shots=10)["exact"] < many["exact"] / 20  # a larger code still helps


# ------------------------------------------------------------------ leakage in a code
def play_known(m, leaks, bits):
    """A run in which exactly the given (round, qubit) leak and all random answers are given."""
    d, order, at = m.d, iter(bits), {"t": 0, "j": 0}
    sequence = []
    away = set()
    for t in range(m.rounds):
        for j in range(d):
            if j in away:
                sequence.append(0.0)  # comes back at once
                away.remove(j)
            else:
                sequence.append(0.0 if (t, j) in leaks else 1.0)
                if (t, j) in leaks:
                    away.add(j)
        sequence += [1.0] * sum(i not in away and i + 1 not in away for i in range(d - 1))
    numbers = iter(sequence)
    out = m.play(lambda: next(numbers), lambda: next(order))
    assert next(numbers, None) is None and at
    return out


def test_every_single_leak_is_corrected_when_it_is_known():
    m = LeakyMemory(3, 3, leak=0.01, back=1.0)
    failed = {False: 0, True: 0}
    for t, j in product(range(3), range(3)):
        checks = (j > 0) + (j < 2)
        for bits in product((0, 1), repeat=checks + 1):
            detectors, truth, touched = play_known(m, {(t, j)}, bits)
            assert touched
            for aware in failed:
                failed[aware] += m.wrong(detectors, truth, touched, aware=aware)
    assert failed == {False: failed[False], True: 0}


def test_without_leakage_it_is_the_usual_memory_and_knowing_helps():
    m = LeakyMemory(5, 4, p=0.06, q=0.06)
    model = phenomenological_model(m.code, 4, 0.06, 0.06)
    usual, ours = logical_error_rate(model, UnionFindDecoder(model), shots=4000, seed=5), m.run(shots=3000, seed=2)
    # the last round of the usual model flips data once more
    assert ours["runs_with_leakage"] == 0 and ours["aware"]["rate"] == ours["unaware"]["rate"] and 0.4 < ours["aware"]["rate"] / usual["logical_error_rate"] < 1.1
    r = leaky_memory(5, 5, p=0.01, q=0.01, leak=0.04, back=0.5, shots=1500, seed=3)
    assert r["runs_with_leakage"] > 500 and r["aware"]["interval"][1] < r["unaware"]["interval"][0] and r["aware"]["decoder_seconds"] > 0
    slow = leaky_memory(5, 5, p=0.01, q=0.01, leak=0.04, back=0.05, shots=1500, seed=3)
    assert slow["unaware"]["rate"] > r["unaware"]["rate"]  # leaked qubits that stay away do more harm


# ------------------------------------------------------------------ crosstalk in a code
def test_a_decoder_that_knows_pairs_is_better():
    code = rotated_surface(5)
    r = crosstalk_memory(code, 0.002, 0.015, shots=2000, seed=1)
    assert r["aware"]["interval"][1] < r["unaware"]["interval"][0] and r["pairs"] > 20 and 0.05 < r["error_per_qubit"] < 0.12
    none = crosstalk_memory(code, 0.05, 0.0, shots=600, seed=1)
    assert none["aware"]["rate"] == none["unaware"]["rate"] and none["error_per_qubit"] == pytest.approx(0.05)
    # known fault: one pair along the logical operator of the smallest code is a logical error for the decoder that expects single errors
    three = rotated_surface(3)
    logical = [int(q) for q in np.flatnonzero(np.asarray(three.lx)[0])]
    pair = sum(1 << q for q in logical[:2])
    both = crosstalk_memory(three, 0.01, 0.04, pairs=[tuple(logical[:2])], shots=6000, seed=2)
    # every error with its chance: the best possible decoder picks the likelier class for each syndrome
    chance, hz, lz = {}, np.asarray(three.hz) % 2, np.asarray(three.lz)[0] % 2
    for e in range(512):
        for hit, p in ((0, 0.96), (pair, 0.04)):
            bits = np.array([(e ^ hit) >> q & 1 for q in range(9)])
            key = tuple(hz @ bits % 2)
            chance.setdefault(key, [0.0, 0.0])[int(lz @ bits % 2)] += p * 0.01 ** e.bit_count() * 0.99 ** (9 - e.bit_count())
    best = sum(map(min, chance.values()))
    assert both["aware"]["interval"][0] < best < both["aware"]["interval"][1] and both["unaware"]["interval"][0] > 1.3 * best


def test_wrong_input_is_refused():
    noise = CorrelatedNoise(EVENTS)
    for f in (lambda: Transmons((1.0,), (1.0, 2.0), {}), lambda: Transmons((1.0, 2.0), (1.0, 2.0), {(0, 0): 1.0}), lambda: Transmons((1.0,), (1.0,), {}, 2), lambda: leakage_run(0, 1), lambda: leakage_run(1, -1),
              lambda: spectator_phase([], 1), lambda: spectator_phase([1], 1, echo="twice"), lambda: CorrelatedNoise([(1.2, {0: "X"})]), lambda: CorrelatedNoise([(0.1, {0: "Q"})]), lambda: noise.flips(2, 10),
              lambda: coherent_memory(4, 0.1, 1), lambda: LeakyMemory(3, 0), lambda: LeakyMemory(3, 1, p=0.6, leak=0.6), lambda: leaky_memory(3, 1, shots=0), lambda: crosstalk_memory(rotated_surface(3), 0.6, 0)):
        with pytest.raises(ValidationError):
            f()
    for f in (lambda: Transmons((1.0,) * 6, (1.0,) * 6, {}, 6), lambda: noise.apply(np.eye(4) / 4)):
        with pytest.raises(ResourceLimitExceeded):
            f()
