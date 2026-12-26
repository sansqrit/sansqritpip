"""Codes for one oscillator: known conditions, exact fidelities, and random runs that agree with both."""
import math

import numpy as np
import pytest

from sansqrit.errors import ResourceLimitExceeded, ValidationError
from sansqrit.light_a33 import loss_kraus
from sansqrit.oscillator_codes_a33 import OscillatorCode, binomial_code, cat_code, check_code, compare_codes, gkp_error_rate, gkp_simulate, gkp_words


def test_the_code_words_are_the_published_ones():
    c = binomial_code(1)
    assert np.allclose(c.words[:, 0], [math.sqrt(0.5), 0, 0, 0, math.sqrt(0.5)]) and np.allclose(c.words[:, 1], [0, 0, 1, 0, 0]) and c.photons() == pytest.approx(2)
    for losses in (1, 2, 3):
        c = binomial_code(losses)
        assert np.allclose(c.words.T @ c.words, np.eye(2)) and check_code(c, losses) < 1e-12 and check_code(c, losses + 1) > 0.1
    # cats meet the condition better and better; at special sizes the photon numbers of both words are equal
    assert check_code(cat_code(3.0), 1) < check_code(cat_code(1.5), 1) and check_code(cat_code(2.0, legs=2), 1) > 0.5
    assert all(np.allclose(c.words.T @ c.words, np.eye(2)) for c in (cat_code(2.0), cat_code(1.2, legs=6)))


def test_a_single_lost_photon_is_repaired_exactly():
    for losses in (1, 2):
        c = binomial_code(losses)
        a = np.diag(np.sqrt(np.arange(1, c.levels)), 1)
        for k in range(losses + 1):
            q = np.array([0.6, 0.8j])
            v = np.linalg.matrix_power(a, k) @ c.words @ q
            s = {int(n) % c.spacing for n in np.nonzero(np.abs(v) > 1e-12)[0]}
            assert s == {-k % c.spacing}  # the known fault has the expected syndrome
            r = c.recoveries(1 - 1e-4)[s.pop()] @ v
            assert abs(np.vdot(q, r / np.linalg.norm(r))) == pytest.approx(1, abs=1e-6)


def test_errors_fall_with_the_order_of_the_code():
    # unprotected 1 - F grows like the loss, one-loss code like its square, two-loss code like its cube
    bare = OscillatorCode("bare", np.eye(2), 1)
    for code, order in ((bare, 1), (binomial_code(1), 2), (binomial_code(2), 3)):
        a, b = (1 - code.fidelity(1 - g, correct=code is not bare) for g in (2e-3, 1e-3))
        assert math.log2(a / b) == pytest.approx(order, abs=0.05)
    g = 0.03
    assert bare.fidelity(1 - g, correct=False) == pytest.approx((2 * ((1 + math.sqrt(1 - g)) / 2) ** 2 + 1) / 3)
    assert binomial_code(1).fidelity(1.0) == pytest.approx(1)


def test_fidelity_is_the_average_over_states():
    code, eta = binomial_code(1), 0.93
    ms, _ = code._joint(eta)
    rng, total = np.random.default_rng(0), 0.0
    for _ in range(4000):
        q = rng.normal(size=2) + 1j * rng.normal(size=2)
        q /= np.linalg.norm(q)
        total += sum(abs(np.vdot(q, m @ q)) ** 2 for m in ms)
    assert total / 4000 == pytest.approx(code.fidelity(eta), abs=2e-3)
    # correction is a physical operation: nothing is gained in weight
    assert np.linalg.eigvalsh(sum(m.conj().T @ m for m in ms)).max() < 1 + 1e-9


@pytest.mark.parametrize("code", [binomial_code(1), binomial_code(2), cat_code(2.0)], ids=lambda c: c.name)
def test_random_runs_agree_with_the_exact_fidelity(code):
    eta = 0.9
    r = code.simulate(eta, shots=6000, seed=2)
    # |0>, |+> and |+i>: exact chance of a wrong answer; a state outside the code gives a random one
    ms, _ = code._joint(eta)
    s = math.sqrt(0.5)
    exact = np.mean([sum(np.vdot(m @ q, m @ q).real - abs(np.vdot(q, m @ q)) ** 2 for m in ms) + (1 - sum(np.vdot(m @ q, m @ q).real for m in ms)) / 2 for q in np.array([[1, 0], [s, s], [s, 1j * s]])])
    assert abs(r["rate"] - exact) < 4 * math.sqrt(exact / 6000) and r["interval"][0] < r["rate"] < r["interval"][1] and 0 < r["decoder_seconds"] < 1e-3
    longer = code.simulate(eta, rounds=6, shots=1500, seed=3)
    assert longer["rate"] > r["rate"]


def test_codes_are_compared_with_an_unprotected_qubit():
    rows = compare_codes()
    small, large = rows[0], rows[-1]
    plain = "0 or 1 photons"
    assert small["binomial, 1 loss"] > small[plain] and small["binomial, 2 losses"] > small["binomial, 1 loss"]
    assert all(0.5 < v <= 1 for r in rows for k, v in r.items() if k != "eta") and large[plain] > 0.9  # with much loss the advantage shrinks or is gone
    assert compare_codes((0.6,))[0]["binomial, 2 losses"] < compare_codes((0.6,))[0][plain]


# ------------------------------------------------------------------ GKP
def test_shifts_flip_the_qubit_as_often_as_the_formula_says():
    for sigma in (0.35, 0.6, 1.0):
        r, p = gkp_simulate(sigma, shots=200_000, seed=1), gkp_error_rate(sigma)
        for k in "xp":
            assert abs(r[k]["rate"] - p) < 5 * math.sqrt(p / 200_000)
        assert abs(r["either"]["rate"] - (1 - (1 - p) ** 2)) < 5 * math.sqrt(2 * p / 200_000)
    assert gkp_error_rate(0.1) < 1e-15 and gkp_error_rate(50) == pytest.approx(0.5, abs=0.01)
    p, r = gkp_error_rate(0.5), gkp_simulate(0.5, shots=200_000, rounds=5, seed=2)
    assert abs(r["x"]["rate"] - (1 - (1 - 2 * p) ** 5) / 2) < 5 * math.sqrt(5 * p / 200_000)


def test_known_shifts_are_undone_up_to_a_quarter_of_the_period(monkeypatch):
    unit = math.sqrt(math.pi)

    class Fixed:
        def __init__(self, value):
            self.value = value

        def normal(self, mean, sigma, shape):
            return np.full(shape, self.value)
    for shift, flipped in ((0.49 * unit, 0), (-0.49 * unit, 0), (0.51 * unit, 1), (1.4 * unit, 1), (1.6 * unit, 0), (-2.2 * unit, 0)):
        monkeypatch.setattr(np.random, "default_rng", lambda seed, v=shift: Fixed(v))
        assert gkp_simulate(1.0, shots=3)["x"]["rate"] == flipped


def test_words_with_finite_energy_are_nearly_stabilised():
    values = []
    for delta in (0.45, 0.35, 0.3):
        w = gkp_words(delta, levels=130)
        n = w.shape[0]
        a = np.diag(np.sqrt(np.arange(1, n)), 1)
        x, vx = np.linalg.eigh((a + a.T) / math.sqrt(2))
        p, vp = np.linalg.eigh((a - a.T) / (1j * math.sqrt(2)))
        f = lambda e, v, z: (v * np.exp(1j * z * e)) @ v.conj().T
        sx, z, sp = f(x, vx, 2 * math.sqrt(math.pi)), f(x, vx, math.sqrt(math.pi)), f(p, vp, 2 * math.sqrt(math.pi))
        assert np.allclose(w.conj().T @ w, np.eye(2))
        m = [(w.conj().T @ o @ w).real for o in (sx, sp, z)]
        assert m[2][0, 0] > 0.6 and m[2][1, 1] < -0.6
        # peaks of width delta damp the stabilisers by exp(-pi delta^2)
        assert m[0][0, 0] == pytest.approx(math.exp(-math.pi * delta**2), abs=0.03) and m[1][0, 0] == pytest.approx(math.exp(-math.pi * delta**2), abs=0.06)
        values.append(m[0][0, 0])
    assert values == sorted(values)


def test_wrong_input_is_refused():
    for f in (lambda: binomial_code(0), lambda: binomial_code(5), lambda: cat_code(2, legs=3), lambda: cat_code(9), lambda: gkp_words(0.1), lambda: gkp_error_rate(0), lambda: gkp_simulate(-1),
              lambda: binomial_code(1).fidelity(0), lambda: binomial_code(1).simulate(0.9, shots=0)):
        with pytest.raises(ValidationError):
            f()
    with pytest.raises(ResourceLimitExceeded):
        cat_code(4.0, levels=12)
    with pytest.raises(ResourceLimitExceeded):
        gkp_words(0.2, levels=20)
    assert len(loss_kraus(0.5, 4)) == 4
