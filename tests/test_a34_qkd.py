"""Key distribution and shared secrets: exact states, known limits and attackers that must be noticed."""
import math
from itertools import product

import numpy as np
import pytest

from sansqrit.errors import ValidationError
from sansqrit.links_a34 import Link, density, werner
from sansqrit.qkd_a34 import (PulseChannel, bb84_session, binary_entropy, chsh_value, compress, correct_errors, correlation, decoy_bb84, e91, fibre, intercepted, key_per_pair, noise_study, photon_splitting, relay_qkd, secret_length,
                              share_secret, tag)

X, Y, Z = np.array([[0, 1], [1, 0]], complex), np.array([[0, -1j], [1j, 0]]), np.diag([1.0 + 0j, -1])


# ------------------------------------------------------------------ entangled pairs
def test_correlations_and_the_test_of_entanglement():
    assert chsh_value(werner(1)) == pytest.approx(2 * math.sqrt(2)) and correlation(werner(1), 0.3, 1.1) == pytest.approx(math.cos(0.8))
    # no measured pair gets above 2, whatever the basis
    for basis in "ZXY":
        broken = intercepted(werner(1), 1.0, basis=basis)
        assert chsh_value(broken) <= 2 and np.linalg.eigvalsh(density(broken).reshape(2, 2, 2, 2).transpose(0, 3, 2, 1).reshape(4, 4))[0] > -1e-12
        m = {"X": X, "Y": Y, "Z": Z}[basis]
        rho = density([0.9, 0.05, 0.03, 0.02])
        half = (rho + np.kron(np.eye(2), m) @ rho @ np.kron(np.eye(2), m)) / 2  # measuring without telling
        assert np.allclose(half, density(intercepted([0.9, 0.05, 0.03, 0.02], 1.0, basis=basis)))
    assert key_per_pair(0, 2 * math.sqrt(2)) == pytest.approx(1) and key_per_pair(0.0, 2.0) == 0
    # known limit of this kind of key for equally likely errors: 7.1 percent
    q = lambda e: key_per_pair(e, 2 * math.sqrt(2) * (1 - 2 * e))
    assert q(0.0710) > 0 and q(0.0717) == 0


def test_key_from_entangled_pairs_and_an_attacker():
    good = e91(werner(0.98), 2_000_000, link=Link(0.1, 1e-6), seed=1)
    assert good["accepted"] and good["error"] == pytest.approx(0.04 / 3, abs=0.001) and good["chsh"] == pytest.approx(chsh_value(werner(0.98)), abs=0.01) and good["chsh_at_least"] < good["chsh"] and good["sifted"] == pytest.approx(2e6 * 2 / 9, rel=0.01)
    assert 0 < good["secret_bits"] < good["sifted"] * key_per_pair(0.04 / 3, chsh_value(werner(0.98))) and good["time"] == pytest.approx(20)
    assert not e91(intercepted(werner(1), 1.0), 2_000_000, seed=2)["accepted"] and not e91(werner(0.98), 2000, seed=3)["accepted"]
    part = [e91(intercepted(werner(1), s), 2_000_000, seed=4)["secret_bits"] for s in (0, 0.05, 0.1, 0.3)]
    assert part[0] > part[1] > part[2] > part[3] == 0
    # the limits hold: over many repetitions the lower limit is not above the true value
    true = chsh_value(werner(0.95))
    assert sum(e91(werner(0.95), 5000, risk=0.05, seed=k)["chsh_at_least"] > true for k in range(200)) <= 10


# ------------------------------------------------------------------ laser pulses
def test_decoy_pulses_bound_the_single_photons():
    for t in (0.5, 0.1, 0.01, 0.001):
        for channel in (fibre(t), photon_splitting(fibre(t), 0.5)):
            exact, drawn = decoy_bb84(channel, seed=None), decoy_bb84(channel, pulses=1_000_000_000, seed=1)
            for r in (exact, drawn):
                assert r["single_clicks_at_least"] <= r["true_single_clicks"] + 1e-12
                assert r["single_error_at_most"] >= min(0.5, r["true_single_error"]) - 1e-12 or r["single_clicks_at_least"] == 0
            assert drawn["secret_rate"] <= exact["secret_rate"] + 1e-12
    r = decoy_bb84(fibre(0.1), seed=None)
    assert r["single_clicks_at_least"] == pytest.approx(r["true_single_clicks"], rel=0.05)


def test_decoys_notice_photon_splitting_and_reach_further():
    honest = fibre(0.05)
    attack = photon_splitting(honest, 0.5)
    a, b = decoy_bb84(honest, seed=None), decoy_bb84(attack, seed=None)
    assert a["clicks"] == pytest.approx(b["clicks"])  # the signal looks the same
    assert a["secret_rate"] > 1e-4 and b["secret_rate"] == 0 and a["without_decoy"] == 0
    # ten times less light: the rate falls about ten times with decoys, not a hundred times
    r = [decoy_bb84(fibre(t, dark=1e-8), seed=None)["secret_rate"] for t in (0.1, 0.01)]
    assert 8 < r[0] / r[1] < 13
    assert decoy_bb84(fibre(0.9), signal=0.1, decoy=0.02, seed=None)["without_decoy"] > 0 and decoy_bb84(fibre(1e-7), seed=None)["secret_rate"] == 0


# ------------------------------------------------------------------ relay
def test_a_relay_cannot_learn_the_key():
    n = 2_000_000
    r = relay_qkd(n, transmission=0.6, seed=1)
    assert r["Z"]["error"] == r["X"]["error"] == 0 and r["Z"]["kept"] / n == pytest.approx(0.25 * 0.36 / 2, rel=0.02) and r["secret_rate"] == pytest.approx(r["Z"]["kept"] / n)
    noisy = relay_qkd(n, transmission=1, noise=[0.95, 0.02, 0.02, 0.01], seed=2)
    x, z = 0.03, 0.03
    assert noisy["Z"]["error"] == pytest.approx(2 * x * (1 - x), abs=0.003) and noisy["X"]["error"] == pytest.approx(2 * z * (1 - z), abs=0.003) and 0 < noisy["secret_rate"] < 0.125
    spy = relay_qkd(n, relay="measures", seed=3)
    assert spy["Z"]["error"] == 0 and spy["X"]["error"] == pytest.approx(0.5, abs=0.01) and spy["secret_rate"] < 1e-4
    liar = relay_qkd(n, relay="random", seed=4)
    assert liar["Z"]["error"] == pytest.approx(0.5, abs=0.01) and liar["secret_rate"] == 0


def test_rules_of_the_relay_from_bell_states():
    """The rules used by the relay, from the states themselves."""
    states = {(0, 0): [1, 0], (0, 1): [0, 1], (1, 0): [2**-0.5, 2**-0.5], (1, 1): [2**-0.5, -(2**-0.5)]}
    for basis, a, b, minus in product((0, 1), repeat=4):
        bell = np.array([0, 1, -1 if minus else 1, 0]) / math.sqrt(2)  # the two states with different bits
        p = (bell @ np.kron(states[basis, a], states[basis, b])) ** 2
        right = a == b ^ 1 if basis == 0 else a == b ^ minus
        assert p == pytest.approx(0.5 if right else 0)


# ------------------------------------------------------------------ shared secrets
def test_a_shared_secret_from_states():
    n = 3
    v = np.zeros(8)
    v[[0, 7]] = 2**-0.5
    half = 2**-0.5
    ways = {0: np.array([[half, half], [half, -half]]), 1: np.array([[half, -1j * half], [half, 1j * half]])}  # rows: conjugated results 0 and 1 of X and Y
    r = share_secret(n, 400_000, seed=1)
    for y in product((0, 1), repeat=n):
        m = np.kron(np.kron(ways[y[0]], ways[y[1]]), ways[y[2]])
        p = abs(m @ v) ** 2
        rows = r["bits"][(r["directions"] == y).all(axis=1)]
        if sum(y) % 2:
            assert not len(rows)
            continue
        seen = np.bincount(rows @ [4, 2, 1], minlength=8) / len(rows)
        assert np.allclose(seen, p, atol=0.01)
        joint = p.reshape(2, 2, 2)
        assert np.allclose(joint.sum(axis=2), 0.25) and np.allclose(joint.sum(axis=1), 0.25)  # one helper alone knows nothing
    assert r["error"] == 0 and r["kept"] == pytest.approx(200_000, rel=0.02)


def test_somebody_who_reads_one_arm_is_noticed():
    spy = [0.5, 0.25, 0.0, 0.25]  # measured in X or Y at random and sent on
    arms = [werner(1), werner(1), spy, werner(1)]
    assert share_secret(4, 200_000, arms=arms, seed=2)["error"] == pytest.approx(0.25, abs=0.01)
    one = share_secret(3, 200_000, arms=[werner(0.97)] * 3, seed=3)["error"]
    flip = 0.01 * 2 * 1.0  # per arm: Z always, X or Y in half of the cases each
    assert one == pytest.approx((1 - (1 - 2 * flip) ** 3) / 2, abs=0.004)


# ------------------------------------------------------------------ keys
@pytest.mark.parametrize("error", [0.01, 0.05, 0.11])
def test_errors_are_corrected_with_few_parities(error):
    rng, wrong = np.random.default_rng(5), 0
    for k in range(5):
        a = rng.integers(2, size=20_000)
        b = a ^ (rng.random(20_000) < error)
        r = correct_errors(a, b, error, seed=k)
        wrong += (r["bits"] != a).any()
        assert 1.0 < r["efficiency"] < 1.35 and r["corrected"] == (a != b).sum()
    assert wrong == 0


def test_compression_is_a_random_linear_map():
    rng = np.random.default_rng(6)
    x, y = rng.integers(2, size=(2, 300))
    d = np.random.default_rng(9).integers(2, size=300 + 100 - 1)
    t = np.array([[d[299 + i - j] for j in range(300)] for i in range(100)])
    assert (compress(x, 100, seed=9) == t @ x % 2).all() and ((compress(x, 100, seed=9) + compress(y, 100, seed=9)) % 2 == compress(x ^ y, 100, seed=9)).all()
    same = sum((compress(x, 6, seed=k) == compress(y, 6, seed=k)).all() for k in range(6000))
    assert same / 6000 == pytest.approx(1 / 64, abs=0.006)
    # an attacker who knows 30 of 40 bits: the 4 compressed bits stay close to equally likely
    counts = np.zeros(16)
    for free in range(1 << 10):
        v = np.r_[np.ones(30, int), [free >> i & 1 for i in range(10)]]
        counts[compress(v, 4, seed=3) @ [8, 4, 2, 1]] += 1
    assert counts.max() / 1024 < 0.13 and compress(x, 0, seed=1).size == 0


def test_tags():
    key = (123456789123456789, 987654321987654321)
    t = tag(b"basis list: 0110", key)
    assert t == tag(b"basis list: 0110", key) and all(tag(m, key) != t for m in (b"basis list: 0111", b"basis list: 0110\0", b"", b"basis list: 011"))
    # direct evaluation of the polynomial
    p, m = (1 << 127) - 1, b"0123456789abcdefXYZ"
    a, b = (int.from_bytes(x + b"\x01", "little") for x in (m[:15], m[15:]))
    assert tag(m, key) == (a * key[0] ** 2 + b * key[0] + key[1]) % p
    # one tag hides everything: every key number r fits some second number
    assert len({(t - tag(b"other", (r, 0))) % p for r in range(1, 200)}) == 199


def test_a_whole_session():
    r = bb84_session(400_000, werner(0.97), link=Link(0.5, 1e-6), seed=1)
    assert r["state"] == "key" and (r["key"] == r["key_of_bob"]).all() and len(r["key"]) == r["secret_bits"] > 10_000
    assert r["secret_bits"] < r["sifted"] * (1 - 2 * binary_entropy(0.05)) + 1 and r["time"] == pytest.approx(0.8)
    assert all(bb84_session(100_000, werner(0.97), seed=k)["state"] == "key" for k in range(2, 8))
    assert "test" in bb84_session(400_000, intercepted(werner(1), 0.5), seed=2)["state"] and "few" in bb84_session(2000, werner(0.99), seed=3)["state"]
    # long keys approach the limit 1 - 2 h(e)
    e, sizes = 0.03, (10**4, 10**6, 10**9, 10**12)
    share = [secret_length(n, n, e, math.ceil(n * binary_entropy(e))) / n for n in sizes]
    assert share == sorted(share) and share[-1] == pytest.approx(1 - 2 * binary_entropy(e), abs=1e-3) and share[0] < share[-1] - 0.05


def test_what_noisy_pairs_are_good_for():
    rows = noise_study()
    assert all(r["chsh"] == pytest.approx(r["chsh_known"], abs=1e-12) and r["error"] == pytest.approx(r["error_known"]) for r in rows)
    assert [r["entangled"] for r in rows] == [f > 0.5 for f in (1.0, 0.95, 0.9, 0.85, 0.78, 0.7, 0.5, 0.25)]
    by = {r["fidelity"]: r for r in rows}
    assert by[0.7]["entangled"] and by[0.7]["chsh"] < 2 and by[0.7]["teleport_fidelity"] > 2 / 3 == pytest.approx(by[0.5]["teleport_fidelity"]) and by[0.85]["key_bb84"] > 0 == by[0.85]["key_any_device"]


def test_wrong_input_is_refused():
    for f in (lambda: binary_entropy(1.1), lambda: e91(werner(1), 10), lambda: intercepted(werner(1), 2), lambda: fibre(1.5), lambda: decoy_bb84(fibre(0.1), signal=0.1, decoy=0.2), lambda: relay_qkd(1000, relay="x"), lambda: share_secret(2, 10),
              lambda: correct_errors([0, 1], [0], 0.1), lambda: correct_errors([0, 1], [0, 1], 0.0), lambda: compress([0, 1], 3, seed=0), lambda: tag(b"", (1 << 127, 0)), lambda: bb84_session(10, werner(1))):
        with pytest.raises(ValidationError):
            f()
    assert PulseChannel(lambda n: 0.0, lambda n: 0.5).click(3) == 0


def test_efficiency_of_the_correction_refers_to_the_real_errors():
    r = bb84_session(20000, werner(0.98))
    assert r["state"] == "key" and 1 < r["correction_efficiency"] < 2.5  # below 1 is impossible
    assert bb84_session(20000, werner(1.0))["correction_efficiency"] is None
