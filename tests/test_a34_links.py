"""Pairs over a network, against density matrices, exact waiting times and trying every route."""
import math
from itertools import permutations, product

import numpy as np
import pytest

from sansqrit.errors import ResourceLimitExceeded, ValidationError
from sansqrit.links_a34 import (Link, LinkMap, Memory, Request, best_route, check_log, connect, dense_coding, density, first_all_ready, purify, repeater, serve, share_ghz, werner)

P = [np.eye(2, dtype=complex), np.array([[0, 1], [1, 0]], complex), np.diag([1.0 + 0j, -1]), np.array([[0, -1j], [1j, 0]])]  # same order as a pair


def kron(*m):
    out = np.eye(1)
    for x in m:
        out = np.kron(out, x)
    return out


def on(m, n, *qs):
    """A one- or two-qubit matrix on qubits of n; qubit 0 is the first factor."""
    if len(qs) == 1:
        return kron(*(m if k == qs[0] else np.eye(2) for k in range(n)))
    return sum(on(np.outer(np.eye(2)[a], np.eye(2)[c]), n, qs[0]) @ on(m[2 * a:2 * a + 2, 2 * c:2 * c + 2], n, qs[1]) for a in range(2) for c in range(2))


def pairs(rng):
    p = rng.dirichlet([6, 1, 1, 1])
    return p


CNOT = np.eye(4)[[0, 1, 3, 2]]
BELL = [kron(np.eye(2), p) @ np.array([1, 0, 0, 1]) / math.sqrt(2) for p in P]


# ------------------------------------------------------------------ pairs
def test_joining_two_pairs_equals_a_bell_measurement():
    rng = np.random.default_rng(0)
    for _ in range(4):
        a, b = pairs(rng), pairs(rng)
        rho, out = np.kron(density(a), density(b)), 0  # ends 0 and 3, middle 1 and 2
        for k, v in enumerate(BELL):
            m = np.einsum("bc,abcdefgh,fg->adeh", v.conj().reshape(2, 2), rho.reshape((2,) * 8), v.reshape(2, 2)).reshape(4, 4)
            fix = kron(np.eye(2), P[k])
            out = out + fix @ m @ fix.conj().T
        assert np.allclose(out, density(connect(a, b)))
    v = 0.9 * 0.8
    assert connect(werner((1 + 3 * 0.9) / 4), werner((1 + 3 * 0.8) / 4)) == pytest.approx(werner((1 + 3 * v) / 4))


def test_memory_noise_has_the_fidelity_of_the_full_noise():
    t1, t2 = 3.0, 2.0
    for t in (0.0, 0.4, 5.0):
        g, keep = 1 - math.exp(-t / t1), math.exp(-t / t2 + t / (2 * t1))
        damp = [np.diag([1, math.sqrt(1 - g)]), np.array([[0, math.sqrt(g)], [0, 0]])]
        phase = [math.sqrt((1 + keep) / 2) * P[0], math.sqrt((1 - keep) / 2) * P[2]]
        rho = density([1, 0, 0, 0])
        full = sum(kron(np.eye(2), a @ b) @ rho @ kron(np.eye(2), a @ b).conj().T for a in damp for b in phase)
        e = Memory(t1, t2).errors(t)
        assert (BELL[0] @ full @ BELL[0].conj()).real == pytest.approx(e[0]) and e.sum() == pytest.approx(1) and e.min() >= 0
        # twirled over the four Paulis the full noise is exactly this one
        twirl = sum(kron(p, p.conj()) @ full @ kron(p, p.conj()).conj().T for p in P) / 4
        assert np.allclose(twirl, density(e))


@pytest.mark.parametrize("method", ["dejmps", "bbpssw"])
def test_purification_equals_the_circuit(method):
    rng = np.random.default_rng(1)
    a, b, gate, read = pairs(rng), pairs(rng), 0.06, 0.03
    turn = {"bbpssw": np.eye(2), "dejmps": np.array([[1, -1j], [-1j, 1]]) / math.sqrt(2)}[method]
    rho = np.kron(density(a), density(b))  # Alice 0, 2; Bob 1, 3
    u = kron(turn, turn.conj(), turn, turn.conj())
    rho = u @ rho @ u.conj().T
    for s, t in ((0, 2), (1, 3)):
        c = on(CNOT, 4, s, t)
        rho = c @ rho @ c.T
        rho = (1 - gate) * rho + gate / 15 * sum(m @ rho @ m.conj().T for i, j in product(range(4), repeat=2) if i or j for m in [on(P[i], 4, s) @ on(P[j], 4, t)])
    kept = 0
    for x, y in product(range(2), repeat=2):
        part = rho.reshape((2,) * 8)[:, :, x, y, :, :, x, y].reshape(4, 4)
        same = read**2 + (1 - read) ** 2
        kept = kept + part * (same if x == y else 1 - same)
    out, chance = purify(a, b, method=method, gate_error=gate, read_error=read)
    assert np.trace(kept).real == pytest.approx(chance) and np.allclose(kept / chance, density(out))


def test_known_formula_and_gain_of_purification():
    f = 0.75
    out, chance = purify(werner(f), werner(f), method="bbpssw")
    g = (1 - f) / 3
    assert chance == pytest.approx(f**2 + 2 * f * g + 5 * g**2) and out[0] == pytest.approx((f**2 + g**2) / chance) and out[0] > f
    assert purify(werner(0.5), werner(0.5), method="bbpssw")[0][0] == pytest.approx(0.5)  # below one half nothing is gained
    p = werner(0.75)
    for _ in range(6):
        p, _ = purify(p, p)
    assert p[0] > 0.9999


# ------------------------------------------------------------------ repeaters
def test_waiting_times_are_the_exact_ones():
    p = 0.1
    assert first_all_ready([Link(p)] * 2) == pytest.approx((3 - 2 * p) / (p * (2 - p)))
    links = [Link(0.1), Link(0.3), Link(0.2), Link(0.5)]
    exact = sum(1 - math.prod(1 - (1 - x.chance) ** k for x in links) for k in range(4000))
    assert first_all_ready(links) == pytest.approx(exact)
    r = repeater(links, trials=6000, seed=1)
    assert abs(r["mean_time"] - exact) < 4 * r["time_error"] and r["fidelity"] == 1 and r["link_pairs"] == 4 and r["swaps"] == 3
    # joining works in half of the cases: two links are repeated twice on average
    r = repeater([Link(0.2)] * 2, swap_chance=0.5, trials=6000, seed=2)
    assert abs(r["mean_time"] - 2 * first_all_ready([Link(0.2)] * 2)) < 4 * r["time_error"] and r["link_pairs"] == pytest.approx(4, rel=0.05)


def test_fidelity_with_memories_equals_the_sum_over_waiting_times():
    p, m, pair = 0.25, Memory(60.0, 30.0), werner(0.96)
    x = Link(p, pair=tuple(pair))
    exact = 0.0
    for i, j in product(range(1, 90), repeat=2):
        e = m.errors(abs(i - j))
        exact += p * p * (1 - p) ** (i + j - 2) * connect(connect(pair, pair), connect(e, e))[0]
    r = repeater([x, x], memory=m, trials=8000, seed=3)
    assert abs(r["fidelity"] - exact) < 4 * r["fidelity_error"] + 1e-6 and r["fidelity"] < connect(pair, pair)[0] - 0.02


def test_a_cutoff_trades_time_for_quality():
    p, cut = 0.2, 3
    x, m = Link(p), Memory(40.0, 40.0)
    # one pair waits: with chance 1 - (1-p)^3 the other comes in time, otherwise the first one is made again
    waits = {0: p / (2 - p)}  # both in the same step
    q = 1 - p
    late = q**cut
    # state "one is waiting" repeats with a fresh race of the remaining link against the new one
    for w in range(1, cut + 1):
        waits[w] = 2 * p * q / (1 - q * q) * q ** (w - 1) * p
    lost = 1 - sum(waits.values())
    r = repeater([x, x], memory=m, cutoff=cut, trials=8000, seed=4)
    free = repeater([x, x], memory=m, trials=8000, seed=4)
    assert lost == pytest.approx(2 * p * q / (1 - q * q) * late)
    assert r["fidelity"] > free["fidelity"] + 0.01 and r["mean_time"] > free["mean_time"] and r["link_pairs"] > 2
    # waiting is memoryless: after a loss the race starts again, so the shares of the waiting times stay the same
    e = [m.errors(w) for w in waits]
    exact = sum(c * connect(a, a)[0] for c, a in zip(waits.values(), e)) / (1 - lost)
    assert abs(r["fidelity"] - exact) < 4 * r["fidelity_error"] + 1e-9


def test_improving_links_and_errors_of_joining():
    x = Link(0.5, pair=tuple(werner(0.9)))
    plain, better = repeater([x] * 4, trials=1500, seed=5), repeater([x] * 4, pump=1, trials=1500, seed=5)
    assert plain["fidelity"] == pytest.approx(connect(connect(werner(0.9), werner(0.9)), connect(werner(0.9), werner(0.9)))[0]) and better["fidelity"] > plain["fidelity"] + 0.03 and better["link_pairs"] > 8
    assert repeater([Link(1.0)] * 2, swap_error=0.1, trials=10)["pair"] == pytest.approx(werner(0.9))
    with pytest.raises(ResourceLimitExceeded, match="events"):
        repeater([x] * 8, swap_chance=0.05, max_events=2000)


# ------------------------------------------------------------------ routes and requests
def random_map(rng, n=7):
    links = {}
    for a in range(n):
        for b in range(a):
            if b == a - 1 or rng.random() < 0.45:
                links[f"s{a}", f"s{b}"] = Link(float(rng.uniform(0.05, 0.9)), pair=tuple(werner(float(rng.uniform(0.85, 1)))))
    return LinkMap(links)


def test_routes_are_the_best_of_all_paths():
    rng = np.random.default_rng(6)
    different = refused = 0
    for _ in range(12):
        net = random_map(rng)
        paths = [("s0", *mid, "s6") for k in range(6) for mid in permutations([f"s{j}" for j in range(1, 6)], k)]
        values = [net.value(p) for p in paths if all(h in net.links for h in zip(p, p[1:]))]
        for need in (0.0, 0.8, 0.9, 0.99):
            good = [v["time"] for v in values if v["fidelity"] >= need]
            if good:
                r = best_route(net, "s0", "s6", min_fidelity=need)
                assert r["time"] == pytest.approx(min(good)) and r["fidelity"] >= need
                different += r["time"] > min(v["time"] for v in values) + 1e-9
            else:
                refused += 1
                with pytest.raises(ResourceLimitExceeded, match="no path"):
                    best_route(net, "s0", "s6", min_fidelity=need)
    assert different > 3 and refused > 3


def test_requests_are_served_by_the_rules():
    net = random_map(np.random.default_rng(8))
    wanted = [Request("one", "s0", "s6", 5, 0.6), Request("two", "s6", "s1", 40, 0.5, arrives=2.0), Request("three", "s3", "s0", 3, 0.99999), Request("four", "s2", "s6", 500, 0.5, deadline=60.0, arrives=1.0), Request("five", "s0", "s6", 1, 0.5, deadline=2.5, arrives=2.5)]
    r = serve(net, wanted, seed=1)
    states = {k: v["state"] for k, v in r["results"].items()}
    assert states == {"one": "served", "two": "served", "three": "refused", "four": "deadline missed", "five": "deadline missed"}
    assert check_log(net, r["log"]) == 45 + r["results"]["four"]["pairs"] and 0 < r["results"]["four"]["pairs"] < 500
    big = serve(net, [Request("x", "s0", "s6", 3000, 0.5)], seed=2)["results"]["x"]
    assert abs(big["without_error"] / 3000 - big["expected_fidelity"]) < 0.04 and big["took"] / 3000 == pytest.approx(best_route(net, "s0", "s6", min_fidelity=0.5)["time"], rel=0.08)
    # a changed log is noticed
    log = r["log"]
    k = next(i for i, x in enumerate(log) if x[1] == "link")
    with pytest.raises(ValidationError, match="never made"):
        check_log(net, log[:k] + log[k + 1:])
    with pytest.raises(ValidationError, match="not released|is used by"):
        check_log(net, [x for x in log if x[1] != "release"])


def test_shared_states_of_many_parties():
    rng = np.random.default_rng(9)
    for n in (2, 3, 4):
        arms = [Link(0.3, pair=tuple(pairs(rng))) for _ in range(n)]
        v = np.zeros(2**n)
        v[[0, -1]] = 1 / math.sqrt(2)
        exact = sum(math.prod(x.pair[k] for x, k in zip(arms, e)) * abs(v @ kron(*(P[k] for k in e)) @ v) ** 2 for e in product(range(4), repeat=n))
        assert share_ghz(arms)["fidelity"] == pytest.approx(exact)


def test_dense_coding_uses_the_pair():
    assert dense_coding([1, 0, 0, 0])["bits_per_use"] == 2 and dense_coding([0.25] * 4)["bits_per_use"] == pytest.approx(0, abs=1e-12)
    p = werner(0.9)
    # sent word -> measured word is a symmetric channel with these four chances: capacity 2 - entropy
    joint = np.array([[p[a ^ b] / 4 for b in range(4)] for a in range(4)])
    info = (joint * np.log2(joint / np.outer(joint.sum(1), joint.sum(0)))).sum()
    assert dense_coding(p)["bits_per_use"] == pytest.approx(info) and info > 1 and dense_coding(p, Link(0.2, 3.0, length=1.0))["time"] == pytest.approx(16)


def test_wrong_input_is_refused():
    x = Link(0.5)
    for f in (lambda: werner(1.2), lambda: connect([1, 0, 0], [1, 0, 0, 0]), lambda: Memory(1.0, 3.0), lambda: Memory().errors(-1), lambda: purify([1, 0, 0, 0], [1, 0, 0, 0], method="other"), lambda: purify([1, 0, 0, 0], [0, 1, 0, 0]), lambda: Link(0),
              lambda: first_all_ready([Link(0.5), Link(0.5, 2.0)]), lambda: repeater([]), lambda: repeater([x], cutoff=0), lambda: LinkMap({("a", "a"): x}), lambda: best_route(LinkMap({("a", "b"): x}), "a", "a"),
              lambda: best_route(LinkMap({("a", "b"): Link(0.5, pair=(0.9, 0.1, 0, 0))}), "a", "b"), lambda: serve(LinkMap({("a", "b"): x}), [Request("r", "a", "b"), Request("r", "a", "b")]), lambda: share_ghz([x])):
        with pytest.raises(ValidationError):
            f()


def test_repeaters_against_the_best_without_one():
    from sansqrit.links_a34 import repeater_study
    rows = repeater_study([50, 200, 1000], [1, 2, 8], trials=600)
    r = {(x["kilometres"], x["links"]): x for x in rows}
    assert all(r[d, 1]["gain"] < 1 for d in (50, 200, 1000))  # one link is direct sending
    through = 10 ** (-0.02 * 200)
    assert r[200, 1]["without_repeater_at_most"] == pytest.approx(-math.log2(1 - through) * 1e9)
    # two links: exact mean time of the slower one, then the message about the swap
    one = 10 ** (-0.02 * 100)
    exact = first_all_ready([Link(one, 200 / 2e5)] * 2) + 200 / 2e5
    assert r[200, 2]["key_per_second"] == pytest.approx(1 / exact, abs=4 * r[200, 2]["key_error"])
    assert r[50, 8]["gain"] < 1 and r[1000, 8]["gain"] > 1e3  # short fibres do not need repeaters, long ones do
    # memories that forget destroy the advantage
    weak = repeater_study([1000], [8], memory=Memory(t1=0.05, t2=0.05), trials=300)[0]
    assert weak["key_per_second"] == 0 and weak["fidelity"] < r[1000, 8]["fidelity"] == 1
    for bad in (dict(kilometres=[0], parts=[1]), dict(kilometres=[1], parts=[0]), dict(kilometres=[1], parts=[1], efficiency=0)):
        with pytest.raises(ValidationError):
            repeater_study(**bad)
