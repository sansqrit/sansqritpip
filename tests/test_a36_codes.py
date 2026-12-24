"""Gauge fixing, T states that check themselves, the exact coset decoder and the learned decoder."""
import math
from itertools import product

import numpy as np
import pytest

from sansqrit import qec_a22 as q
from sansqrit.codes_a36 import BestTable, CosetDecoder, Cultivation, GaugeCode, NeuralDecoder, code_library, compare_with_coset, gauge_bacon_shor, gauge_switch, library_example, reed_muller_15
from sansqrit.errors import ResourceLimitExceeded, ValidationError
from sansqrit.faults_a36 import Noise, failure_rate
from sansqrit.patches_a36 import surface_memory


# ------------------------------------------------------------------ gauge fixing
@pytest.fixture(scope="module")
def muller():
    return reed_muller_15()


def test_t_and_h_need_different_gauges(muller):
    a = np.array([0.6, 0.8j])
    z, x = muller.encode(a, "Z"), muller.encode(a, "X")
    ones = np.array([k.bit_count() for k in range(1 << 15)])
    t_dagger = np.exp(-1j * math.pi / 4 * ones)
    want = np.array([a[0], a[1] * np.exp(1j * math.pi / 4)])
    assert abs(np.vdot(muller.encode(want, "Z"), t_dagger * z)) == pytest.approx(1)
    assert abs(np.vdot(muller.encode(want, "X"), t_dagger * x)) < 0.9  # in the other gauge it is not a gate of the code
    h = x.reshape((2,) * 15)
    for k in range(15):
        h = np.moveaxis(np.tensordot(np.array([[1, 1], [1, -1]]) / math.sqrt(2), h, axes=(1, k)), 0, k)
    turned = np.array([a[0] + a[1], a[0] - a[1]]) / math.sqrt(2)
    assert abs(np.vdot(muller.encode(turned, "Z"), h.reshape(-1))) == pytest.approx(1)  # H exchanges the two gauges


def test_fixing_the_gauge_keeps_the_logical_state(muller):
    a = np.array([0.6, 0.8j])
    z, different = muller.encode(a, "Z"), set()
    for seed in range(4):
        x, results = muller.fix(z, "X", seed=seed)
        different.add(tuple(results))
        assert abs(np.vdot(x, muller.encode(a, "X"))) == pytest.approx(1)
        back, _ = muller.fix(x, "Z", seed=seed + 10)
        assert abs(np.vdot(back, z)) == pytest.approx(1)
    assert len(different) > 1 and muller.fix(z, "Z")[1] == [0] * 6


@pytest.mark.parametrize("known", ["Z", "X"])
@pytest.mark.parametrize("make", [reed_muller_15, gauge_bacon_shor])
def test_single_faults_during_the_switch_are_repaired(make, known):
    m = gauge_switch(make(), Noise(0.001, read=0.001), rounds=2, known=known).model(split=False)
    h, l, p = m.arrays()
    effects = {}
    for j in range(h.shape[1]):
        effects.setdefault(h[:, j].tobytes(), set()).add(l[:, j].tobytes())
    assert all(len(v) == 1 for v in effects.values())  # a decoder can tell all single faults apart
    assert not (l[:, h.sum(0) == 0]).any()
    r = failure_rate(m, decoder=q.OSDDecoder(m), shots=300)
    assert r["rate"] < p.sum() / 5 and r["interval95"][0] <= r["rate"] <= r["interval95"][1]


def test_gauge_code_refuses_words_that_do_not_fit():
    c = gauge_bacon_shor(3)
    with pytest.raises(ValidationError):
        GaugeCode("bad", c.sx, c.sz, c.gx, c.gz, c.lx, 0 * c.lz)
    with pytest.raises(ValidationError):
        GaugeCode("bad", c.sx, c.sz, c.gx[:-1], c.gz, c.lx, c.lz)
    with pytest.raises(ValidationError):
        gauge_switch(c, known="Y")


# ------------------------------------------------------------------ T states
def test_without_a_check_single_faults_count():
    c = Cultivation(0, 1)
    keep, wrong = c.outcome([None])
    assert keep[0] == pytest.approx(1) and wrong[0] < 1e-20
    assert 1 < c.first_order < 4  # the error of the plain circuit is of the order of p


def test_one_check_with_a_chain_of_helpers_finds_every_single_fault():
    c = Cultivation(1, 7)
    assert c.first_order < 1e-20
    r = c.rate(1e-3, samples=300, most=3)
    plain = Cultivation(0, 1).rate(1e-3, samples=600)
    assert r["logical_error"] + 3 * r["standard_error"] + r["limit_of_the_rest"] < plain["logical_error"] / 20
    assert 0.85 < r["kept"] < plain["kept"] < 1
    assert r["orders"][2] > 0  # two faults can still pass


def test_one_helper_alone_is_not_enough():
    one = Cultivation(1, 1)
    assert 0.001 < one.first_order < 0.1
    # a fault of the helper can put a logical error on the data; here the state is orthogonal to the wanted one
    assert max(one.singles[1]) > 0.05


def test_cultivation_against_a_plain_density_calculation():
    """The kept share for one fault set, from the full circuit in another simulator."""
    from sansqrit.algorithms_a22 import run_state
    from sansqrit.quantum.circuit_ir import CircuitIR
    c = Cultivation(1, 1)
    ir = CircuitIR(8)
    for s in c.steps:
        if s.name not in ("R", "M"):
            ir.append(s.name, s.qubits)
    v = run_state(ir)
    assert np.linalg.norm(v[:128]) == pytest.approx(1)  # the helper ends in 0
    order = [int(f"{k:07b}"[::-1], 2) for k in range(128)]
    assert abs(np.vdot(c.goal, v[:128][order])) == pytest.approx(1)


# ------------------------------------------------------------------ exact decoder
def test_coset_chances_against_the_sum_over_all_checks():
    code, p = q.rotated_surface(3), 0.1
    d = CosetDecoder(code, p)
    rows = [(r, 0 * r) for r in d.hx] + [(0 * r, r) for r in d.hz]
    rng = np.random.default_rng(2)
    x, z = (rng.integers(0, 2, 9).astype(np.uint8) for _ in range(2))
    got = d.chances(x, z)
    for e, (a, b) in enumerate(d.effects):
        total, ex, ez = 0.0, (x + a @ code.lx) % 2, (z + b @ code.lz) % 2
        for pick in product((0, 1), repeat=len(rows)):
            sx = (ex + sum(k * r[0].astype(int) for k, r in zip(pick, rows))) % 2
            sz = (ez + sum(k * r[1].astype(int) for k, r in zip(pick, rows))) % 2
            hit = int((sx | sz).sum())
            total += (p / 3) ** hit * (1 - p) ** (9 - hit)
        assert got[e] == pytest.approx(total, rel=1e-10)


def test_coset_chances_of_all_syndromes_sum_to_one():
    code = q.rotated_surface(3)
    d, total, best = CosetDecoder(code, 0.15), 0.0, 0.0
    for bits in product((0, 1), repeat=8):
        x, z = d.error_for(np.array(bits[:4]), np.array(bits[4:]))
        w = d.chances(x, z)
        total, best = total + w.sum(), best + w.max()
    assert total == pytest.approx(1)
    r = compare_with_coset(code, 0.15, shots=2500, seed=2)
    low, high = r["coset sum"]["interval95"]
    assert low < 1 - best < high  # the best possible rate, known exactly
    assert all(v["median_latency_seconds"] > 0 and v["p99_latency_seconds"] >= v["median_latency_seconds"] for v in r.values())


def test_coset_decoder_repairs_known_errors_and_refuses_wide_codes():
    code = q.rotated_surface(5)
    d = CosetDecoder(code, 0.05)
    for a, b in ((0, 7), (12, 13), (3, 24)):
        ex, ez = np.zeros(25, int), np.zeros(25, int)
        ex[a] = ez[b] = 1
        cx, cz, w = d.decode(code.hx.astype(int) @ ez % 2, code.hz.astype(int) @ ex % 2)
        assert not (code.lz.astype(int) @ (cx ^ ex) % 2).any() and not (code.lx.astype(int) @ (cz ^ ez) % 2).any()
        assert not (code.hz.astype(int) @ (cx ^ ex) % 2).any() and w.sum() == pytest.approx(1)
    with pytest.raises(ResourceLimitExceeded):
        CosetDecoder(q.rotated_surface(7), 0.05, max_width=5)
    with pytest.raises(ValidationError):
        CosetDecoder(code, 0.9)


# ------------------------------------------------------------------ learned decoder
def test_network_learns_a_small_code_to_near_the_best_possible():
    m = surface_memory(3, rounds=1, noise=Noise.same(0.01)).model()
    best = BestTable(m)
    exact = failure_rate(m, decoder=best, shots=20_000, seed=3)
    assert exact["interval95"][0] < best.failure < exact["interval95"][1]
    net = NeuralDecoder(m, hidden=96)
    before = failure_rate(m, decoder=net, shots=2000, seed=3)["rate"]
    losses = net.train(500_000, batch=256)
    after = failure_rate(m, decoder=net, shots=20_000, seed=3)  # other runs than in the training
    assert losses[-1] < losses[0] / 3 and net.trained >= 499_000
    assert after["rate"] < before / 5
    assert best.failure * 0.8 < after["rate"] < best.failure * 1.6
    assert after["median_latency_seconds"] > 0


def test_best_table_is_not_beaten_by_union_find():
    m = surface_memory(3, rounds=1, noise=Noise.same(0.02)).model()
    r = failure_rate(m, shots=10_000)
    assert r["interval95"][1] > BestTable(m).failure
    with pytest.raises(ResourceLimitExceeded):
        BestTable(surface_memory(3, noise=Noise.same(0.02)).model())


# ------------------------------------------------------------------ library
def test_library_distances():
    rows = code_library()
    assert {r["family"] for r in rows} >= {"rotated surface", "colour", "Bacon-Shor", "bivariate bicycle", "hypergraph product"}
    import importlib
    for r in rows:
        module, name = r["call"].split("(")[0].split(".")
        assert callable(getattr(importlib.import_module(f"sansqrit.{module}"), name))
    small = q.rotated_surface(3)
    # no undetected error with two qubits changes the logical value; one with three does
    found = {w: False for w in (1, 2, 3)}
    for w in found:
        from itertools import combinations
        for at in combinations(range(9), w):
            e = np.zeros(9, int)
            e[list(at)] = 1
            found[w] |= not (small.hz @ e % 2).any() and bool((small.lz @ e % 2).any())
    assert found == {1: False, 2: False, 3: True}


def test_library_example_against_no_code():
    rows = library_example(0.03, shots=400)
    assert all(r["rate"] < r["without_code"] for r in rows)
    assert all(r["interval95"][0] <= r["rate"] <= r["interval95"][1] and r["median_latency_seconds"] > 0 for r in rows)
    assert next(r for r in rows if r["code"] == "bivariate bicycle 72")["logical_qubits"] == 12
    with pytest.raises(ValidationError):
        library_example(0.7)
