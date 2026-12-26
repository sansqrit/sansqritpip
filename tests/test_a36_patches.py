"""Experiments with surface code patches and the honeycomb code, checked against Stim, PyMatching and a second simulation of the state."""
import math

import numpy as np
import pytest

from sansqrit.errors import FeatureNotAvailableError, ResourceLimitExceeded, ValidationError
from sansqrit.faults_a36 import Experiment, Noise, best_decoder, commute, failure_rate, fewest_faults, pauli, product, word_text
from sansqrit.patches_a36 import CNOT_CASES, change_code, compare_rates, honeycomb, honeycomb_memory, inject, injected_error, joint_measurement, patch, per_round, resize, surface_memory, surgery_cnot

LOW = Noise.same(0.003)


def single_faults_wrong(e):
    """How many single faults the decoder does not repair."""
    m = e.model()
    h, l, _ = m.arrays()
    dec, wrong = best_decoder(m), 0
    for j in range(h.shape[1]):
        c = dec.decode(h[:, j])
        wrong += bool(((dec.l[:, c.astype(bool)].sum(1) % 2) != l[:, j]).any())
    return wrong


def effects_by_playing(e, limit=400):
    """Broken relations of single faults, by following the state with that fault."""
    out = set()
    places = [k for k, op in enumerate(e.ops) if op[0] == "E" or (op[0] == "M" and op[2])]
    for k in places[::max(1, len(places) // limit)]:
        _, d, o = e.play(k, errors={k: True})
        out.add((tuple(d), tuple(o)))
    return out - {((), ())}


# ------------------------------------------------------------------ words and relations
def test_pauli_words():
    x, z, y = pauli("X0"), pauli("Z0"), pauli("Y0")
    assert product(x, z)[:2] == y[:2] and not commute(x, z) and commute(pauli("X0 X1"), pauli("Z0 Z1"))
    assert word_text(product(pauli("X0 X1"), pauli("Z0 Z1"))) == "-Y0 Y1"  # (X Z)(X Z) = (-iY)(-iY)
    assert word_text(pauli("-X0 Z3")) == "-X0 Z3" and pauli({0: "X", 3: "Z"}) == pauli("X0 Z3")
    for bad in ("", "Q1", "X0 X0", 7):
        with pytest.raises(ValidationError):
            pauli(bad)


def test_repetition_code_by_hand():
    e = Experiment(3)
    e.known(["Z0"], checks=["Z0 Z1", "Z1 Z2"])
    e.error("X0", 0.1).error("X1", 0.2).error("X0 X1", 0.3).error("Z0", 0.4)
    e.known(["Z0"], checks=["Z0 Z1", "Z1 Z2"])
    m = e.model(split=False)
    assert (len(e.detectors), len(e.observables)) == (2, 1)
    got = {parts[0]: p for p, parts in m.faults}
    assert got == {((0,), (0,)): pytest.approx(0.1), ((0, 1), ()): pytest.approx(0.2), ((1,), (0,)): pytest.approx(0.3)}  # Z0 breaks nothing


def test_equal_effects_are_added_as_odd_numbers():
    e = Experiment(1)
    e.known(["Z0"])
    e.error("X0", 0.1).error("X0", 0.2)
    e.known(["Z0"])
    assert e.model().faults[0][0] == pytest.approx(0.1 * 0.8 + 0.2 * 0.9)


def test_destroyed_value_is_an_error():
    e = Experiment(2)
    e.known(["Z0"], checks=["Z0 Z1"])
    e.measure(["X0"])  # Z1 still has the value
    e.known(["Z0"], checks=["Z0 Z1"])
    e = Experiment(2)
    e.known(["Z0"], checks=["Z0 Z1"])
    e.measure(["X0 X1"])  # the logical X
    with pytest.raises(ValidationError, match="lost|depend"):
        e.known(["Z0"], checks=["Z0 Z1"])


def test_against_stim_on_random_clifford_circuits():
    stim = pytest.importorskip("stim")
    rng, relations = np.random.default_rng(5), 0
    for trial in range(40):
        n = int(rng.integers(2, 7))
        e, c, names = Experiment(n), stim.Circuit(), 0
        e.reset(range(n), "XZ"[trial % 2])
        c.append("RX" if trial % 2 == 0 else "R", range(n))
        for _ in range(int(rng.integers(5, 30))):
            r, (a, b) = int(rng.integers(7)), (int(q) for q in rng.permutation(n)[:2])
            if r < 2:
                e.gate("HS"[r], a)
                c.append("HS"[r], [a])
            elif r < 4:
                e.gate(("CX", "CZ")[r - 2], (a, b))
                c.append(("CX", "CZ")[r - 2], [a, b])
            elif r == 4:
                e.error({a: "X", b: "Y"}, 0.03)
                c.append("CORRELATED_ERROR", [stim.target_x(a), stim.target_y(b)], 0.03)
            else:
                w = {int(q): "XYZ"[int(rng.integers(3))] for q in rng.permutation(n)[:int(rng.integers(1, min(n, 3) + 1))]}
                e.measure([w], flip=0.02)
                targets = []
                for q, letter in w.items():
                    targets += [stim.target_pauli(q, letter), stim.target_combiner()]
                c.append("MPP", targets[:-1], 0.02)
        for d in e.detectors:
            c.append("DETECTOR", [stim.target_rec(k - e.results) for k in range(e.results) if d >> (k + 1) & 1])
        want = {frozenset(t.val for t in i.targets_copy()): i.args_copy()[0] for i in c.detector_error_model().flattened() if i.type == "error"}  # raises if a relation does not hold
        got = {frozenset(parts[0][0]): p for p, parts in e.model(split=False).faults if parts[0][0]}
        assert set(want) - {frozenset()} == set(got) and all(abs(want[k] - got[k]) < 1e-9 for k in got)
        assert not any(e.play(1, noise=False)[1])
        relations += len(e.detectors)
    assert relations > 10


# ------------------------------------------------------------------ surface code with helper qubits
def test_patch_is_the_rotated_surface_code():
    from sansqrit.qec_a22 import CSSCode
    p = patch(0, 0, 3, 5)
    places = sorted({c for w in p["checks"] for c in w})
    table = lambda kind: np.array([[int(w.get(c) == kind) for c in places] for w in p["checks"] if kind in w.values()])
    code = CSSCode.__new__(CSSCode)
    hx, hz = table("X"), table("Z")
    assert len(places) == 15 and len(hx) + len(hz) == 14 and not (hx @ hz.T % 2).any()
    lx, lz = (np.array([int(c in p[k][0]) for c in places]) for k in "XZ")
    assert not (hz @ lx % 2).any() and not (hx @ lz % 2).any() and lx @ lz % 2 == 1 and code is not None


@pytest.mark.parametrize("basis", ["Z", "X"])
@pytest.mark.parametrize("distance", [3, 5])
def test_surface_memory_has_its_distance(distance, basis):
    e = surface_memory(distance, noise=LOW, basis=basis)
    m = e.model()
    assert e.n == 2 * distance**2 - 1 and e.unsplit == 0 and len(e.observables) == 1
    assert fewest_faults(m) == distance
    # matching treats the two parts of a fault as unrelated; at distance 3 this can cost one tie (PyMatching has it too)
    assert single_faults_wrong(e) <= (distance == 3)
    h, l, _ = e.model(split=False).arrays()
    effects = {}
    for j in range(h.shape[1]):
        effects.setdefault(h[:, j].tobytes(), set()).add(l[:, j].tobytes())
    assert all(len(v) == 1 for v in effects.values())  # no two single faults look alike and differ in the logical value


def test_wrong_corner_order_halves_the_protection():
    order = {"X": ((0, 0), (0, 1), (1, 0), (1, 1)), "Z": ((0, 0), (1, 0), (0, 1), (1, 1))}
    assert fewest_faults(surface_memory(3, noise=LOW, order=order).model()) == 2


def test_playing_the_state_gives_the_same_faults():
    for e in (surface_memory(3, rounds=1, noise=LOW), joint_measurement(3, "ZZ", LOW, rounds=1), inject(3, LOW, state="Y")):
        model = {parts[0] for _, parts in e.model(split=False).faults}
        seen = effects_by_playing(e)
        assert len(seen) > 15 and seen <= model


def test_rates_against_stims_own_surface_code():
    stim, pymatching = pytest.importorskip("stim"), pytest.importorskip("pymatching")
    p, shots = 0.004, 60_000
    for d in (3, 5):
        m = surface_memory(d, noise=Noise(0, p, p, p)).model()
        dem = stim.DetectorErrorModel(m.text())
        det, obs, _ = dem.compile_sampler(seed=3).sample(shots)
        ours = (pymatching.Matching.from_detector_error_model(dem).decode_batch(det) != obs).any(axis=1).mean()
        c = stim.Circuit.generated("surface_code:rotated_memory_z", distance=d, rounds=d, after_clifford_depolarization=p, before_measure_flip_probability=p, after_reset_flip_probability=p)
        det, obs = c.compile_detector_sampler(seed=3).sample(shots, separate_observables=True)
        theirs = (pymatching.Matching.from_detector_error_model(c.detector_error_model(decompose_errors=True)).decode_batch(det) != obs).any(axis=1).mean()
        assert 0.6 < ours / theirs < 1.2  # ours closes with checks that are read without errors
        r = failure_rate(m, shots=4000, seed=1)
        assert r["interval95"][0] * 0.8 < ours < r["interval95"][1] and r["median_latency_seconds"] > 0


def test_larger_patches_are_better_below_the_threshold():
    r = compare_rates({d: surface_memory(d, noise=Noise.same(0.002)) for d in (3, 5)}, shots=6000)
    assert r[5]["rate"] < r[3]["rate"] and r[3]["interval95"][0] < r[3]["rate"] < r[3]["interval95"][1]
    assert per_round(0.1, 1) == pytest.approx(0.1) and per_round(per_round(0.2, 5), 1) < 0.05
    q = per_round(0.2, 5)
    assert (1 - (1 - 2 * q) ** 5) / 2 == pytest.approx(0.2)


# ------------------------------------------------------------------ changing and joining patches
@pytest.mark.parametrize("basis", ["Z", "X"])
@pytest.mark.parametrize("start,end", [((0, 0, 3, 3), (0, 0, 5, 3)), ((0, 0, 3, 5), (0, 0, 3, 3)), ((0, 0, 3, 3), (4, 0, 3, 3)), ((0, 0, 3, 3), (0, 4, 3, 3))])
def test_grow_shrink_and_move(start, end, basis):
    e = resize(start, end, LOW, basis=basis)
    assert fewest_faults(e.model()) == 3 and e.unsplit == 0
    assert single_faults_wrong(e) == 0
    assert e.play(2, noise=False)[1:] == ([], [])


def test_a_stage_that_measures_the_logical_value_away_is_refused():
    p = patch(0, 0, 3, 3)
    gone = {c: "X" for c in p["Z"][0]}
    with pytest.raises(ValidationError):
        change_code([{"checks": p["checks"], "rounds": 1}, {"checks": [{c: "X"} for c in gone], "rounds": 1}], LOW, known=p["Z"], final=p["Z"])


@pytest.mark.parametrize("kind", ["ZZ", "XX"])
def test_joint_measurement(kind):
    e = joint_measurement(3, kind, LOW)
    assert len(e.observables) == 3 and fewest_faults(e.model()) == 3 and single_faults_wrong(e) == 0  # both patches and the result
    assert fewest_faults(joint_measurement(3, kind, LOW, known="other").model()) == 3
    # with one round only, one wrong result is a wrong answer
    assert fewest_faults(joint_measurement(3, kind, LOW, rounds=1).model()) == 1


@pytest.mark.parametrize("case", list(CNOT_CASES))
def test_cnot_between_patches(case):
    e = surgery_cnot(3, LOW, case=case)
    assert len(e.observables) == 2 and fewest_faults(e.model()) == 3
    assert single_faults_wrong(e) == 0
    for seed in range(3):
        assert e.play(seed, noise=False)[1:] == ([], [])


# ------------------------------------------------------------------ honeycomb code
@pytest.mark.parametrize("size", [1, 2])
def test_honeycomb_words(size):
    h = honeycomb(size)
    n, tiles, edges = h["qubits"], [t["word"] for t in h["tiles"]], [e for c in h["edges"] for e in c]
    assert n == 18 * size**2 and len(tiles) == n // 2 and len(edges) == 3 * n // 2
    for t in tiles:
        assert len(t) == 6 and all(commute(pauli(t), pauli(e)) for e in edges)
    assert sorted(q for e in h["edges"][0] for q in e) == list(range(n))
    assert any(not commute(pauli(a), pauli(b)) for a in h["edges"][0] for b in h["edges"][1])


def test_honeycomb_memory_keeps_two_qubits():
    noise = Noise(0.003, read=0.003)
    small, large = honeycomb_memory(1, rounds=9, noise=noise), honeycomb_memory(2, rounds=9, noise=noise)
    assert len(small.observables) == len(large.observables) == 2
    assert fewest_faults(small.model()) == 3 and fewest_faults(large.model()) == 6
    assert single_faults_wrong(small) == 0
    r = compare_rates({1: small, 2: large}, shots=3000)
    assert r[2]["interval95"][1] < r[1]["interval95"][0]  # the larger one is better, as the noise is below the threshold


def test_honeycomb_against_stim_and_pymatching():
    stim, pymatching = pytest.importorskip("stim"), pytest.importorskip("pymatching")
    m = honeycomb_memory(1, rounds=9, noise=Noise(0.004, read=0.004)).model()
    dem = stim.DetectorErrorModel(m.text())
    det, obs, _ = dem.compile_sampler(seed=1).sample(40_000)
    theirs = (pymatching.Matching.from_detector_error_model(dem).decode_batch(det) != obs).any(axis=1).mean()
    r = failure_rate(m, shots=4000)
    assert r["interval95"][0] * 0.7 < theirs < r["interval95"][1]


# ------------------------------------------------------------------ injected states
def test_injection_rate_does_not_depend_on_distance():
    a, b = injected_error(3, 0.001, shots=30_000), injected_error(5, 0.001, shots=10_000)
    for state in "XYZ":
        assert 0 < a[state]["first_order"] < 0.005
        assert b[state]["first_order"] == pytest.approx(a[state]["first_order"], rel=0.5)
        low, high = a[state]["interval95"]
        assert low * 0.8 < a[state]["first_order"] < high * 1.2
        assert 0.5 < b[state]["kept"] < a[state]["kept"] < 1
    assert fewest_faults(inject(3, LOW, state="Y").model()) == 1


def test_limits_and_refusals():
    for call in (lambda: surface_memory(2), lambda: joint_measurement(3, "ZX"), lambda: surgery_cnot(3, case="YY"), lambda: inject(3, state="T"), lambda: injected_error(3, 0.5), lambda: per_round(0.7, 3), lambda: honeycomb_memory(0)):
        with pytest.raises((ValidationError, ResourceLimitExceeded, FeatureNotAvailableError)):
            call()
    with pytest.raises(ResourceLimitExceeded):
        failure_rate(surface_memory(3, noise=LOW).model(), shots=0)
    assert math.isnan(failure_rate(surface_memory(3, noise=Noise.same(0.2)).model(), shots=5, keep=lambda s: False)["rate"])
