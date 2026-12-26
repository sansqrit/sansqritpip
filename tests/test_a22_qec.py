"""Alpha 22 codes, decoders, magic-state models and flag circuits against published parameters and exhaustive checks."""
import math

import numpy as np
import pytest

from sansqrit.errors import FeatureNotAvailableError, ResourceLimitExceeded, ValidationError
from sansqrit.qec_a22 import (CSSCode, DetectorModel, FlagProtocol, OSDDecoder, UnionFindDecoder, bacon_shor, certify_distance,
                              code_capacity_model, color_code, conjugate_protograph, correlated_comparison, corrects_all, depolarizing_model, distance_bound,
                              distill_15_to_1, distill_enumeration, distill_simulation, from_stabilizers, gauge_syndrome, gf2_rank,
                              gross_family, hook_analysis, hypergraph_code, lifted_product, logical_error_rate, magic_state_plan,
                              phenomenological_model, rotated_surface, threshold_experiment)

RING3 = [[1, 1, 0], [0, 1, 1], [1, 0, 1]]
HAMMING = [[1, 0, 1, 0, 1, 0, 1], [0, 1, 1, 0, 0, 1, 1], [0, 0, 0, 1, 1, 1, 1]]


def sound(code):
    assert not ((code.hx.astype(int) @ code.hz.T) % 2).any()
    assert not ((code.hx.astype(int) @ code.lz.T) % 2).any() and not ((code.hz.astype(int) @ code.lx.T) % 2).any()
    assert np.array_equal(code.lx.astype(int) @ code.lz.T % 2, np.eye(code.k))


# ------------------------------------------------------------------ code families
@pytest.mark.parametrize("name,n,k,d", [("72", 72, 12, 6), ("90", 90, 8, 10), ("108", 108, 8, 10), ("144", 144, 12, 12)])
def test_bivariate_bicycle_parameters(name, n, k, d):
    code = gross_family(name)
    sound(code)
    assert (code.n, code.k) == (n, k) and code.parameters()["largest_check"] == 6
    bound = distance_bound(code, trials=60 if d < 12 else 150)
    assert bound["upper_bound"] == d  # published distance reached by an explicit operator
    for kind, checks, partner in (("X", code.hz, code.lz), ("Z", code.hx, code.lx)):
        w = bound[kind]["witness"].astype(int)
        assert w.sum() == bound[kind]["weight"] and not (checks @ w % 2).any() and (partner @ w % 2).any()


def test_exhaustive_distance_of_the_72_qubit_code():
    code = gross_family("72")
    assert certify_distance(code, 6) and not certify_distance(code, 7)


def test_lifted_products():
    # Panteleev and Kalachev, code A2: [[126, 28, 8]] as a 1x1 lifted product over circulants of size 63.
    code = lifted_product(63, [[[0, 1, 14, 16, 22]]], [[[0, 3, 13, 20, 42]]])
    sound(code)
    assert (code.n, code.k) == (126, 28) and distance_bound(code, trials=60)["upper_bound"] == 8
    code = lifted_product(24, [[[0, 2, 8, 15]]], [[[0, 2, 12, 17]]])  # A3: [[48, 6, 8]]
    assert (code.n, code.k) == (48, 6) and distance_bound(code, trials=60)["upper_bound"] == 8
    base = [[[0], [0], [0], [0]], [[0], [1], [2], [5]], [[0], [6], [4], [3]]]
    code = lifted_product(7, base, conjugate_protograph(base))
    sound(code)
    assert code.n == 175 and code.k >= 175 - 2 * 84 and code.parameters()["largest_check"] == 7
    assert np.array_equal(lifted_product(5, [[[0, 1]]], [[[0, 1]]]).hx.sum(1), np.full(5, 4))
    with pytest.raises(ResourceLimitExceeded):
        lifted_product(1000, base, conjugate_protograph(base))


def test_hypergraph_and_color_and_surface_codes():
    toric = hypergraph_code(RING3, RING3)
    sound(toric)
    assert (toric.n, toric.k) == (18, 2) and certify_distance(toric, 3) and not certify_distance(toric, 4)
    ham = hypergraph_code(HAMMING, HAMMING)
    assert (ham.n, ham.k) == (58, 16) and certify_distance(ham, 3) and not certify_distance(ham, 4)
    for d, n in ((3, 7), (5, 19), (7, 37)):
        c = color_code(d)
        sound(c)
        assert (c.n, gf2_rank(c.hx)) == (n, (n - 1) // 2) and np.array_equal(c.hx, c.hz)
        assert set(c.hx.sum(1)) <= {4, 6} and distance_bound(c, trials=60)["upper_bound"] == d
        s = rotated_surface(d)
        sound(s)
        assert (s.n, s.k) == (d * d, 1) and distance_bound(s, trials=60)["upper_bound"] == d
    assert certify_distance(color_code(5), 5) and certify_distance(rotated_surface(5), 5)
    with pytest.raises(FeatureNotAvailableError):
        from_stabilizers("five_qubit")
    with pytest.raises(ValidationError):
        CSSCode("bad", [[1, 0]], [[1, 0]])


def test_bacon_shor_uses_two_body_measurements():
    code = bacon_shor(3, 3)
    assert set(code.gauge_x.sum(1)) == set(code.gauge_z.sum(1)) == {2}
    assert code.parameters()["gauge_qubits"] == 4
    # Gauge operators commute with both stabilizers and bare logical operators, but not with each other.
    assert not (code.gauge_x.astype(int) @ code.hz.T % 2).any() and not (code.gauge_x.astype(int) @ code.lz.T % 2).any()
    assert not (code.gauge_z.astype(int) @ code.hx.T % 2).any() and (code.gauge_x.astype(int) @ code.gauge_z.T % 2).any()
    rng = np.random.default_rng(1)
    for q in range(9):  # single X error: Z gauge outcomes are random up to the X gauge group, their products are not
        e = np.zeros(9, int); e[q] = 1
        for _ in range(5):
            frame = (e + rng.integers(2, size=len(code.gauge_x)) @ code.gauge_x) % 2
            assert np.array_equal(gauge_syndrome(code, code.gauge_z @ frame % 2, "Z"), code.hz @ e % 2)
    for d in (3, 5):
        c = bacon_shor(d, d)
        for kind in "XZ":
            m = code_capacity_model(c, 0.02, errors=kind)
            assert corrects_all(m, UnionFindDecoder(m), (d - 1) // 2)
    r = [logical_error_rate(m := code_capacity_model(bacon_shor(d, d), 0.03), UnionFindDecoder(m), shots=4000)["logical_error_rate"] for d in (3, 5)]
    assert r[1] < r[0] < 0.03


# ------------------------------------------------------------------ decoders
@pytest.mark.parametrize("build,decoder,weight", [
    (lambda: rotated_surface(3), UnionFindDecoder, 1), (lambda: rotated_surface(5), UnionFindDecoder, 2),
    (lambda: rotated_surface(5), OSDDecoder, 2), (lambda: hypergraph_code(RING3, RING3), UnionFindDecoder, 1),
    (lambda: color_code(3), OSDDecoder, 1), (lambda: color_code(5), OSDDecoder, 2), (lambda: color_code(7), OSDDecoder, 2),
    (lambda: gross_family("72"), OSDDecoder, 2), (lambda: lifted_product(63, [[[0, 1, 14, 16, 22]]], [[[0, 3, 13, 20, 42]]]), OSDDecoder, 2)])
def test_every_low_weight_error_is_corrected(build, decoder, weight):
    code = build()
    for kind in "XZ":
        m = code_capacity_model(code, 0.02, errors=kind)
        assert corrects_all(m, decoder(m), weight)


def test_union_find_handles_repeated_noisy_rounds():
    m = phenomenological_model(rotated_surface(3), 3, 0.01, 0.01)
    assert corrects_all(m, UnionFindDecoder(m), 1)
    r = [logical_error_rate(m := phenomenological_model(rotated_surface(d), d, 0.01, 0.01), UnionFindDecoder(m), shots=3000, seed=1) for d in (3, 5)]
    assert r[1]["logical_error_rate"] < r[0]["logical_error_rate"] and not r[0]["invalid_corrections"]
    assert 0 < r[0]["median_latency_seconds"] <= r[0]["p99_latency_seconds"]
    with pytest.raises(FeatureNotAvailableError):
        UnionFindDecoder(code_capacity_model(color_code(3), 0.01))


def test_osd_order_helps_and_matches_exact_minimum_weight():
    code = color_code(5)
    m = code_capacity_model(code, 0.08)
    h, l, p = m.arrays()
    table = {}  # exact minimum-weight solution for every syndrome
    from itertools import combinations
    for w in range(5):
        for s in combinations(range(code.n), w):
            table.setdefault(tuple(h[:, s].sum(1) % 2), w)
    exact, plain = OSDDecoder(m, iterations=1, sweep=10), OSDDecoder(m, iterations=1, sweep=0)
    weights = {d.sweep: [] for d in (exact, plain)}
    for s, w in table.items():
        for d in (exact, plain):
            c = d.decode(s)
            assert np.array_equal(h[:, c.astype(bool)].sum(1) % 2, s)
            weights[d.sweep].append(c.sum() - w)
    assert np.mean(np.array(weights[10]) == 0) > 0.97 and np.mean(weights[10]) < np.mean(weights[0])
    assert exact.osd_calls and OSDDecoder(m).decode(np.zeros(len(h))).sum() == 0


def test_osd_miss_rate_at_the_edge_of_the_distance():
    m = code_capacity_model(color_code(7), 0.02)
    h, l, _ = m.arrays()
    rng = np.random.default_rng(7)
    sets = [rng.choice(37, 3, replace=False) for _ in range(1500)]
    missed = {}
    for sweep in (0, 10):
        d = OSDDecoder(m, sweep=sweep)
        missed[sweep] = sum(int((l[:, d.decode(h[:, s].sum(1) % 2).astype(bool)].sum() + l[:, s].sum()) % 2) for s in sets)
    assert missed[10] < missed[0] and missed[10] <= 20


@pytest.mark.parametrize("build", [lambda: color_code(5), lambda: hypergraph_code(HAMMING, HAMMING), lambda: gross_family("72"),
                                   lambda: lifted_product(24, [[[0, 2, 8, 15]]], [[[0, 2, 12, 17]]]), lambda: rotated_surface(5)])
def test_logical_error_rates_fall_with_noise(build):
    code, rates = build(), []
    for p in (0.02, 0.08):
        m = code_capacity_model(code, p)
        r = logical_error_rate(m, OSDDecoder(m), shots=600, seed=9)
        assert r["interval95"][0] <= r["logical_error_rate"] <= r["interval95"][1] and r["invalid_corrections"] == 0
        assert 0 < r["median_latency_seconds"] <= r["p99_latency_seconds"]
        rates.append(r)
    assert rates[0]["interval95"][1] < rates[1]["interval95"][0]


def test_ldpc_experiment_against_surface_code_at_equal_noise():
    code = gross_family("72")
    m = code_capacity_model(code, 0.03)
    r = logical_error_rate(m, OSDDecoder(m), shots=1500, seed=2)
    low, high = r["interval95"]
    assert low <= r["logical_error_rate"] <= high and r["invalid_corrections"] == 0
    assert high < (1 - 0.97 ** 12) / 4  # twelve bare qubits fail 31 percent of the time
    s = code_capacity_model(rotated_surface(3), 0.03)
    surface = logical_error_rate(s, OSDDecoder(s), shots=6000, seed=2)["logical_error_rate"]
    twelve = 1 - (1 - surface) ** 12  # twelve distance-3 patches use 108 data qubits; the LDPC code uses 72
    assert high < twelve


def test_joint_decoding_beats_separate_decoding():
    r = correlated_comparison(rotated_surface(5), 0.12, shots=1500, seed=3)
    assert r["joint"]["logical_errors"] < r["separate"]["logical_errors"]
    assert r["only_separate_failed"] > r["only_joint_failed"] + 2 * math.sqrt(r["only_joint_failed"] + r["only_separate_failed"])
    m = depolarizing_model(color_code(3), 0.01)
    assert corrects_all(m, OSDDecoder(m), 1)


def toric(d):
    ring = [[int(j in (i, (i + 1) % d)) for j in range(d)] for i in range(d)]
    return hypergraph_code(ring, ring)


def test_threshold_fit_matches_the_published_toric_value():
    r = threshold_experiment((8, 12, 16), (0.08, 0.1, 0.12), family=toric, shots=2000, seed=4, bootstrap=40)
    low, high = r["threshold_interval95"]
    # Union-find on the toric code with bit flips and perfect checks: 0.099 (Delfosse and Nickerson).
    assert abs(r["threshold"] - 0.099) < 0.006 and low < r["threshold"] < high and high - low < 0.02 and r["reduced_chi2"] < 3
    below = {x["distance"]: x["logical_error_rate"] for x in r["rows"] if x["physical_error"] == 0.08}
    above = {x["distance"]: x["logical_error_rate"] for x in r["rows"] if x["physical_error"] == 0.12}
    assert below[16] < below[8] and above[16] > above[8] and "not a universal threshold" in r["scope"]
    assert all(x["interval95"][0] <= x["logical_error_rate"] <= x["interval95"][1] for x in r["rows"])


def test_surface_code_threshold_experiment():
    r = threshold_experiment((3, 5, 7), (0.04, 0.07, 0.1, 0.13), shots=2500, seed=4, bootstrap=20)
    rate = {(x["distance"], x["physical_error"]): x["logical_error_rate"] for x in r["rows"]}
    assert rate[7, 0.04] < rate[3, 0.04] and rate[7, 0.13] > rate[3, 0.13]
    # Small patches with boundaries cross well below the large-code value, so only the bracket is checked.
    assert 0.04 < r["threshold_interval95"][0] < r["threshold_interval95"][1] < 0.11
    noisy = threshold_experiment((3, 5), (0.01, 0.025, 0.05), noise="phenomenological", shots=600, seed=2, bootstrap=5)
    rate = {(x["distance"], x["physical_error"]): x["logical_error_rate"] for x in noisy["rows"]}
    assert rate[5, 0.01] < rate[3, 0.01] and rate[5, 0.05] > rate[3, 0.05] and noisy["noise"] == "phenomenological"


# ------------------------------------------------------------------ detector error models
DEM = """
# comment
error(0.1) D0 D1 ^ D2 L0
error[tag](0.25) D0 D0 D1
detector(1, 2) D0
shift_detectors(0, 1.5) 3
repeat 2 {
    error(0.01) D0 L1
    detector(4, 5, 6) D0
    shift_detectors(1) 1
}
logical_observable L2
error(1e-05) D4
"""


def test_detector_model_text():
    m = DetectorModel.parse(DEM)
    assert (m.detectors, m.observables, len(m.faults)) == (10, 3, 5)
    assert m.faults[0] == (0.1, (((0, 1), ()), ((2,), (0,)))) and m.faults[1][1] == (((1,), ()),)
    assert m.coordinates == {0: (1.0, 2.0), 3: (4.0, 6.5, 6.0), 4: (5.0, 6.5, 6.0)}
    assert [f[1] for f in m.faults[2:]] == [(((3,), (1,)),), (((4,), (1,)),), (((9,), ()),)]
    again = DetectorModel.parse(m.text())
    assert again == m
    h, l, p = m.arrays()
    assert h.shape == (10, 5) and h[:, 0].sum() == 3 and len(m.graphlike().faults) == 6
    for bad in ("error(0.1) Q1", "error D1", "teleport D1", "repeat 3 {\nerror(0.1) D0", "error(2) D0", "detector(x) D1"):
        with pytest.raises(ValidationError):
            DetectorModel.parse(bad)
    with pytest.raises(ResourceLimitExceeded):
        DetectorModel.parse("repeat 1000000000 {\nerror(0.1) D0\n}", max_instructions=1000)


def test_detector_models_against_stim():
    stim = pytest.importorskip("stim")
    from sansqrit.qec_a21 import memory_circuit
    circuits = [stim.Circuit.generated("surface_code:rotated_memory_x", distance=3, rounds=4, after_clifford_depolarization=0.004),
                stim.Circuit.generated("repetition_code:memory", distance=5, rounds=300, before_measure_flip_probability=0.01),
                memory_circuit("steane7", rounds=2, measure_error=0.01)]
    try:
        first = stim.DetectorErrorModel(DEM)
    except ValueError:
        first = stim.DetectorErrorModel(DEM.replace("[tag]", ""))  # Stim before 1.15 has no tags
    models = [first] + [c.detector_error_model(decompose_errors=k < 2, flatten_loops=False) for k, c in enumerate(circuits)]
    for dem in models:
        ours = DetectorModel.parse(str(dem))
        assert (ours.detectors, ours.observables) == (dem.num_detectors, dem.num_observables)
        back = stim.DetectorErrorModel(ours.text())
        want = {k: tuple(v) for k, v in dem.get_detector_coordinates().items() if v}
        assert {k: tuple(v) for k, v in back.get_detector_coordinates().items() if v} == want == ours.coordinates
        if dem is models[0]:
            continue  # the hand-written text has a tag and a cancelling pair; its meaning is checked above
        errors = lambda d: [str(x) for x in d.flattened() if x.type == "error"]
        assert [x.replace(" ", "") for x in errors(back)] == [x.replace(" ", "") for x in errors(dem)]


def test_union_find_and_matching_on_a_stim_circuit():
    stim, pymatching = pytest.importorskip("stim"), pytest.importorskip("pymatching")
    c = stim.Circuit.generated("surface_code:rotated_memory_z", distance=3, rounds=3, after_clifford_depolarization=0.005,
                               before_measure_flip_probability=0.005)
    dem = c.detector_error_model(decompose_errors=True)
    det, obs = c.compile_detector_sampler(seed=1).sample(6000, separate_observables=True)
    matching = int((pymatching.Matching(dem).decode_batch(det) != obs).any(1).sum())
    model = DetectorModel.parse(str(dem))
    results = {}
    for decoder in (UnionFindDecoder(model.graphlike()), OSDDecoder(model)):
        wrong = 0
        for s, o in zip(det, obs):
            f = decoder.decode(s)
            assert f is not None and np.array_equal(decoder.h[:, f.astype(bool)].sum(1) % 2, s)
            wrong += bool(((decoder.l[:, f.astype(bool)].sum(1) % 2) != o).any())
        results[decoder.name] = wrong
    assert matching > 20 and all(w < 1.6 * matching for w in results.values()), (matching, results)


# ------------------------------------------------------------------ magic states
def test_distillation_formula_enumeration_and_sampling():
    for p in (0.001, 0.01, 0.05, 0.12):
        a, b = distill_15_to_1(p), distill_enumeration(p)
        assert a["accept"] == pytest.approx(b["accept"], rel=1e-12) and a["output_error"] == pytest.approx(b["output_error"], rel=1e-6)
    assert b["harmful_patterns_by_weight"][:4] == [0, 0, 0, 35] and b["undetected_patterns_by_weight"][1:3] == [0, 0]
    assert distill_15_to_1(1e-3)["output_error"] == pytest.approx(35e-9, rel=0.02)
    a, s = distill_15_to_1(0.05), distill_simulation(0.05, shots=200000, seed=5)
    assert s["accept_interval95"][0] < a["accept"] < s["accept_interval95"][1]
    assert s["output_error_interval95"][0] < a["output_error"] < s["output_error_interval95"][1]


def test_magic_state_plan():
    one = magic_state_plan(10 ** 6, failure_budget=0.1)
    two = magic_state_plan(10 ** 10, failure_budget=0.01, physical_error=1e-3, injected_error=5e-3)
    assert len(one["rounds"]) < len(two["rounds"]) + 1 and two["output_error"] <= two["target_error_per_state"]
    assert two["physical_qubits_per_factory"] == sum(r["units"] * 32 * r["distance"] ** 2 for r in two["rounds"])
    assert two["raw_states_per_output"] > 15 ** len(two["rounds"]) and [r["distance"] for r in two["rounds"]] == sorted(r["distance"] for r in two["rounds"])
    for below, above in zip(two["rounds"], two["rounds"][1:]):  # supply covers demand
        assert below["units"] * below["accept"] / below["cycles"] >= above["units"] * 15 / above["cycles"]
    fast = magic_state_plan(10 ** 6, failure_budget=0.1, runtime_cycles=10 ** 6)
    assert fast["factories"] * 10 ** 6 >= 10 ** 6 * fast["cycles_per_output"] and "planning assumptions" in fast["assumptions"]
    with pytest.raises(ValidationError):
        magic_state_plan(10, physical_error=0.02)


# ------------------------------------------------------------------ hook errors and flags
def test_hook_errors_depend_on_gate_order():
    code = rotated_surface(3)
    check = int(np.argmax(code.hx.sum(1)))
    q = np.flatnonzero(code.hx[check]).tolist()
    row_first, column_first = hook_analysis(code, check, q), hook_analysis(code, check, [q[0], q[2], q[1], q[3]])
    assert row_first["largest_weight"] == column_first["largest_weight"] == 2
    assert {row_first["faults_to_logical"], column_first["faults_to_logical"]} == {2, 3}  # one order halves the protection
    steane = from_stabilizers("steane7")
    assert hook_analysis(steane, 0)["faults_to_logical"] == 2
    with pytest.raises(ValidationError):
        hook_analysis(code, check, [0, 1])


def test_flag_circuit_is_fault_tolerant_and_the_plain_one_is_not():
    flagged, plain = FlagProtocol(), FlagProtocol(flagged=False)
    good, bad = flagged.single_faults(), plain.single_faults()
    assert good["fault_tolerant"] and good["faults_tried"] > 500
    assert not bad["fault_tolerant"] and all(op[0] in {"CX", "P0", "P+"} for _, op, _ in bad["harmful"])
    assert all(1 <= len(t) for t in flagged.tables.values())
    r = {f: FlagProtocol(flagged=f).experiment(0.003, shots=30000, seed=6) for f in (True, False)}
    assert r[True]["interval95"][1] < r[False]["interval95"][0]
    a = flagged.experiment(0.004, shots=40000, seed=7)["logical_error_rate"]
    b = flagged.experiment(0.016, shots=20000, seed=8)["logical_error_rate"]
    assert 1.6 < math.log(b / a) / math.log(4) < 2.4  # two faults are needed, so the rate is quadratic
