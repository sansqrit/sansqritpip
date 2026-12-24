"""Instructions for patches, their places, T state factories, and anyons."""
import cmath
import math

import numpy as np
import pytest

from sansqrit.algorithms_a22 import run_state
from sansqrit.anyons_a36 import AnyonModel, Braids, bracket, braid_group_size, fibonacci, find_braid, gate_distance, ising, jones_value, su2_level, surface_code_statistics, toric
from sansqrit.errors import FeatureNotAvailableError, ResourceLimitExceeded, ValidationError
from sansqrit.faults_a36 import Noise
from sansqrit.logical_a36 import Factory, check_program, compile_logical, error_budget, measured_rates, place_qubits, plan_factories, route, run_factories, sample_program
from sansqrit.quantum.circuit_ir import CircuitIR


def random_circuit(rng, n, gates):
    c, names = CircuitIR(n), ["h", "s", "sdg", "t", "tdg", "x", "y", "z", "cx", "cz", "swap", "ccx", "ccz"]
    for _ in range(gates):
        k = names[int(rng.integers(len(names) if n > 2 else 11))]
        size = 3 if k in ("ccx", "ccz") else 2 if k in ("cx", "cz", "swap") else 1
        c.append(k, [int(x) for x in rng.permutation(n)[:size]])
    return c


# ------------------------------------------------------------------ programs
def test_programs_equal_their_circuits():
    rng = np.random.default_rng(11)
    for _ in range(25):
        assert check_program(random_circuit(rng, int(rng.integers(2, 5)), 20), seeds=range(3)) == pytest.approx(1)


def test_only_three_kinds_of_steps_and_free_gates():
    c = CircuitIR(2)
    c.h(0).x(1).z(0).append("swap", [0, 1])
    p = compile_logical(c)
    assert p.gadgets == [] and p.depth() == 0 and abs(np.vdot(run_state(c), p.run().state())) == pytest.approx(1)
    c.t(0).cx(0, 1).s(1)
    p = compile_logical(c)
    assert {s.kind for s in p.steps} == {"prepare", "joint", "read"}
    assert p.counts()["cx"] == p.counts()["t"] == p.counts()["s"] == 1 and p.depth() == 5
    assert p.text().count("\n") == len(p.steps) - 1 and "if r" in p.text()


def test_readings_follow_the_right_chances():
    c = CircuitIR(2, 2)
    c.h(0).t(0).h(0).cx(0, 1).measure(0, 0).measure(1, 1)
    p = compile_logical(c)
    ones = 0
    for seed in range(600):
        b = p.run(seed=seed).bits()
        assert b[0] == b[1]
        ones += b[0]
    assert abs(ones / 600 - math.sin(math.pi / 8) ** 2) < 0.06
    with pytest.raises(ValidationError):
        p.run().state()


def test_known_faults_have_the_expected_effect():
    c = CircuitIR(2)
    c.h(0).cx(0, 1)
    p, want = compile_logical(c), run_state(c)
    first = next(k for k, s in enumerate(p.steps) if s.kind == "joint")
    got = p.run(seed=1, faults={first: "flip"}).state()  # a wrong Z Z result turns the target over
    wrong = CircuitIR(2)
    wrong.h(0).cx(0, 1).x(1)
    assert abs(np.vdot(want, got)) < 1e-9 and abs(np.vdot(run_state(wrong), got)) == pytest.approx(1)
    t = CircuitIR(1)
    t.h(0).t(0)
    p = compile_logical(t)
    k = next(i for i, s in enumerate(p.steps) if s.letters == "T")
    z = CircuitIR(1)
    z.h(0).t(0).z(0)
    assert abs(np.vdot(run_state(z), p.run(faults={k: {p.steps[k].patches[0]: "Z"}}).state())) == pytest.approx(1)


def test_other_gates_are_refused():
    for build in (lambda c: c.rx(0.3, 0), lambda c: c.measure(0, 0).x(0), lambda c: c.append("reset", [0])):
        c = CircuitIR(1, 1)
        build(c)
        with pytest.raises(FeatureNotAvailableError):
            compile_logical(c)


def test_error_budget_from_decoded_patches():
    rates = {k: v["rate"] for k, v in measured_rates(3, Noise.same(0.004), shots=1500).items()}
    better = {k: v["rate"] for k, v in measured_rates(3, Noise.same(0.0015), shots=1500).items()}
    assert set(rates) == {"joint", "cx", "wait"} and rates["cx"] > better["cx"] and rates["cx"] > rates["joint"] >= 0
    c = random_circuit(np.random.default_rng(1), 3, 12)
    p = compile_logical(c)
    b = error_budget(p, rates, t_error=1e-3)
    n = p.counts()
    assert b["gadgets"] == pytest.approx(n["cx"] * rates["cx"] + n["s"] * rates["joint"] + n["t"] * (2 * rates["joint"] + 1e-3))
    r = sample_program(c, {"cx": 0.01, "joint": 0.005, "wait": 0}, t_error=0.005, shots=800)
    assert r["budget"] / 6 < r["rate"] and r["interval95"][0] < r["budget"]
    assert sample_program(c, {"cx": 0, "joint": 0, "wait": 0}, shots=50)["rate"] == 0
    with pytest.raises(ValidationError):
        error_budget(p, {"cx": 2, "joint": 0, "wait": 0})


# ------------------------------------------------------------------ places
def crossing_pairs():
    """Many gates between far places, if qubits stay in order."""
    c = CircuitIR(8)
    for _ in range(4):
        for a in range(4):
            c.cx(a, 7 - a)
    return compile_logical(c)


def test_route_keeps_all_rules():
    p = crossing_pairs()
    r = route(p, range(8), rows=2, columns=4)
    lanes = {(a, b) for a in range(5) for b in range(9) if not (a % 2 and b % 2)}
    start = {k: t for t, k, _ in r["plan"]}
    assert len(start) == len(p.gadgets) and r["steps"] >= r["lower_bound"]
    for k, before in enumerate(p.after()):
        assert all(start[j] + p.gadgets[j].duration <= start[k] for j in before)
    for step in range(r["steps"]):
        used = [t for s, k, way in r["plan"] if s <= step < s + p.gadgets[k].duration for t in way]
        assert len(used) == len(set(used)) and set(used) <= lanes
    for _, k, way in r["plan"]:
        assert all(abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1 for a, b in zip(way, way[1:]))


def test_search_finds_better_places():
    p = crossing_pairs()
    plain, found = place_qubits(p, rows=2, columns=4, method="rows"), place_qubits(p, rows=2, columns=4, tries=400)
    assert (found["steps"], found["way_tiles"]) < (plain["steps"], plain["way_tiles"])
    assert found["steps"] >= found["lower_bound"] == 8
    small = compile_logical(random_circuit(np.random.default_rng(4), 4, 18))
    best = place_qubits(small, rows=2, columns=2, method="all")
    near = place_qubits(small, rows=2, columns=2, tries=200)
    assert best["tested"] == 24 and best["steps"] <= near["steps"] <= best["steps"] * 1.2
    with pytest.raises(ValidationError):
        place_qubits(p, rows=1, columns=2)
    with pytest.raises(ResourceLimitExceeded):
        place_qubits(p, rows=3, columns=4, method="all")


# ------------------------------------------------------------------ factories
def many_t(n=4, layers=6):
    c = CircuitIR(n)
    for _ in range(layers):
        for a in range(n):
            c.t(a).h(a)
    return compile_logical(c)


def test_factory_run_by_hand():
    p = many_t(1, 3)  # three T gates in a row, two steps each
    r = run_factories(p, Factory(steps=5), 1)
    assert r["steps"] == 17 == r["lower_bound"] and r["made"] == 3 and r["thrown_away"] == 0  # states at 5, 10, 15
    late = run_factories(p, Factory(steps=5), 1, bad=[(0, 0)])  # the first state is thrown away: everything one run later
    assert late["steps"] == 22 and late["thrown_away"] == 1
    fast = run_factories(p, Factory(steps=5), 10)
    assert fast["steps"] == 5 + 6 and fast["peak_buffer"] == 4


def test_factories_against_the_limits():
    p = many_t()
    rows = [run_factories(p, Factory(steps=6), k) for k in (1, 2, 4, 8)]
    assert all(r["steps"] >= r["lower_bound"] and r["made"] >= r["t_states"] == 24 for r in rows)
    assert [r["steps"] for r in rows] == sorted((r["steps"] for r in rows), reverse=True)
    lossy = np.mean([run_factories(p, Factory(steps=6, accept=0.5), 2, seed=s)["steps"] for s in range(8)])
    assert 1.5 < lossy / rows[1]["steps"] < 2.6
    plan = plan_factories(p, Factory(steps=6))
    assert plan["best"]["volume"] == min(r["volume"] for r in plan["rows"]) and plan["best"]["count"] >= 1
    with pytest.raises(ValidationError):
        run_factories(p, Factory(batch=8), 1, buffer=4)
    with pytest.raises(ValidationError):
        Factory(accept=0)


# ------------------------------------------------------------------ anyons
MODELS = [fibonacci, ising, toric, *(lambda k=k: su2_level(k) for k in (1, 2, 3, 4))]


@pytest.mark.parametrize("make", MODELS)
def test_consistency_equations(make):
    r = make().check()
    assert r["associative"] == 0 and max(r["unitary"], r["pentagon"], r["hexagon"]) < 1e-12


def test_a_wrong_table_is_noticed():
    good = fibonacci()
    bad_f = AnyonModel("bad", good.kinds, good.fuse, lambda *k: good._f(*k) * (1 if k[:4] != ("tau",) * 4 or k[4:] != ("tau", "tau") else -1), good._r)
    bad_r = AnyonModel("bad", good.kinds, good.fuse, good._f, lambda a, b, c: good._r(a, b, c) * (1j if a == b == "tau" else 1))
    assert bad_f.check()["pentagon"] > 0.1 and bad_r.check()["hexagon"] > 0.1 and bad_r.check()["pentagon"] < 1e-12
    with pytest.raises(ValidationError):
        AnyonModel("no partner", ("1", "a"), lambda a, b: [b] if a == "1" else [a], good._f, good._r)


def test_fusion_and_dimensions():
    fib = fibonacci()
    assert fib.fuse("tau", "tau") == ("1", "tau") and fib.partner("tau") == "tau"
    assert [fib.count(["tau"] * n, "1") for n in range(1, 10)] == [0, 1, 1, 2, 3, 5, 8, 13, 21]
    assert fib.dimensions["tau"] == pytest.approx((1 + math.sqrt(5)) / 2)
    i = ising()
    assert i.count(["sigma"] * 6, "1") == 4 and i.dimensions["sigma"] == pytest.approx(math.sqrt(2)) and "sigma x sigma = 1 + psi" in i.table()
    assert i.twist("sigma") == pytest.approx(cmath.exp(1j * math.pi / 8)) and i.twist("psi") == pytest.approx(-1)
    assert fib.twist("tau") == pytest.approx(cmath.exp(4j * math.pi / 5))
    s = su2_level(3)
    assert s.fuse("2", "2") == ("0", "2") and s.dimensions["2"] == pytest.approx(fib.dimensions["tau"])
    assert su2_level(10).fuse("8", "8") == ("0", "2", "4")  # the level cuts off the higher spins
    with pytest.raises(ResourceLimitExceeded):
        su2_level(11)


def test_toric_code_against_strings_on_a_patch():
    t = toric()
    seen = surface_code_statistics()
    assert t.monodromy("e", "m", "em") == seen["e around m"] == -1
    assert t.monodromy("e", "e", "1") == seen["e past e"] == 1 and seen["e around nothing"] == 1
    assert t.twist("em") == pytest.approx(-1)  # e and m together are a fermion


def test_braids_and_gates():
    b = Braids(fibonacci(), ["tau"] * 3, "tau")
    assert b.dimension == 2 and b.check() < 1e-12 and Braids(fibonacci(), ["tau"] * 6, "1").check() < 1e-12
    assert np.allclose(b.matrix([1, 2, 1]), b.matrix([2, 1, 2])) and np.allclose(b.matrix([1, -1]), np.eye(2))
    h = np.array([[1, 1], [1, -1]]) / math.sqrt(2)
    errors = [find_braid(b, h, length=n) for n in (2, 6, 14)]
    assert errors[0]["distance"] > errors[1]["distance"] > errors[2]["distance"] and errors[2]["distance"] < 0.05
    assert gate_distance(h, b.matrix(errors[2]["braid"])) == pytest.approx(errors[2]["distance"])
    exact = b.matrix([1, 1, 2, -1])
    assert find_braid(b, exact, length=4)["distance"] < 1e-6
    with pytest.raises(ResourceLimitExceeded):
        find_braid(b, h, length=60)
    with pytest.raises(ResourceLimitExceeded):
        Braids(fibonacci(), ["tau"] * 30, "1")


def test_ising_braids_are_clifford_gates_only():
    b = Braids(ising(), ["sigma"] * 4, "1")
    assert braid_group_size(b) == 24  # the one-qubit Clifford group
    assert braid_group_size(Braids(fibonacci(), ["tau"] * 3, "tau"), limit=1000) is None
    t = np.diag([1, cmath.exp(1j * math.pi / 4)])
    assert find_braid(b, t, length=10)["distance"] == pytest.approx(find_braid(b, t, length=4)["distance"]) and find_braid(b, t, length=4)["distance"] > 0.2


KNOTS = {"unknot": ([1], 2, lambda t: 1), "right trefoil": ([1, 1, 1], 2, lambda t: t + t**3 - t**4), "left trefoil": ([-1, -1, -1], 2, lambda t: t**-1 + t**-3 - t**-4),
         "figure eight": ([1, -2, 1, -2], 3, lambda t: t**2 - t + 1 - t**-1 + t**-2), "five crossings": ([1] * 5, 2, lambda t: t**2 + t**4 - t**5 + t**6 - t**7)}


@pytest.mark.parametrize("name", list(KNOTS))
@pytest.mark.parametrize("level", [2, 3, 5])
def test_knots_from_anyons(name, level):
    braid, strands, polynomial = KNOTS[name]
    want = polynomial(cmath.exp(2j * math.pi / (level + 2)))
    assert jones_value(braid, strands, level=level) == pytest.approx(want, abs=1e-9)
    assert jones_value(braid, strands, level=level, method="sum") == pytest.approx(want, abs=1e-9)
    # another braid with the same closure
    assert jones_value([*braid, strands], strands + 1, level=level) == pytest.approx(want, abs=1e-9)


def test_knot_limits():
    assert bracket([], 1, 1j * 1.1) == pytest.approx(1)
    with pytest.raises(ResourceLimitExceeded):
        bracket([1] * 19, 2, 1j)
    for bad in (([3], 2), ([0], 2), ([1], 1)):
        with pytest.raises(ValidationError):
            jones_value(*bad)
