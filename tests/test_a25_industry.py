"""Industry studies: the models against independent solvers, and the comparison itself."""
import itertools

import numpy as np
import pytest

from sansqrit import industry_cases_a25 as cases
from sansqrit.errors import SolverUnavailableError, ValidationError
from sansqrit.industry_a25 import CASES, HELD_OUT_SEED, TUNING_SEED, Expr, Model, _baseline, anneal, linearised, list_studies, solve_annealing, solve_cpsat, solve_milp, study

try:
    import ortools  # noqa: F401
    ORTOOLS = True
except ImportError:
    ORTOOLS = False
needs_ortools = pytest.mark.skipif(not ORTOOLS, reason="needs ortools")
IDS = sorted(CASES)
EXACT = {"IND-041", "IND-075"}  # baselines with a model of their own that also prove the optimum
ROUTES = {"IND-051", "IND-088", "IND-093"}
CONTINUOUS = {"IND-031", "IND-046", "IND-048", "IND-089", "IND-090"}  # the baseline may use amounts between the steps of the QUBO


def instance(id, seed):
    return CASES[id].generate(np.random.default_rng(seed))


def test_expressions_and_whole_numbers():
    m = Model()
    a, b = m.whole("a", 5), m.whole("b", 6)
    values = set()
    for bits in itertools.product((0, 1), repeat=6):
        v = dict(zip(m.p.names, bits))
        values.add((a.value(v), b.value(v)))
        assert (3 - (a * 2 - b + 1)).value(v) == 3 - (2 * a.value(v) - b.value(v) + 1)
    assert values == set(itertools.product(range(6), range(7)))
    m.cost(a * 2 + 1)
    m.cost_product(a - 2, 3 - b, 4)
    m.cost_product(a, a, 1)
    p = m.problem()
    for bits in itertools.product((0, 1), repeat=6):
        v = dict(zip(p.names, bits))
        x, y = a.value(v), b.value(v)
        assert p.objective_value(v) == pytest.approx(2 * x + 1 + 4 * (x - 2) * (3 - y) + x * x)
    with pytest.raises(ValidationError):
        m.add(Expr(k=2), "<=", 1)


@pytest.mark.parametrize("sense", ["min", "max"])
def test_linear_form_of_products(sense):
    rng = np.random.default_rng(3)
    for _ in range(8):
        m = Model(sense)
        x = [m.bit(f"x{i}") for i in range(5)]
        for a, b in itertools.combinations(x, 2):
            m.cost_product(a, b, float(rng.integers(-5, 6)))
        m.cost(sum((e * float(rng.integers(-5, 6)) for e in x), Expr()))
        p = m.problem()
        every = [p.objective_value(dict(zip(p.names, bits))) for bits in itertools.product((0, 1), repeat=5)]
        assert p.objective_value(solve_milp(p)) == pytest.approx((min if sense == "min" else max)(every))
        assert linearised(p).is_linear()


def test_annealing_finds_known_minima():
    rng = np.random.default_rng(5)
    for n in (6, 12):
        q = np.triu(rng.integers(-5, 6, (n, n))).astype(float)
        every = min(np.array(b) @ q @ np.array(b) for b in itertools.product((0, 1), repeat=n))
        found = anneal(q, sweeps=100, replicas=20, seed=1)
        assert min(b @ q @ b for b in found) == pytest.approx(every)


@needs_ortools
@pytest.mark.parametrize("id", IDS)
def test_two_solvers_agree_and_the_first_measure_is_optimised(id):
    for seed in (11, 12):
        i = instance(id, seed)
        a, b = solve_milp(i.problem), solve_cpsat(i.problem)
        for v in (a, b):
            assert i.problem.check(v).feasible
        assert i.problem.objective_value(a) == pytest.approx(i.problem.objective_value(b), abs=1e-4)
        first = CASES[id].measures[0]
        assert i.measure(a)[first] == pytest.approx(i.measure(b)[first], abs=1e-4)
        assert set(i.measure(a)) == set(CASES[id].measures)


@pytest.mark.parametrize("id", sorted(EXACT | ROUTES | CONTINUOUS | {"IND-076"}))
def test_baselines_with_their_own_model(id):
    c = CASES[id]
    if id in ROUTES and not ORTOOLS:
        with pytest.raises(SolverUnavailableError):
            _baseline(c, instance(id, 1))
        return
    sign, first, equal = 1 if c.better == "low" else -1, c.measures[0], 0
    for seed in range(20, 26):
        i = instance(id, seed)
        base, broken = _baseline(c, i)
        best = i.measure(solve_milp(i.problem))
        assert broken == 0 and set(base) == set(c.measures)
        loss = sign * (best[first] - base[first])
        equal += abs(loss) < 1e-6
        if id in EXACT:
            assert abs(loss) < 1e-6
        elif id in CONTINUOUS:
            assert loss >= -1e-5  # continuous amounts can only be better than whole steps
            if i.polish:
                assert -1e-5 <= sign * (i.polish(solve_milp(i.problem))[first] - base[first]) <= loss + 1e-5
        else:
            assert loss <= 1e-6  # heuristics cannot be better than the proven optimum
    assert id not in ROUTES or equal >= 5


def test_rules_checked_from_the_data():
    """Decisions are read from the variables and checked with a second formulation of the rules."""
    for seed in range(5):
        i = instance("IND-006", seed)
        v, d = solve_milp(i.problem), i.data
        cash = d["cash"].astype(int).copy()
        for k, (a, b) in enumerate(d["pairs"]):
            if v[f"x{k}"]:
                cash[a] -= d["amount"][k]
                cash[b] += d["amount"][k]
        assert (cash >= 0).all() and i.measure(v)["unsettled_value"] == sum(a for k, a in enumerate(d["amount"]) if not v[f"x{k}"])
        i = instance("IND-095", seed)
        v, d = solve_milp(i.problem), i.data
        start = {int(k[1:].split(".")[0]): int(k.split(".")[1]) for k, on in v.items() if on and k[0] == "x"}
        assert all(start[b] >= start[a] + d["duration"][a] for a, b in d["before"])
        end = max(start[k] + d["duration"][k] for k in start)
        assert all(sum(d["use"][k] for k in start if start[k] <= t < start[k] + d["duration"][k]) <= d["capacity"] for t in range(end))
        assert i.measure(v)["completion_time"] == end
        i = instance("IND-066", seed)
        v, d = solve_milp(i.problem), i.data
        stacks = {}
        for k, on in v.items():
            if on and k[0] == "x":
                box, stack, tier = map(int, k[1:].split("."))
                stacks.setdefault(stack, {})[tier] = box
        assert sorted(b for s in stacks.values() for b in s.values()) == list(range(6)) and all(0 in s for s in stacks.values())
        assert all(d["weight"][list(s.values())].sum() <= d["heaviest"] for s in stacks.values())
        assert i.measure(v)["rehandles"] == sum(d["port"][s[0]] < d["port"][s[1]] for s in stacks.values() if 1 in s)


def test_restoration_and_routes_against_all_orders():
    for seed in range(4):
        i = instance("IND-041", seed)
        d = i.data
        def hours(order):
            clock, total = 0, 0
            for k in order:
                clock += d["hours"][k]
                total += clock * d["people"][k]
            return total / d["people"].sum()
        allowed = [o for o in itertools.permutations(range(5)) if all(d["parent"][k] == 0 or o.index(d["parent"][k] - 1) < o.index(k) for k in range(5))]
        assert _baseline(CASES["IND-041"], i)[0]["restoration_hours"] == pytest.approx(min(map(hours, allowed)))
    distance = np.array([[0, 3, 4], [3, 0, 5], [4, 5, 0]])
    assert cases._length(distance, (0, 1)) == 12 and cases._spoiled(distance, (0, 1), [1, 2]) == 3 + 2 * 8


def test_the_convex_split_against_a_grid():
    linear, square, gain, high = np.array([1.0, 2.0]), np.array([0.5, 0.25]), np.array([1.0, 2.0]), np.array([4.0, 4.0])
    f = cases._cheapest_split(linear, square, gain, high, 6.0)
    cost = lambda a, b: linear @ [a, b] + square @ [a * a, b * b]
    grid = min(cost(a, (6 - a) / 2) for a in np.linspace(0, 4, 4001) if (6 - a) / 2 <= 4)
    assert gain @ f == pytest.approx(6) and cost(*f) == pytest.approx(grid, abs=1e-5)
    assert cases._cheapest_split(linear, square, gain, high, 13.0) is None


@pytest.mark.parametrize("id", IDS)
def test_study(id):
    c = CASES[id]
    if not ORTOOLS and ("CP-SAT" in c.baseline or "OR-Tools" in c.baseline):
        with pytest.raises(SolverUnavailableError):
            study(id, instances=2, tuning=1)
        return
    s = study(id, instances=3, tuning=1, sweeps=60, replicas=16, price_per_hour=3.6)
    assert [r["seed"] for r in s.rows] == [HELD_OUT_SEED + k for k in range(3)] and s.settings["tuning_seed"] == TUNING_SEED
    for r in s.rows:
        assert r["baseline_violations"] == 0 and set(r["baseline"]) == set(r["candidate"]) == set(c.measures)
        assert (r["gap"] is None) == (r["candidate_violations"] > 0)
        if r["gap"] is not None and id != "IND-076":  # every other baseline proves the optimum, or is tested to reach it
            assert r["gap"] >= (-0.05 if id in ROUTES else -1e-5)
        assert min(r["seconds"].values()) > 0
    q = s.summary
    assert q["cost"]["candidate"] == pytest.approx(q["seconds"]["candidate"] / 1000) and q["feasible"]["baseline"] == 3
    good = [r["gap"] for r in s.rows if r["gap"] is not None]
    if good:
        assert q["gap"]["low"] <= np.mean(good) + 1e-12 <= q["gap"]["high"] + 2e-12
    text = s.text()
    assert all(m in text for m in (id, c.baseline, "held-out", "per hour", "keep every rule"))


def test_other_seeds_and_simulated_qaoa():
    r = study("IND-071", instances=2, tuning=1, seed=2, sweeps=40)
    assert [x["seed"] for x in r.rows] == [HELD_OUT_SEED + 2000, HELD_OUT_SEED + 2001]
    m = Model("max")
    x = [m.bit(f"x{k}") for k in range(4)]
    m.add(x[0] + x[1] + x[2] + x[3], "==", 2)
    m.cost(x[0] * 3 + x[1] * 2 + x[2] + x[3])
    from sansqrit.industry_a25 import solve_qaoa
    v, ok, bits = solve_qaoa(m.problem(), penalty=0.3, shots=512)
    assert ok and bits == 4 and m.problem().objective_value(v) == 5


def test_settings_are_checked():
    assert len(list_studies()) == 42 and all(s["better"] in ("low", "high") for s in list_studies())
    for wrong in ({"id": "IND-999"}, {"id": "IND-006", "instances": 1}, {"id": "IND-006", "method": "magic"}, {"id": "IND-006", "price_per_hour": -1.0}):
        with pytest.raises(ValidationError):
            study(**wrong)


def test_an_impossible_penalty_is_reported_as_a_violation():
    i = instance("IND-062", 4)
    _, ok, _ = solve_annealing(i.problem, penalty=1e-6, sweeps=60)
    assert ok is False
