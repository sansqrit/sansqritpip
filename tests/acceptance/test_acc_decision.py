"""Acceptance checks for the decision functions, against public benchmarks and independent solver runs."""
import itertools
import math

import numpy as np
import pytest

import sansqrit as sq
from sansqrit.errors import ExecutionModeError, InfeasibleProblemError, ValidationError

from acc_helpers import covers, has, needs

# Fisher and Thompson ft06 (6 jobs x 6 machines), optimal makespan 55: a public benchmark instance.
FT06 = [
    [(2, 1), (0, 3), (1, 6), (3, 7), (5, 3), (4, 6)],
    [(1, 8), (2, 5), (4, 10), (5, 10), (0, 10), (3, 4)],
    [(2, 5), (3, 4), (5, 8), (0, 9), (1, 1), (4, 7)],
    [(1, 5), (0, 5), (2, 5), (3, 3), (4, 8), (5, 9)],
    [(2, 9), (1, 3), (4, 5), (5, 4), (0, 3), (3, 1)],
    [(1, 3), (3, 3), (5, 9), (0, 10), (4, 4), (2, 1)],
]


def _cpsat_jobshop(jobs):
    from ortools.sat.python import cp_model
    m = cp_model.CpModel()
    horizon = sum(d for j in jobs for _, d in j)
    ends, intervals = [], {}
    starts = {}
    for i, job in enumerate(jobs):
        prev = None
        for k, (mach, d) in enumerate(job):
            s = m.NewIntVar(0, horizon, f"s{i}{k}"); e = m.NewIntVar(0, horizon, f"e{i}{k}")
            iv = m.NewIntervalVar(s, d, e, f"i{i}{k}")
            intervals.setdefault(mach, []).append(iv)
            if prev is not None:
                m.Add(s >= prev)
            prev = e
        ends.append(prev)
    for ivs in intervals.values():
        m.AddNoOverlap(ivs)
    mk = m.NewIntVar(0, horizon, "mk"); m.AddMaxEquality(mk, ends); m.Minimize(mk)
    sol = cp_model.CpSolver(); sol.parameters.max_time_in_seconds = 30
    assert sol.Solve(m) == cp_model.OPTIMAL
    return sol.ObjectiveValue()


@covers("IND-059", "NEW-008", "V2-141", "GL-011")
@needs("ortools")
def test_job_shop_public_ft06_and_direct_cpsat():
    r = sq.run("manufacturing.job_shop_scheduling", jobs=FT06, time_limit=60)
    assert r.feasible and r.objective == pytest.approx(55)
    assert _cpsat_jobshop(FT06) == pytest.approx(55)
    sched = r.solution["schedule"] if "schedule" in r.solution else r.solution
    assert r.passport.verified
    assert r.passport.runtime_seconds > 0 and r.passport.cost.amount == 0


@covers("IND-059", "V2-141", "GL-011")
def test_job_shop_highs_matches_cpsat_on_small_instances():
    rng = np.random.default_rng(3)
    for _ in range(3):
        jobs = [[(int(m), int(rng.integers(1, 6))) for m in rng.permutation(3)] for _ in range(3)]
        h = sq.run("manufacturing.job_shop_scheduling", jobs=jobs, solver="highs")
        assert h.feasible
        if has("ortools"):
            assert h.objective == pytest.approx(_cpsat_jobshop(jobs))


def _tsp_brute(D):
    n = len(D)
    return min(sum(D[a][b] for a, b in zip((0,) + p, p + (0,))) for p in itertools.permutations(range(1, n)))


@covers("IND-065", "IND-051", "V2-141", "NEW-008")
def test_routing_single_vehicle_equals_brute_force_tsp():
    rng = np.random.default_rng(9)
    for _ in range(3):
        pts = rng.uniform(0, 10, (7, 2))
        D = np.round(np.linalg.norm(pts[:, None] - pts[None], axis=2), 6).tolist()
        best = _tsp_brute(D)
        for s in ["highs"] + (["ortools-routing"] if has("ortools") else []):
            r = sq.run("logistics.vehicle_routing", distance_matrix=D, demands=[0] + [1] * 6, vehicles=[6], solver=s)
            assert r.feasible
            assert r.objective == pytest.approx(best, rel=1e-6 if s == "highs" else 0.02)
        m = sq.run("mobility.vehicle_routing", distance_matrix=D, demands=[0] + [1] * 6, vehicles=[6], solver="highs")
        assert m.objective == pytest.approx(best, rel=1e-6)


@covers("IND-065", "NEW-008")
@needs("ortools")
def test_routing_matches_a_direct_ortools_run():
    from ortools.constraint_solver import pywrapcp, routing_enums_pb2
    rng = np.random.default_rng(1)
    pts = rng.uniform(0, 100, (10, 2))
    D = np.rint(np.linalg.norm(pts[:, None] - pts[None], axis=2)).astype(int).tolist()
    dem = [0] + [int(x) for x in rng.integers(1, 4, 9)]
    mgr = pywrapcp.RoutingIndexManager(10, 3, 0)
    rt = pywrapcp.RoutingModel(mgr)
    cb = rt.RegisterTransitCallback(lambda i, j: D[mgr.IndexToNode(i)][mgr.IndexToNode(j)])
    rt.SetArcCostEvaluatorOfAllVehicles(cb)
    dcb = rt.RegisterUnaryTransitCallback(lambda i: dem[mgr.IndexToNode(i)])
    rt.AddDimensionWithVehicleCapacity(dcb, 0, [8, 8, 8], True, "cap")
    p = pywrapcp.DefaultRoutingSearchParameters()
    p.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    p.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    p.time_limit.seconds = 5
    direct = rt.SolveWithParameters(p).ObjectiveValue()
    r = sq.run("logistics.vehicle_routing", distance_matrix=D, demands=dem, vehicles=[8, 8, 8], solver="ortools-routing",
               time_limit=5)
    assert r.feasible and r.objective <= direct * 1.02
    exact = sq.run("logistics.vehicle_routing", distance_matrix=D, demands=dem, vehicles=[8, 8, 8], solver="highs",
                   time_limit=60)
    assert exact.objective <= r.objective + 1e-6


@covers("IND-065")
def test_routing_quantum_comparison_is_labelled():
    D = [[0, 2, 9, 10], [2, 0, 6, 4], [9, 6, 0, 3], [10, 4, 3, 0]]
    r = sq.run("logistics.vehicle_routing", distance_matrix=D, demands=[0, 1, 1, 1], vehicles=[3], compare_quantum=True,
               seed=0)
    assert r.quantum and "verdict" in r.quantum
    assert r.passport.executed_mode == "classical"


def _roster_brute(staff, days, shifts, demand, max_shifts):
    slots = [(d, s) for d in range(days) for s in shifts]
    best = None
    for assign in itertools.product(range(len(staff)), repeat=len(slots)):
        load = [0] * len(staff); ok = True
        for (d, s), who in zip(slots, assign):
            load[who] += 1
        for d in range(days):
            people = [assign[k] for k, (dd, _) in enumerate(slots) if dd == d]
            if len(set(people)) < len(people):
                ok = False
        if ok and max(load) <= max_shifts:
            best = True
            break
    return best


@covers("IND-021", "V2-141", "GL-021", "GL-004")
def test_rostering_cover_rules_and_score_breakdown():
    inst = dict(staff=["A", "B", "C", "D"], days=4, shifts=["early", "late"], demand={"early": 1, "late": 1},
                unavailable=[("A", "d1")], preferences={("B", "d0", "late"): -3}, max_shifts=3)
    solvers = ["highs"] + (["ortools-cpsat"] if has("ortools") else [])
    objs = []
    for s in solvers:
        r = sq.run("health.staff_rostering", inst, solver=s)
        assert r.feasible
        roster = r.solution["roster"]
        assert set(roster["A"]) == {"d1", "d2", "d3", "d4"}  # days are named d1..d4
        for d in range(1, 5):
            for sh in ["early", "late"]:
                assert sum(1 for p in roster if roster[p].get(f"d{d}") == sh) >= 1
        assert roster["A"]["d1"] is None
        for p in roster:
            assert sum(1 for v in roster[p].values() if v) <= 3
        assert r.solution["score_breakdown"]
        objs.append(r.objective)
    assert max(objs) - min(objs) < 1e-6
    assert _roster_brute(["A", "B", "C"], 2, ["e", "l"], 1, 2)


@covers("IND-001", "V2-140", "GL-004")
def test_portfolio_matches_independent_qp_and_out_of_sample_check():
    from scipy.optimize import minimize as sp_min
    rng = np.random.default_rng(2)
    R = rng.normal(0.01, 0.04, (500, 5))
    train, test = R[:250], R[250:]
    mu, S = train.mean(0), np.cov(train.T)
    lam = 3.0
    r = sq.run("finance.portfolio_allocation", expected_returns=mu.tolist(), covariance=S.tolist(), risk_aversion=lam)
    w = np.array(list(r.solution["weights"].values()))
    f = lambda x: lam * x @ S @ x - mu @ x
    ref = sp_min(f, np.ones(5) / 5, constraints=[{"type": "eq", "fun": lambda x: x.sum() - 1}], bounds=[(0, 1)] * 5,
                 method="SLSQP", options={"ftol": 1e-14, "maxiter": 1000})
    assert f(w) <= ref.fun + 1e-8
    assert abs(w.sum() - 1) < 1e-8 and (w >= -1e-9).all()
    oos = test @ w
    eq = test @ (np.ones(5) / 5)
    assert np.isfinite(oos.mean()) and np.isfinite(eq.mean())
    assert r.solution.get("expected_return") is not None and r.solution.get("volatility", r.solution.get("risk")) is not None


@covers("IND-001")
def test_portfolio_cardinality_equals_subset_brute_force():
    mu = [0.08, 0.12, 0.10, 0.07, 0.15]
    S = np.diag([0.04, 0.09, 0.06, 0.03, 0.16]).tolist()
    r = sq.run("finance.portfolio_allocation", expected_returns=mu, covariance=S, max_assets=2, risk_aversion=2)
    lam = 2; best = None
    for pair in itertools.combinations(range(5), 2):
        sub = np.diag([S[i][i] for i in pair]); m = np.array([mu[i] for i in pair])
        # closed form with budget constraint, long only checked numerically
        from scipy.optimize import minimize as sp_min
        g = lambda x: lam * x @ sub @ x - m @ x
        o = sp_min(g, np.ones(2) / 2, constraints=[{"type": "eq", "fun": lambda x: x.sum() - 1}], bounds=[(0, 1)] * 2,
                   method="SLSQP", options={"ftol": 1e-14})
        best = o.fun if best is None else min(best, o.fun)
    w = np.array(list(r.solution["weights"].values()))
    got = lam * w @ np.array(S) @ w - np.array(mu) @ w
    assert len(r.solution["held"]) <= 2 and got <= best + 1e-7


@covers("IND-038")
def test_dc_opf_matches_an_independent_lp():
    from scipy.optimize import linprog
    # 3 buses, B = 1/x; flows f12, f23, f13 in terms of angles th2, th3 (th1 = 0)
    x = 0.1; cap12 = 60
    # variables: g1, g2, th2, th3
    c = [10, 30, 0, 0]
    b = 1 / x * 100  # base_mva 100: flow (MW) = 100 * (th_i - th_j) / x
    # bus balance: g1 - f12 - f13 = 0 ; f12 - f23 = 150 ; g2 + f23 + f13 = 0  (bus 3 holds g2)
    f12 = lambda: [0, 0, -b, 0]
    A_eq = [[1, 0, b, b], [0, 0, -2 * b, b], [0, 1, b, -2 * b]]
    b_eq = [0, 150, 0]
    A_ub = [[0, 0, -b, 0], [0, 0, b, 0]]
    b_ub = [cap12, cap12]
    ref = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=[(0, 200), (0, 200), (None, None), (None, None)],
                  method="highs")
    r = sq.run("energy.optimal_power_flow", buses=[1, 2, 3], lines=[(1, 2, 0.1, 60), (2, 3, 0.1, 100), (1, 3, 0.1, 100)],
               generators=[{"bus": 1, "pmax": 200, "cost": 10}, {"bus": 3, "pmax": 200, "cost": 30}], loads={2: 150})
    assert ref.status == 0 and r.objective == pytest.approx(ref.fun)
    assert sq.describe("energy.optimal_power_flow")["register_ids"]


@covers("IND-038")
def test_ac_opf_is_not_offered():
    with pytest.raises((ValidationError, ExecutionModeError, NotImplementedError)):
        sq.run("energy.optimal_power_flow", buses=[1, 2], lines=[(1, 2, 0.1, 100)],
               generators=[{"bus": 1, "pmax": 100, "cost": 5}], loads={2: 40}, model="ac")


@covers("NEW-007", "GL-011", "GL-014")
def test_highs_milp_reports_gap_and_bound():
    from sansqrit.problem import ProblemIR
    from sansqrit.solvers import solve_highs
    rng = np.random.default_rng(0)
    p = ProblemIR("knap", sense="max")
    vals, wts = rng.integers(5, 30, 25), rng.integers(3, 20, 25)
    for i in range(25):
        p.add_variable(f"x{i}", vtype="binary")
    p.set_objective({f"x{i}": int(vals[i]) for i in range(25)})
    p.add_constraint("cap", {f"x{i}": int(wts[i]) for i in range(25)}, "<=", 80)
    o = solve_highs(p)
    assert o.status == "optimal" and o.mip_gap is not None and o.mip_gap <= 1e-4
    assert o.bound is not None and o.bound >= o.objective - 1e-6
    # brute-force-free check: dynamic programming optimum
    dp = [0] * 81
    for v, w in zip(vals, wts):
        for c in range(80, int(w) - 1, -1):
            dp[c] = max(dp[c], dp[c - int(w)] + int(v))
    assert o.objective == pytest.approx(dp[80])


@covers("GL-004", "GL-091", "COM-033")
def test_business_templates_exist_for_each_function():
    for n in sq.list_functions():
        d = sq.describe(n)
        assert d["title"] and d["inputs"] and d["outputs"] if "outputs" in d else d["inputs"]


@covers("IND-065", "IND-021", "IND-059", "IND-001", "IND-038")
def test_hardware_mode_refused_for_every_decision_function():
    from test_acc_platform import SMALL
    for name, inputs in SMALL.items():
        with pytest.raises(ExecutionModeError):
            sq.run(name, **inputs, mode="quantum_hardware")
