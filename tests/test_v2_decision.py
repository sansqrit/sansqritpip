import math

import numpy as np
import pytest

import sansqrit as sq
from sansqrit.errors import (BudgetExceededError, ExecutionModeError, InfeasibleProblemError, ResourceLimitExceeded,
                             SolverUnavailableError, ValidationError)
from sansqrit.solvers import module_available

ORTOOLS = module_available("ortools")
needs_ortools = pytest.mark.skipif(not ORTOOLS, reason="ortools extra not installed")

RNG = np.random.default_rng(7)
PTS = RNG.uniform(0, 10, (8, 2)).tolist()
DEM = [0, 2, 1, 3, 2, 1, 2, 1]


def test_linear_program_and_duals():
    r = sq.run("optimization.linear_program", c=[3, 5], A_ub=[[1, 0], [0, 2], [3, 2]], b_ub=[4, 12, 18], sense="max")
    assert r.objective == pytest.approx(36.0)
    assert r.feasible and r.passport.verified
    assert r.solution["duals"]["ub1"] == pytest.approx(1.5)


def test_milp_with_integrality():
    r = sq.functions.linear_program([-1, -1], A_ub=[[2, 2]], b_ub=[3], integrality=[1, 1])
    assert r.objective == pytest.approx(-1.0)


def test_infeasible_lp_raises():
    with pytest.raises(InfeasibleProblemError):
        sq.run("optimization.linear_program", c=[1], A_ub=[[1], [-1]], b_ub=[1, -2])


def test_knapsack_and_quantum_comparison_verdict():
    r = sq.run("optimization.knapsack", values=[6, 5, 4, 3, 7, 2], weights=[3, 2, 2, 1, 4, 1], capacity=7,
               compare_quantum=True, seed=0)
    assert r.objective == pytest.approx(16.0)
    assert r.quantum["ran"]
    assert "quantum path" in r.quantum["verdict"].lower() or "matched" in r.quantum["verdict"]


def test_knapsack_simulator_mode_is_labelled_and_compared():
    r = sq.run("optimization.knapsack", values=[6, 5, 4], weights=[3, 2, 2], capacity=4, mode="simulator", seed=1)
    assert r.passport.executed_mode == "simulator"
    assert r.passport.baseline_solver == "highs"
    assert r.passport.maturity == "educational"


def test_maxcut_classical_matches_exact():
    r = sq.functions.maxcut([(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)])
    assert r.objective == pytest.approx(4.0)


def test_qubo_function():
    r = sq.functions.solve_qubo([[-1, 2], [0, -1]])
    assert r.objective == pytest.approx(-1.0)


def test_hardware_mode_is_never_silent():
    with pytest.raises(ExecutionModeError):
        sq.run("optimization.knapsack", values=[1], weights=[1], capacity=1, mode="quantum_hardware")
    with pytest.raises(ExecutionModeError):
        sq.run("optimization.linear_program", c=[1], mode="simulator")


def test_routing_solvers_agree_and_verify():
    objs = {}
    for s in ["highs", "heuristic-savings"] + (["ortools-routing"] if ORTOOLS else []):
        r = sq.run("logistics.vehicle_routing", locations=PTS, demands=DEM, vehicles=[6, 6, 6], solver=s)
        assert r.feasible, r.passport.checks
        served = sorted(stop for route in r.solution["routes"] for stop in route["stops"])
        assert served == [str(i) for i in range(1, 8)]
        objs[s] = r.objective
    assert objs["highs"] <= objs["heuristic-savings"] + 1e-6
    if ORTOOLS:
        assert objs["ortools-routing"] == pytest.approx(objs["highs"], rel=0.02)


def test_routing_time_windows_respected():
    tw = [(0, 100)] + [(0, 12)] * 3 + [(10, 40)] * 4
    r = sq.run("logistics.vehicle_routing", locations=PTS, demands=DEM, vehicles=[6, 6, 6], time_windows=tw,
               service_times=[0] + [1] * 7, solver="highs")
    assert r.feasible
    names = {c["name"]: c["passed"] for c in r.passport.checks}
    assert names["time windows"]


def test_routing_excel_input(tmp_path):
    pytest.importorskip("openpyxl")
    import openpyxl
    wb = openpyxl.Workbook()
    ws = wb.active; ws.title = "orders"
    ws.append(["id", "x", "y", "demand"])
    for i, (x, y) in enumerate(PTS):
        ws.append(["depot" if i == 0 else f"c{i}", x, y, DEM[i]])
    f = wb.create_sheet("fleet"); f.append(["vehicle", "capacity"])
    for k in range(3):
        f.append([f"truck{k}", 6])
    wb.save(tmp_path / "orders.xlsx")
    r = sq.run("logistics.vehicle_routing", data="orders.xlsx", solver="heuristic-savings")
    assert r.feasible and r.solution["depot"] == "depot"
    assert {rt["vehicle"] for rt in r.solution["routes"]} <= {"truck0", "truck1", "truck2"}


def test_routing_infeasible_capacity():
    with pytest.raises(InfeasibleProblemError):
        sq.run("logistics.vehicle_routing", locations=PTS, demands=DEM, vehicles=[2, 2])


def test_routing_simulator_mode_refused_for_large_instance():
    with pytest.raises(ResourceLimitExceeded):
        sq.run("logistics.vehicle_routing", locations=PTS, demands=DEM, vehicles=[6, 6, 6], mode="simulator")


ROSTER = dict(staff=["A", "B", "C", "D"], days=5, shifts=["morning", "evening", "night"],
              demand={"morning": 1, "evening": 1, "night": 1}, unavailable=[("A", "d2")],
              preferences={("B", "d1", "night"): -5, ("C", "d3", "morning"): 2}, max_shifts=4)


def test_rostering_highs_is_feasible_and_scored():
    r = sq.run("health.staff_rostering", ROSTER, solver="highs")
    assert r.feasible
    assert r.solution["roster"]["A"]["d2"] is None
    assert "score_breakdown" in r.solution


@needs_ortools
def test_rostering_cpsat_matches_highs():
    a = sq.run("health.staff_rostering", ROSTER, solver="ortools-cpsat")
    b = sq.run("health.staff_rostering", ROSTER, solver="highs")
    assert a.objective == pytest.approx(b.objective)


def test_rostering_detects_impossible_demand():
    with pytest.raises(InfeasibleProblemError):
        sq.run("health.staff_rostering", staff=["A"], days=2, shifts=["day", "night"], demand=1)


JOBS = [[(0, 3), (1, 2), (2, 2)], [(0, 2), (2, 1), (1, 4)], [(1, 4), (2, 3)]]


def test_job_shop_highs_optimal_makespan():
    r = sq.run("manufacturing.job_shop_scheduling", jobs=JOBS, solver="highs")
    assert r.objective == pytest.approx(11.0) and r.feasible


@needs_ortools
def test_job_shop_cpsat_matches_highs():
    r = sq.run("manufacturing.job_shop_scheduling", jobs=JOBS)
    assert r.passport.solver == "ortools-cpsat"
    assert r.objective == pytest.approx(11.0)
    assert r.passport.baseline_objective == pytest.approx(11.0)


MU = [0.10, 0.20, 0.15, 0.12]
COV = [[0.10, 0.02, 0.04, 0.0], [0.02, 0.30, 0.06, 0.01], [0.04, 0.06, 0.20, 0.02], [0.0, 0.01, 0.02, 0.08]]


def test_portfolio_qp_matches_closed_form_kkt():
    r = sq.run("finance.portfolio_allocation", expected_returns=MU, covariance=COV, risk_aversion=2, min_weight=-10, max_weight=10)
    # unconstrained-sign mean variance with budget: w = (1/2l) S^-1 (mu - nu 1)
    S = np.array(COV); m = np.array(MU); one = np.ones(4); Si = np.linalg.inv(S); lam = 2
    nu = (one @ Si @ m - 2 * lam) / (one @ Si @ one)
    w = Si @ (m - nu * one) / (2 * lam)
    got = np.array(list(r.solution["weights"].values()))
    assert np.allclose(got, w, atol=1e-5)


def test_portfolio_target_return_and_cardinality():
    r = sq.run("finance.portfolio_allocation", expected_returns=MU, covariance=COV, target_return=0.14, max_assets=2)
    assert r.feasible and len(r.solution["held"]) <= 2
    assert r.solution["expected_return"] >= 0.14 - 1e-6


def test_portfolio_mad_milp():
    R = np.random.default_rng(0).normal(0.01, 0.05, (60, 5))
    r = sq.run("finance.portfolio_allocation", returns=R, risk_model="mad", max_assets=2, risk_aversion=1)
    assert r.feasible and r.passport.solver == "highs" and len(r.solution["held"]) <= 2


def test_portfolio_rejects_bad_covariance():
    with pytest.raises(ValidationError):
        sq.run("finance.portfolio_allocation", expected_returns=[0.1, 0.2], covariance=[[1, 2], [2, 1]])


def test_dc_opf_congestion_and_lmps():
    r = sq.run("energy.optimal_power_flow", buses=[1, 2, 3], lines=[(1, 2, 0.1, 60), (2, 3, 0.1, 100), (1, 3, 0.1, 100)],
               generators=[{"bus": 1, "pmax": 200, "cost": 10}, {"bus": 3, "pmax": 200, "cost": 30}], loads={2: 150})
    assert r.objective == pytest.approx(3900.0)
    assert r.solution["dispatch"] == pytest.approx({"G0": 30.0, "G1": 120.0})
    assert r.solution["lmp"] == pytest.approx({"1": 10.0, "2": 50.0, "3": 30.0})
    assert r.report["congestion_cost"] == pytest.approx(2400.0)
    assert r.feasible


def test_dc_opf_uncongested_equals_economic_dispatch():
    r = sq.functions.optimal_power_flow([1, 2], [(1, 2, 0.05, None)], [{"bus": 1, "pmax": 100, "cost": 20}], {2: 80})
    assert r.objective == pytest.approx(1600.0) and r.report["congestion_cost"] == pytest.approx(0.0)


def test_dc_opf_load_shedding_reports_unserved():
    r = sq.run("energy.optimal_power_flow", buses=[1, 2], lines=[(1, 2, 0.1, 50)],
               generators=[{"bus": 1, "pmax": 200, "cost": 10}], loads={2: 80}, allow_load_shedding=True)
    assert r.solution["load_shed_mw"] == pytest.approx(30.0)


def test_spend_cap_is_enforced():
    from sansqrit.contracts import CostQuote
    from sansqrit.preflight import enforce_budget, quote
    q = quote("aws_braket", "iqm_garnet", shots=1000)
    assert q.amount == pytest.approx(0.30 + 1.45)
    with pytest.raises(BudgetExceededError):
        enforce_budget(q, 1.0)
    enforce_budget(CostQuote(amount=0.0), 0.0)


def test_requested_missing_solver_is_an_error(monkeypatch):
    from sansqrit.solvers import base
    monkeypatch.setitem(base.SOLVERS, "ortools-cpsat", base.SolverInfo("ortools-cpsat", "cp", True, ("definitely_missing_module",), "ortools"))
    with pytest.raises(SolverUnavailableError):
        sq.run("manufacturing.job_shop_scheduling", jobs=JOBS, solver="ortools-cpsat")
    r = sq.run("manufacturing.job_shop_scheduling", jobs=JOBS)  # auto: picks HiGHS and says why
    assert r.passport.solver == "highs"
