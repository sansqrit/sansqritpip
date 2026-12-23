"""Certificates, solver comparison, deadlines, repair, previous plans and decomposition."""
import itertools
import math
import time

import numpy as np
import pytest

from sansqrit.decide_a26 import (SOLVERS, DeadlineError, DeadlineRouter, certify, decompose, dive, dual_bound, improve, reoptimize, repair, solve_before, solve_highs_model,
                                 tournament, warm_start)
from sansqrit.errors import SolverUnavailableError, ValidationError
from sansqrit.problem.ir import ProblemIR
from sansqrit.solvers.base import SolveOutcome, module_available


def knapsack(n, seed, rules=2, sense="max"):
    rng = np.random.default_rng(seed)
    p = ProblemIR(f"pack{seed}", sense=sense)
    for i in range(n):
        p.add_variable(f"x{i}", vtype="binary")
    w = rng.integers(3, 20, (rules, n))
    p.set_objective({f"x{i}": float(v) for i, v in enumerate(rng.integers(5, 40, n))})
    for r in range(rules):
        p.add_constraint(f"r{r}", {f"x{i}": float(w[r, i]) for i in range(n)}, "<=" if sense == "max" else ">=", float(w[r].sum() // 2))
    return p


def best_by_enumeration(p):
    names = p.names
    values = [p.objective_value(x) for bits in itertools.product((0.0, 1.0), repeat=len(names)) if p.check(x := dict(zip(names, bits))).feasible]
    return (min if p.sense == "min" else max)(values) if values else None


# ------------------------------------------------------------------ certificates
@pytest.mark.parametrize("seed", range(12))
def test_dual_bound_holds_for_any_multipliers(seed):
    rng = np.random.default_rng(seed)
    p = ProblemIR("lp", sense="min" if seed % 2 else "max")
    for i in range(4):
        p.add_variable(f"x{i}", lb=float(rng.integers(-3, 1)), ub=float(rng.integers(2, 6)))
    p.set_objective({f"x{i}": float(c) for i, c in enumerate(rng.integers(-9, 10, 4))}, constant=2.0)
    point = {f"x{i}": float(rng.uniform(v.lb, v.ub)) for i, v in enumerate(p.variables.values())}
    for r in range(3):
        a = {f"x{i}": float(c) for i, c in enumerate(rng.integers(-5, 6, 4))}
        at = sum(c * point[v] for v, c in a.items())
        s = ("<=", ">=", "==")[r]
        p.add_constraint(f"c{r}", a, s, at + (1 if s == "<=" else -1 if s == ">=" else 0))
    out = solve_highs_model(p)
    assert out.status == "optimal"
    assert dual_bound(p, out.duals) == pytest.approx(out.objective, abs=1e-6)  # strong duality at the optimum
    for _ in range(50):
        b = dual_bound(p, {f"c{r}": float(y) for r, y in enumerate(rng.normal(0, 5, 3))})
        assert b <= out.objective + 1e-9 if p.sense == "min" else b >= out.objective - 1e-9
    c = certify(p, out)
    assert c["optimal"] and "recomputed" in c["basis"]


def test_optimal_is_not_claimed_without_proof():
    p = knapsack(8, 1)
    best = best_by_enumeration(p)
    out = solve_highs_model(p)
    good = certify(p, out)
    assert good["optimal"] and good["objective"] == best and not good["claim_without_proof"]
    bragging = SolveOutcome("other", "optimal", out.x, best)  # right, but without a bound
    c = certify(p, bragging)
    assert c["feasible"] and not c["optimal"] and c["gap"] is None and c["claim_without_proof"]
    worse = SolveOutcome("other", "optimal", dict.fromkeys(p.names, 0.0), 0.0, bound=best)
    c = certify(p, worse)
    assert not c["optimal"] and c["gap"] == best and c["claim_without_proof"]
    wrong = certify(p, SolveOutcome("other", "optimal", out.x, best, bound=best - 5))  # "at most best - 5" is refuted by the answer
    assert not wrong["optimal"] and wrong["bound"] is None and "contradicted" in wrong["basis"]
    broken = certify(p, SolveOutcome("other", "optimal", dict.fromkeys(p.names, 1.0), 999.0, bound=999.0))
    assert not broken["feasible"] and not broken["optimal"] and broken["violations"]


# ------------------------------------------------------------------ tournament
@pytest.mark.parametrize("sense", ["min", "max"])
def test_tournament_checks_every_answer_and_names_the_proven_best(sense):
    p = knapsack(10, 3, sense=sense)
    best = best_by_enumeration(p)

    def cheat(problem, *, seconds, seed):
        return SolveOutcome("cheat", "optimal", dict.fromkeys(problem.names, 1.0 if sense == "max" else 0.0), 1e9, bound=1e9)

    def weak(problem, *, seconds, seed):
        return SolveOutcome("weak", "feasible", dict.fromkeys(problem.names, 0.0 if sense == "max" else 1.0))

    t = tournament(p, {**{k: SOLVERS[k] for k in ("highs", "dive", "annealing", "cpsat")}, "cheat": cheat, "weak": weak}, seeds=(0, 1), price_per_hour=3.6)
    rows = {r["solver"]: r for r in t.rows}
    assert rows["highs"]["objective"] == best == pytest.approx(t.best_bound) and rows["highs"]["optimal"]
    assert rows["cheat"]["answers"] == 0 and rows["cheat"]["objective"] is None and t.winner != "cheat" and rows[t.winner]["objective"] == best
    assert not rows["weak"]["optimal"] and rows["weak"]["gap"] > 0
    for r in t.rows:
        if r["skipped"]:
            assert r["solver"] == "cpsat" and not module_available("ortools")
        else:
            assert r["runs"] == 2 and r["cost"] == pytest.approx(r["seconds"] * 0.001) and r["seconds"] > 0
        if r["objective"] is not None:
            assert (r["objective"] - best) * (1 if sense == "min" else -1) >= -1e-9
    assert "best: " in t.text() and "not run" not in t.text() or not module_available("ortools")


def test_tournament_says_why_a_solver_was_not_run():
    p = ProblemIR("mix", sense="max")
    p.add_variable("a", ub=3.5)
    p.add_variable("b", ub=5, vtype="integer")
    p.set_objective({"a": 1, "b": 2})
    p.add_constraint("c", {"a": 1, "b": 1}, "<=", 6.2)
    t = tournament(p)
    rows = {r["solver"]: r for r in t.rows}
    assert rows["highs"]["objective"] == pytest.approx(11.2) and rows["annealing"]["skipped"] and rows["cpsat"]["skipped"]
    assert "yes/no" in t.text()
    with pytest.raises(ValidationError, match="unknown solver"):
        tournament(p, ["best"])
    p.set_objective({}, {("a", "a"): 1.0})
    with pytest.raises(ValidationError, match="linear"):
        tournament(p)


@pytest.mark.skipif(not module_available("ortools"), reason="needs OR-Tools")
@pytest.mark.parametrize("seed", range(4))
def test_cpsat_model_agrees_with_enumeration(seed):
    p = knapsack(9, seed, sense="min" if seed % 2 else "max")
    p.set_objective({v: c / 10 for v, c in p.linear.items()}, constant=1.5)
    out = SOLVERS["cpsat"](p)
    assert certify(p, out)["optimal"] and out.objective == pytest.approx(best_by_enumeration(p)) and out.bound == pytest.approx(out.objective)


# ------------------------------------------------------------------ deadline
def hang(problem, *, seconds, seed):
    time.sleep(60)


def crash(problem, *, seconds, seed):
    import os
    os._exit(3)


def broken_answer(problem, *, seconds, seed):
    return SolveOutcome("bad", "optimal", dict.fromkeys(problem.names, 1.0), 1.0, bound=1.0)


def test_the_answer_comes_before_the_deadline_or_the_failure_is_reported():
    p = knapsack(12, 5)
    router = DeadlineRouter(main=hang, quick="dive", reserve=0.2)
    r = router.solve(p, seconds=3)
    assert r["fallback"] and r["used"] == "quick" and r["seconds"] <= 3 and p.check(r["solution"]).feasible
    assert r["steps"][-1]["result"] == "stopped at the deadline" and not r["optimal"]
    lonely = DeadlineRouter(main=hang, quick=None, reserve=0.2)
    t = time.perf_counter()
    with pytest.raises(DeadlineError) as e:
        lonely.solve(p, seconds=1.5)
    assert time.perf_counter() - t < 1.9 and e.value.details["steps"]
    assert lonely.report()["missed"] == 1 and lonely.report()["requests"] == 1
    late = DeadlineRouter(main=hang, quick=lambda q, *, seconds, seed: time.sleep(0.4) or dive(q), reserve=0.0)
    with pytest.raises(DeadlineError, match="later than"):
        late.solve(p, seconds=0.2)
    assert late.report()["missed"] == 1


def test_a_better_main_answer_replaces_the_quick_one():
    p = knapsack(14, 6, rules=3)

    def poor(q, *, seconds, seed):
        return SolveOutcome("poor", "feasible", dict.fromkeys(q.names, 0.0), 0.0)

    r = DeadlineRouter(quick=poor).solve(p, seconds=30)
    assert r["used"] == "main" and r["optimal"] and r["objective"] == best_by_enumeration(p) and not r["fallback"]
    for bad in (crash, broken_answer):
        router = DeadlineRouter(main=bad, quick=poor)
        r = router.solve(p, seconds=20)
        assert r["used"] == "quick" and r["objective"] == 0 and r["seconds"] < 20
    report = router.report()
    assert report["requests"] == 1 and report["fallbacks"] == 1 and report["seconds"]["p50"] == pytest.approx(router.log[0]["seconds"])
    assert solve_before(p, seconds=30)["objective"] <= best_by_enumeration(p)


# ------------------------------------------------------------------ repair
@pytest.mark.parametrize("seed", range(6))
def test_repair_finds_the_closest_valid_plan(seed):
    p = knapsack(8, seed)
    proposed = {v: 1.0 for v in p.names}
    r = repair(p, proposed)
    assert not r["feasible_before"] and r["before"] and r["feasible_after"] and not r["after"] and p.check(r["solution"]).feasible
    options = [(sum(abs(b - 1) for b in bits), -p.objective_value(x)) for bits in itertools.product((0.0, 1.0), repeat=8) if p.check(x := dict(zip(p.names, bits))).feasible]
    distance, value = min(options)
    assert r["distance"] == distance and r["objective_after"] == -value and r["closest_proven"]
    assert set(r["changed"]) == {v for v in p.names if r["solution"][v] == 0}


def test_repair_keeps_decisions_of_people():
    p = knapsack(8, 2)
    r = repair(p, dict.fromkeys(p.names, 1.0), pins={"x0": 1, "x1": 1}, weights={"x2": 50})
    assert r["solution"]["x0"] == r["solution"]["x1"] == r["solution"]["x2"] == 1 and p.check(r["solution"]).feasible
    impossible = repair(p, dict.fromkeys(p.names, 1.0), pins=dict.fromkeys(p.names, 1))
    assert impossible["solution"] is None and impossible["status"] == "infeasible" and "pins" in impossible["reason"]
    assert repair(p, dict.fromkeys(p.names, 0.0), pins={"x0": 2})["solution"] is None
    fine = repair(p, dict.fromkeys(p.names, 0.0))
    assert fine["distance"] == 0 and fine["status"] == "unchanged"
    q = ProblemIR("flow")
    q.add_variable("a", ub=10)
    q.add_variable("b", ub=10, vtype="integer")
    q.set_objective({"a": 1, "b": 1})
    q.add_constraint("need", {"a": 1, "b": 1}, ">=", 7.5)
    r = repair(q, {"a": 2.0, "b": 4.0})
    assert r["distance"] == pytest.approx(1.5) and q.check(r["solution"]).feasible
    for wrong in ({"a": 1.0}, {"a": math.nan, "b": 1.0}):
        with pytest.raises(ValidationError):
            repair(q, wrong)
    with pytest.raises(ValidationError):
        repair(q, {"a": 1.0, "b": 1.0}, pins={"c": 1})


# ------------------------------------------------------------------ previous plans
def assignment(n, seed, change=0.0):
    rng = np.random.default_rng(seed)
    cost = rng.integers(10, 60, (n, n)).astype(float)
    if change:
        more = np.random.default_rng(seed + 999)
        cost += (more.random((n, n)) < change) * more.integers(-9, 30, (n, n))
    p = ProblemIR("assign")
    for i, j in itertools.product(range(n), repeat=2):
        p.add_variable(f"x{i}_{j}", vtype="binary")
    p.set_objective({f"x{i}_{j}": float(max(1, cost[i, j])) for i, j in itertools.product(range(n), repeat=2)})
    for i in range(n):
        p.add_constraint(f"job{i}", {f"x{i}_{j}": 1 for j in range(n)}, "==", 1)
        p.add_constraint(f"crew{i}", {f"x{j}_{i}": 1 for j in range(n)}, "==", 1)
    side = rng.integers(1, 9, (n, n))
    p.add_constraint("hours", {f"x{i}_{j}": float(side[i, j]) for i, j in itertools.product(range(n), repeat=2)}, "<=", float(4 * n))
    return p


def test_improve_never_gets_worse_and_needs_a_valid_start():
    p = assignment(7, 1)
    start = dive(p).x
    assert p.check(start).feasible
    r = improve(p, start, rounds=15, free=0.4, seed=1)
    assert all(b <= a + 1e-9 for a, b in zip(r["history"], r["history"][1:])) and p.check(r["solution"]).feasible and r["objective"] == r["history"][-1]
    assert r == {**improve(p, start, rounds=15, free=0.4, seed=1), "seconds": r["seconds"]}
    assert improve(p, start, rounds=1, free=1.0)["objective"] == solve_highs_model(p).objective  # everything free: the whole problem
    with pytest.raises(ValidationError, match="repair"):
        improve(p, dict.fromkeys(p.names, 0.0))


def test_warm_and_cold_starts_are_compared_with_equal_effort():
    better = []
    for seed in range(4):
        old, new = assignment(8, seed), assignment(8, seed, change=0.1)
        plan = solve_highs_model(old).x
        r = warm_start(new, plan, rounds=4, free=0.2, seed=seed)
        best = solve_highs_model(new).objective
        assert new.check(r["solution"]).feasible and len(r["warm"]["history"]) == len(r["cold"]["history"]) == 5
        assert r["warm"]["objective"] >= best - 1e-9 and r["cold"]["objective"] >= best - 1e-9
        assert r["warm"]["gap_to_relaxation"] >= 0 and {"warm": -1, "equal": 0, "cold": 1}[r["better"]] == np.sign(round(r["warm"]["objective"] - r["cold"]["objective"], 6))
        better.append(r["better"])
    assert set(better) <= {"warm", "cold", "equal"}


def test_a_changed_problem_is_adapted_and_compared_with_a_full_solution():
    old = assignment(8, 3)
    plan = solve_highs_model(old).x
    same = reoptimize(old, plan, old)
    assert same["moved"] == [] and same["touched_variables"] == 0 and same["loss"] == pytest.approx(0)
    new = assignment(8, 3)
    used = next(v for v, a in plan.items() if a == 1)
    new.set_objective({**new.linear, used: new.linear[used] + 100})
    r = reoptimize(old, plan, new, rounds=6)
    assert used in r["moved"] and new.check(r["solution"]).feasible and r["full"]["optimal"] and r["loss"] >= -1e-9 and r["touched_variables"] == 1
    assert r["objective"] < new.objective_value(plan)
    assert r["loss"] == pytest.approx((r["objective"] - r["full"]["objective"]) / r["full"]["objective"])
    tight = assignment(8, 3)
    tight.constraints[-1].rhs -= 6
    r = reoptimize(old, plan, tight, rounds=6)
    assert r["changed_rules"] == ["hours"] and tight.check(r["solution"]).feasible
    tight.constraints[-1].rhs = 0
    with pytest.raises(ValidationError, match="cannot be adapted"):
        reoptimize(old, plan, tight)


# ------------------------------------------------------------------ decomposition
def plants(k, n, seed, share=0.5):
    """k plants, each with its own rule, and one resource that all share."""
    rng = np.random.default_rng(seed)
    p, blocks = ProblemIR("plants", sense="max"), {}
    use, value = rng.integers(2, 12, (k, n)), rng.integers(5, 30, (k, n))
    for b in range(k):
        blocks[f"p{b}"] = [p.add_variable(f"x{b}_{i}", vtype="binary") for i in range(n)]
        w = rng.integers(1, 9, n)
        p.add_constraint(f"own{b}", {f"x{b}_{i}": float(w[i]) for i in range(n)}, "<=", float(w.sum() * 0.7 // 1))
    p.set_objective({f"x{b}_{i}": float(value[b, i]) for b in range(k) for i in range(n)}, constant=3.0)
    p.add_constraint("shared", {f"x{b}_{i}": float(use[b, i]) for b in range(k) for i in range(n)}, "<=", float(int(use.sum() * share)))
    return p, blocks


@pytest.mark.parametrize("seed", range(5))
def test_joined_plan_is_valid_and_the_loss_is_bounded(seed):
    p, blocks = plants(4, 6, seed)
    r = decompose(p, blocks, rounds=40, compare=True)
    assert p.check(r["solution"]).feasible and r["linking_rules"] == 1 and r["whole"]["optimal"]
    best = solve_highs_model(p).objective
    assert r["objective"] <= best + 1e-9 <= r["bound"] + 1e-6  # the bound is on the right side of the true optimum
    assert 0 <= r["loss"] <= r["loss_at_most"] + 1e-9 and r["loss_at_most"] < 0.1
    assert all(b <= a + 1e-9 for a, b in zip(r["history"], r["history"][1:]))
    if r["status"] == "optimal":
        assert r["loss"] == pytest.approx(0, abs=1e-6)


def test_blocks_without_shared_rules_are_solved_exactly_at_once():
    p, blocks = plants(3, 5, 1, share=10)
    del p.constraints[-1]
    r = decompose(p, blocks, compare=True)
    assert r["status"] == "optimal" and r["rounds"] == 1 and r["linking_rules"] == 0 and r["loss"] == pytest.approx(0)


def test_equal_and_at_least_rules_between_blocks():
    p = ProblemIR("pair")
    for v in ("a", "b", "c", "d"):
        p.add_variable(v, ub=6, vtype="integer")
    p.set_objective({"a": 3, "b": 1, "c": 2, "d": 5})
    p.add_constraint("one", {"a": 1, "b": 1}, "<=", 6)
    p.add_constraint("need", {"b": 1, "c": 1}, ">=", 8)
    p.add_constraint("same", {"a": 1, "d": -1}, "==", 0)
    p.add_constraint("some", {"c": 1, "d": 1}, ">=", 3)
    r = decompose(p, {"l": ["a", "b"], "r": ["c", "d"]}, rounds=80, compare=True)
    assert p.check(r["solution"]).feasible and r["bound"] <= r["whole"]["objective"] + 1e-6 and 0 <= r["loss"] <= r["loss_at_most"] + 1e-9


def test_decomposition_refuses_wrong_blocks_and_reports_impossible_problems():
    p, blocks = plants(2, 4, 0)
    for wrong in ({"p0": blocks["p0"]}, {**blocks, "p2": blocks["p0"]}):
        with pytest.raises(ValidationError, match="exactly once"):
            decompose(p, wrong)
    p.add_constraint("never", {"x0_0": 1, "x1_0": 1}, ">=", 3)
    assert decompose(p, blocks)["status"] == "infeasible"
    q, blocks = plants(2, 4, 0)
    q.add_constraint("never", {"x0_0": 1}, ">=", 2)
    r = decompose(q, blocks)
    assert r["status"] == "infeasible" and "p0" in r["reason"]


def test_heuristic_blocks_give_no_bound():
    p, blocks = plants(3, 5, 2)

    def rough(q, *, seconds, seed):
        out = solve_highs_model(q, seconds=seconds)
        return SolveOutcome("rough", "feasible", out.x, out.objective)

    r = decompose(p, blocks, rounds=6, solver=rough, compare=True)
    assert r["bound"] is None and r["loss_at_most"] is None and r["status"] == "feasible" and p.check(r["solution"]).feasible and r["loss"] >= -1e-9


def test_missing_solver_is_named(monkeypatch):
    import sansqrit.decide_a26 as d
    monkeypatch.setattr(d, "module_available", lambda name: False)
    with pytest.raises(SolverUnavailableError, match="ortools"):
        SOLVERS["cpsat"](knapsack(4, 0))
