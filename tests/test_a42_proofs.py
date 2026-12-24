"""GL-015 and GL-020: exact proofs and repaired overrides, compared with brute force."""
import copy
import itertools
import json
import random

import pytest

from sansqrit.errors import FeatureNotAvailableError, ResourceLimitExceeded, ValidationError, VerificationError
from sansqrit.override_a42 import repair_plan
from sansqrit.problem.ir import ProblemIR
from sansqrit.proofs_a42 import check_proof, objective_gap, prove_bound, prove_infeasible


def binary(seed, n=6, rows=4):
    r = random.Random(seed)
    p = ProblemIR("p", sense=r.choice(["min", "max"]))
    for i in range(n):
        p.add_variable(f"x{i}", vtype="binary")
    p.set_objective({f"x{i}": r.randint(-9, 9) for i in range(n)}, constant=r.randint(-3, 3))
    for k in range(rows):
        p.add_constraint(f"c{k}", {f"x{i}": r.randint(-5, 6) for i in range(n)}, r.choice(["<=", ">=", "<=", "=="]), r.randint(-3, 8))
    return p


def brute(p):
    points = [dict(zip(p.names, v)) for v in itertools.product((0, 1), repeat=p.n_variables)]
    return [(p.check(x).objective, x) for x in points if p.check(x).feasible]


@pytest.mark.parametrize("seed", range(30))
def test_proofs_agree_with_trying_every_point(seed):
    p = binary(seed)
    found = brute(p)
    out = prove_infeasible(p)
    assert out["status"] == ("feasible" if found else "infeasible")
    bound = prove_bound(p)
    if not found:
        assert bound["status"] == "infeasible" and check_proof(p, json.loads(json.dumps(out)))
        return
    best = (max if p.sense == "max" else min)(v for v, _ in found)
    assert bound["status"] == "bounded" and check_proof(p, json.loads(json.dumps(bound)))
    assert bound["bound"] == pytest.approx(best, abs=1e-6)
    assert bound["bound"] >= best - 1e-9 if p.sense == "max" else bound["bound"] <= best + 1e-9


def test_fractional_data_and_real_variables():
    p = ProblemIR("lp")
    p.add_variable("a", ub=10)
    p.add_variable("b", ub=10)
    p.add_constraint("sum", {"a": 0.1, "b": 0.3}, ">=", 0.7)
    p.add_constraint("cap", {"a": 1, "b": 1}, "<=", 2)
    out = prove_infeasible(p)
    assert out["status"] == "infeasible" and check_proof(p, out)


def test_changed_proofs_are_refused():
    p = binary(1)
    p.add_constraint("none", {"x0": 1}, ">=", 2)
    good = prove_infeasible(p)
    assert check_proof(p, good)
    for tree in ({"infeasible": []}, {"empty": True}, {"open": True}, {"infeasible": [[0, "-1"]]}, {"infeasible": [[99, "1"]]}, {"split": 0, "at": "1/2"}):
        with pytest.raises(VerificationError):
            check_proof(p, {**good, "tree": tree})
    other = binary(2)
    with pytest.raises(VerificationError):
        check_proof(other, good)
    q = next(binary(s) for s in range(9) if brute(binary(s)))
    bound = prove_bound(q)
    assert bound["status"] == "bounded"
    wrong = copy.deepcopy(bound)
    wrong["exact_bound"] = "1000000"
    with pytest.raises(VerificationError):
        check_proof(q, wrong)


def test_no_claim_without_a_proof():
    p = ProblemIR("free")
    p.add_variable("a", lb=-float("inf"))
    p.set_objective({"a": 1})
    assert prove_bound(p)["status"] == "unknown"
    q = binary(5, n=8, rows=3)
    assert prove_bound(q, max_nodes=1)["status"] in ("unknown", "bounded")
    for bad in (0, -1, 10**6, 1.5):
        with pytest.raises(ValidationError):
            prove_bound(q, max_nodes=bad)
    with pytest.raises(ResourceLimitExceeded):
        prove_bound(ProblemIR("empty"))
    quad = ProblemIR("q")
    quad.add_variable("a", vtype="binary")
    quad.set_objective({}, {("a", "a"): 1})
    with pytest.raises(FeatureNotAvailableError):
        prove_infeasible(quad)
    with pytest.raises(ValidationError):
        check_proof(q, {})


@pytest.mark.parametrize("seed", range(20))
def test_gap_of_a_plan_against_the_optimum_and_a_baseline(seed):
    p = binary(seed, rows=2)
    found = brute(p)
    if not found:
        pytest.skip("no plan exists for this seed")
    plan, baseline = found[0][1], found[-1][1]
    out = objective_gap(p, plan, baseline=baseline)
    sign = -1 if p.sense == "max" else 1
    true_gap = sign * found[0][0] - min(sign * v for v, _ in found)
    assert out["feasible"] and out["gap"] == pytest.approx(true_gap, abs=1e-6)
    assert out["baseline"]["improvement"] == pytest.approx(sign * (found[-1][0] - found[0][0]))


@pytest.mark.parametrize("seed", range(25))
def test_repair_is_the_closest_plan_and_then_the_best(seed):
    p = binary(seed, rows=3)
    r = random.Random(seed + 100)
    proposal = {n: r.randint(0, 1) for n in p.names}
    pins = {"x0": proposal["x0"]}
    found = [(v, x) for v, x in brute(p) if x["x0"] == pins["x0"]]
    out = repair_plan(p, proposal, pins=pins)
    if not found:
        assert out["status"] == "no repair" and out["solution"] is None
        return
    distance = lambda x: sum(abs(x[n] - proposal[n]) for n in p.names)
    closest = min(distance(x) for _, x in found)
    best = (max if p.sense == "max" else min)(v for v, x in found if distance(x) == closest)
    assert out["status"] == "repaired" and out["distance"] == pytest.approx(closest) and out["objective"] == pytest.approx(best)
    assert out["solution"]["x0"] == pins["x0"] and out["gap_to_unrestricted"] >= -1e-6 and len(out["changes"]) == closest


def test_repair_of_mixed_plans_with_weights():
    p = ProblemIR("mix")
    p.add_variable("make", ub=100, vtype="integer")
    p.add_variable("buy", ub=100)
    p.set_objective({"make": 2, "buy": 3})
    p.add_constraint("demand", {"make": 1, "buy": 1}, ">=", 50)
    out = repair_plan(p, {"make": 10, "buy": 10}, weights={"make": 10})
    assert out["solution"] == pytest.approx({"make": 10, "buy": 40}) and out["distance"] == pytest.approx(30)
    assert out["proposal"]["feasible"] is False and out["unrestricted_objective"] == pytest.approx(100)


def test_repair_refuses_wrong_inputs():
    p = binary(0)
    good = {n: 0 for n in p.names}
    for proposal, options in (({}, {}), ({**good, "z": 1}, {}), ({**good, "x0": float("nan")}, {}), (good, {"pins": {"z": 1}}),
                              (good, {"pins": {"x0": 2}}), (good, {"pins": {"x0": 0.5}}), (good, {"weights": {"x0": 0}}), (good, {"time_limit": 0})):
        with pytest.raises(ValidationError):
            repair_plan(p, proposal, **options)
    with pytest.raises(ResourceLimitExceeded):
        repair_plan(p, good, max_variables=2)
