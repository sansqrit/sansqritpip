"""A planner changes a plan by hand; repair it so that every hard constraint holds again (roadmap GL-020).

    out = repair_plan(problem, proposal, pins={"x3": 1}, weights={"x1": 5})
    out["solution"], out["changes"], out["distance"], out["gap_to_unrestricted"]

First the plan that is closest to the proposal is found (weighted sum of absolute changes), then, among all plans at that
distance, the one with the best objective. Pins are never changed. The result is compared with two baselines: the best plan
without any override, and keeping the proposal as it is. Works for linear problems with binary, integer and real variables.
"""
from __future__ import annotations

import math
from typing import Any, Mapping

from .errors import FeatureNotAvailableError, ResourceLimitExceeded, ValidationError, VerificationError
from .problem.ir import ProblemIR
from .solvers.highs import solve_highs

__all__ = ["repair_plan"]


def _finite(value, what: str) -> float:
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValidationError(f"{what} must be a finite number")
    return float(value)


def repair_plan(problem: ProblemIR, proposal: Mapping[str, float], *, pins: Mapping[str, float] | None = None,
                weights: Mapping[str, float] | None = None, time_limit: float = 30.0, max_variables: int = 2000) -> dict[str, Any]:
    if not isinstance(problem, ProblemIR) or not problem.is_linear():
        raise FeatureNotAvailableError("a linear ProblemIR is needed")
    if problem.n_variables > max_variables:
        raise ResourceLimitExceeded(f"at most {max_variables} variables")
    names = set(problem.names)
    pins, weights = dict(pins or {}), dict(weights or {})
    if set(proposal) != names:
        raise ValidationError("the proposal gives a value for every variable and for nothing else")
    if set(pins) - names or set(weights) - names:
        raise ValidationError("pins and weights name variables of the problem")
    proposal = {k: _finite(v, f"the value of {k}") for k, v in proposal.items()}
    for k, v in pins.items():
        var = problem.variables[k]
        v = pins[k] = _finite(v, f"the pin of {k}")
        if not var.lb <= v <= var.ub or (var.vtype != "continuous" and v != round(v)):
            raise ValidationError(f"the pin of {k} is outside its range")
    if any(_finite(w, "a weight") <= 0 for w in weights.values()) or not time_limit > 0:
        raise ValidationError("weights and the time limit are positive")

    def pinned(p: ProblemIR) -> ProblemIR:
        for n, (k, v) in enumerate(pins.items()):
            p.add_constraint(f"_pin{n}", {k: 1.0}, "==", v)
        return p

    def copy() -> ProblemIR:
        return ProblemIR.from_dict(problem.to_dict())

    near = pinned(copy())
    cost = {}
    for n, k in enumerate(problem.names):  # d >= |x - proposal|
        d = f"_change{n}"
        near.add_variable(d)
        near.add_constraint(f"_up{n}", {k: 1.0, d: -1.0}, "<=", proposal[k])
        near.add_constraint(f"_down{n}", {k: -1.0, d: -1.0}, "<=", -proposal[k])
        cost[d] = weights.get(k, 1.0)
    near.sense = "min"
    near.set_objective(cost)
    before = problem.check(proposal)
    first = solve_highs(near, time_limit=time_limit, mip_rel_gap=0.0)
    if first.status != "optimal":
        return {"status": "no repair" if first.status == "infeasible" else first.status, "solution": None,
                "reason": "the pins and the hard constraints cannot hold together" if first.status == "infeasible" else "the solver stopped"}
    distance = float(first.objective)
    near.add_constraint("_distance", cost, "<=", distance + 1e-7 * max(1.0, distance))
    near.sense = problem.sense
    near.set_objective(dict(problem.linear), constant=problem.constant)
    second = solve_highs(near, time_limit=time_limit, mip_rel_gap=0.0)
    if second.status != "optimal":
        return {"status": second.status, "solution": None, "reason": "the solver stopped while choosing among the closest plans"}
    solution = {k: second.x[k] for k in problem.names}
    after = problem.check(solution)
    if not after.feasible or any(abs(solution[k] - v) > 1e-6 for k, v in pins.items()):
        raise VerificationError("the repaired plan breaks a constraint or a pin")
    free = solve_highs(copy(), time_limit=time_limit, mip_rel_gap=0.0)
    sign = -1 if problem.sense == "max" else 1
    changes = [{"variable": k, "proposed": proposal[k], "repaired": solution[k]} for k in problem.names if abs(solution[k] - proposal[k]) > 1e-6]
    return {"status": "repaired", "solution": solution, "distance": sum(weights.get(c["variable"], 1.0) * abs(c["repaired"] - c["proposed"]) for c in changes),
            "changes": changes, "pinned": pins, "objective": after.objective,
            "proposal": {"feasible": before.feasible, "objective": before.objective, "violations": before.violations},
            "unrestricted_objective": free.objective if free.status == "optimal" else None,
            "gap_to_unrestricted": sign * (after.objective - free.objective) if free.status == "optimal" else None}
