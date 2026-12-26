"""Proofs that a linear or integer program has no solution, or no solution better than a bound (roadmap GL-015).

    proof = prove_infeasible(problem)            # status "infeasible", "feasible" or "unknown"
    check_proof(problem, proof)                  # exact arithmetic; raises VerificationError if anything is wrong
    bound = prove_bound(problem)                 # no feasible point is better than bound["bound"]
    objective_gap(problem, plan, baseline=other) # how far a plan can be from the optimum, and from a baseline

The idea: for any multipliers y (not negative on "<=" rows) every feasible x obeys y.Ax <= y.b. If the smallest value of the
left side over the box of the variables is larger than the right side, the box holds no feasible point. The solver (HiGHS) only
suggests y; the check is done with fractions, so no rounding can make a wrong proof pass. Integer variables are split into two
boxes until each box is proved. Every number of the problem is taken as the exact binary value of its float.
"""
from __future__ import annotations

import hashlib
import math
from fractions import Fraction
from typing import Any, Mapping

import numpy as np
from scipy.optimize import linprog

from .errors import FeatureNotAvailableError, ResourceLimitExceeded, ValidationError, VerificationError
from .problem.ir import ProblemIR

__all__ = ["check_proof", "objective_gap", "prove_bound", "prove_infeasible"]


class _Model:
    def __init__(self, problem: ProblemIR, max_variables: int = 2000):
        if not isinstance(problem, ProblemIR) or not problem.is_linear():
            raise FeatureNotAvailableError("a linear ProblemIR is needed")
        if not 1 <= problem.n_variables <= max_variables or len(problem.constraints) > 4 * max_variables:
            raise ResourceLimitExceeded(f"at most {max_variables} variables and {4 * max_variables} constraints")
        self.names = list(problem.names)
        index = {n: k for k, n in enumerate(self.names)}
        self.sign = -1 if problem.sense == "max" else 1
        self.cost = [Fraction(0)] * len(self.names)
        for name, value in problem.linear.items():
            self.cost[index[name]] = self.sign * _exact(value)
        self.constant = _exact(problem.constant)
        self.rows: list[tuple[dict[int, Fraction], Fraction]] = []  # every row means a.x <= b
        for c in problem.constraints:
            if not c.hard:
                continue
            row = {index[n]: _exact(v) for n, v in c.coeffs.items() if v}
            if c.sense in ("<=", "=="):
                self.rows.append((row, _exact(c.rhs)))
            if c.sense in (">=", "=="):
                self.rows.append(({k: -v for k, v in row.items()}, -_exact(c.rhs)))
        self.integer = [problem.variables[n].vtype != "continuous" for n in self.names]
        self.lower = [_bound(problem.variables[n].lb) for n in self.names]
        self.upper = [_bound(problem.variables[n].ub) for n in self.names]
        for k, whole in enumerate(self.integer):
            if whole:
                self.lower[k] = None if self.lower[k] is None else Fraction(math.ceil(self.lower[k]))
                self.upper[k] = None if self.upper[k] is None else Fraction(math.floor(self.upper[k]))
        text = repr((self.names, self.sign, self.cost, self.constant, self.rows, self.integer, self.lower, self.upper))
        self.digest = hashlib.sha256(text.encode()).hexdigest()

    def matrix(self):
        a = np.zeros((len(self.rows), len(self.names)))
        for i, (row, _) in enumerate(self.rows):
            for k, v in row.items():
                a[i, k] = float(v)
        return a, np.array([float(b) for _, b in self.rows])


def _exact(value: float) -> Fraction:
    if not math.isfinite(value):
        raise ValidationError("the problem holds a number that is not finite")
    return Fraction(float(value))


def _bound(value: float) -> Fraction | None:
    return Fraction(float(value)) if math.isfinite(value) else None


def _smallest(model: _Model, weights: list[Fraction], lower, upper, with_cost: bool) -> Fraction | None:
    """min over the box of (cost + A'y).x, minus y.b; ``None`` when it is not bounded below."""
    direction = list(model.cost) if with_cost else [Fraction(0)] * len(model.names)
    total = Fraction(0)
    for y, (row, b) in zip(weights, model.rows):
        if y:
            total -= y * b
            for k, v in row.items():
                direction[k] += y * v
    for k, d in enumerate(direction):
        if d:
            edge = lower[k] if d > 0 else upper[k]
            if edge is None:
                return None
            total += d * edge
    return total


def _empty(lower, upper) -> bool:
    return any(a is not None and b is not None and a > b for a, b in zip(lower, upper))


def _multipliers(model: _Model, values, denominator: int) -> list[Fraction]:
    out = []
    for v in values:
        out.append(Fraction(float(v)).limit_denominator(denominator) if v > 1e-12 else Fraction(0))
    return out


def _relax(model: _Model, lower, upper, with_cost: bool):
    """Ask HiGHS for a point and multipliers of the relaxation on this box. Without cost: the least total violation."""
    a, b = model.matrix()
    m, n = a.shape
    bounds = [(None if lo is None else float(lo), None if hi is None else float(hi)) for lo, hi in zip(lower, upper)]
    if with_cost:
        r = linprog([float(c) for c in model.cost], A_ub=a if m else None, b_ub=b if m else None, bounds=bounds, method="highs")
    else:
        if not m:
            return None, []
        r = linprog(np.r_[np.zeros(n), np.ones(m)], A_ub=np.hstack([a, -np.eye(m)]), b_ub=b, bounds=bounds + [(0, None)] * m, method="highs")
    if not r.success:
        return None, None
    return r.x[:n], (-np.asarray(r.ineqlin.marginals) if m else [])


def _prove(model: _Model, lower, upper, with_cost: bool, target: Fraction | None, budget: list[int]):
    """A tree whose leaves prove their boxes. ``with_cost``: every leaf proves cost.x >= its value."""
    if budget[0] <= 0:
        return {"open": True}
    budget[0] -= 1
    if _empty(lower, upper):
        return {"empty": True}
    point, raw = _relax(model, lower, upper, False)
    if raw is not None:  # first try to prove that the box holds nothing
        for denominator in (10**3, 10**9, 10**15):
            y = _multipliers(model, raw, denominator)
            value = _smallest(model, y, lower, upper, False)
            if value is not None and value > 0:
                return {"infeasible": [[i, str(w)] for i, w in enumerate(y) if w]}
    best = None
    if with_cost:
        cost_point, raw_cost = _relax(model, lower, upper, True)
        if raw_cost is not None:
            point = cost_point
            for denominator in (10**3, 10**9, 10**15):
                y = _multipliers(model, raw_cost, denominator)
                value = _smallest(model, y, lower, upper, True)
                if value is not None and (best is None or value > best[0]):
                    best = (value, y)
            if best and (target is None or best[0] >= target):
                fractional = point is not None and any(w and abs(x - round(x)) > 1e-6 for w, x in zip(model.integer, point))
                if target is not None or not fractional:
                    return _leaf(best)
    choice = None
    if point is not None:
        distance = 1e-6
        for k, (whole, x) in enumerate(zip(model.integer, point)):
            if whole and abs(x - round(x)) > distance:
                choice, distance = k, abs(x - round(x))
    if choice is None:  # an integral point, or no point: split a wide integer range, else give up on this box
        if not with_cost:
            return {"open": True, "point": None if point is None else [float(x) for x in point]}
        return _leaf(best) if best else {"open": True}
    cut = Fraction(math.floor(point[choice]))
    low_upper, high_lower = list(upper), list(lower)
    low_upper[choice], high_lower[choice] = cut, cut + 1
    return {"split": choice, "at": str(cut), "low": _prove(model, lower, low_upper, with_cost, target, budget),
            "high": _prove(model, high_lower, upper, with_cost, target, budget)}


def _leaf(best):
    return {"at_least": str(best[0]), "weights": [[i, str(w)] for i, w in enumerate(best[1]) if w]}


def _walk(model: _Model, node, lower, upper, with_cost: bool, depth: int = 0) -> Fraction | None:
    """Check a tree exactly. Returns the least proved value over its leaves (``None`` = no feasible point anywhere)."""
    if not isinstance(node, Mapping) or depth > 2000:
        raise VerificationError("the proof is damaged")
    if node.get("empty"):
        if not _empty(lower, upper):
            raise VerificationError("a box is called empty and is not")
        return None
    if "split" in node:
        k = node["split"]
        if type(k) is not int or not 0 <= k < len(model.names) or not model.integer[k]:
            raise VerificationError("a box is split on a variable that is not an integer")
        cut = Fraction(node["at"])
        if cut.denominator != 1:
            raise VerificationError("a box must be split at a whole number")
        low_upper, high_lower = list(upper), list(lower)
        low_upper[k] = cut if upper[k] is None else min(cut, upper[k])
        high_lower[k] = cut + 1 if lower[k] is None else max(cut + 1, lower[k])
        values = [_walk(model, node["low"], lower, low_upper, with_cost, depth + 1), _walk(model, node["high"], high_lower, upper, with_cost, depth + 1)]
        found = [v for v in values if v is not None]
        return min(found) if found else None
    weights = [Fraction(0)] * len(model.rows)
    for i, w in node.get("infeasible", node.get("weights", [])):
        if type(i) is not int or not 0 <= i < len(model.rows) or Fraction(w) < 0:
            raise VerificationError("a multiplier is negative or belongs to no row")
        weights[i] = Fraction(w)
    if "infeasible" in node:
        value = _smallest(model, weights, lower, upper, False)
        if value is None or value <= 0:
            raise VerificationError("these multipliers do not prove that the box is empty")
        return None
    if with_cost and "at_least" in node:
        value = _smallest(model, weights, lower, upper, True)
        if value is None or value < Fraction(node["at_least"]):
            raise VerificationError("these multipliers do not prove the bound of the box")
        return Fraction(node["at_least"])
    raise VerificationError("a box of the proof is open")


def _open(node) -> bool:
    return bool(node.get("open")) or ("split" in node and (_open(node["low"]) or _open(node["high"])))


def _nodes(max_nodes) -> list[int]:
    if type(max_nodes) is not int or not 1 <= max_nodes <= 100_000:
        raise ValidationError("max_nodes lies between 1 and 100,000")
    return [max_nodes]


def prove_infeasible(problem: ProblemIR, *, max_nodes: int = 500) -> dict[str, Any]:
    """``"infeasible"`` with a proof; ``"feasible"`` with a point that satisfies every hard constraint; else ``"unknown"``."""
    model = _Model(problem)
    check = problem.to_dict()
    tree = _prove(model, model.lower, model.upper, False, None, _nodes(max_nodes))
    if not _open(tree):
        proof = {"status": "infeasible", "problem": model.digest, "tree": tree}
        check_proof(ProblemIR.from_dict(check), proof)
        return proof
    point = _feasible_point(problem)
    if point is not None:
        return {"status": "feasible", "point": point}
    return {"status": "unknown", "reason": "the node limit was reached, a variable has no bound, or the problem is feasible only within rounding"}


def _feasible_point(problem: ProblemIR) -> dict[str, float] | None:
    from .solvers.highs import solve_highs
    r = solve_highs(problem, time_limit=30)
    return r.x if r.status in ("optimal", "feasible", "time_limit") and r.x and problem.check(r.x).feasible else None


def prove_bound(problem: ProblemIR, *, target: float | None = None, max_nodes: int = 500) -> dict[str, Any]:
    """A proven limit for the objective: a lower limit when minimizing, an upper one when maximizing.

    ``target`` stops the splitting of a box as soon as it is proved not to be better than the target."""
    model = _Model(problem)
    if target is None:  # the best plan the solver knows prunes the tree; the proof does not depend on it being right
        known = _feasible_point(problem)
        if known is not None:
            value = problem.objective_value(known)
            target = value - model.sign * 1e-9 * max(1.0, abs(value))
    wanted = None if target is None else model.sign * (_exact(target) - model.constant)
    tree = _prove(model, model.lower, model.upper, True, wanted, _nodes(max_nodes))
    proof: dict[str, Any] = {"status": "unknown", "problem": model.digest, "tree": tree}
    if _open(tree):
        return {**proof, "reason": "a box could not be proved: a variable without bound, or the node limit"}
    value = _walk(model, tree, model.lower, model.upper, True)
    if value is None:
        return {**proof, "status": "infeasible"}
    exact = model.sign * value + model.constant
    bound = float(exact)
    if model.sign * (Fraction(bound) - exact) > 0:  # round the float to the safe side
        bound = math.nextafter(bound, -model.sign * math.inf)
    return {**proof, "status": "bounded", "bound": bound, "exact_bound": str(exact)}


def check_proof(problem: ProblemIR, proof: Mapping[str, Any]) -> bool:
    """Verify a proof of ``prove_infeasible`` or ``prove_bound`` with fractions, without any solver."""
    model = _Model(problem)
    if not isinstance(proof, Mapping) or proof.get("status") not in ("infeasible", "bounded") or "tree" not in proof:
        raise ValidationError("this is not a proof")
    if proof.get("problem") != model.digest:
        raise VerificationError("the proof is for another problem")
    try:
        value = _walk(model, proof["tree"], model.lower, model.upper, "exact_bound" in proof)
        if proof["status"] == "infeasible":
            if value is not None:
                raise VerificationError("the proof does not show that no point exists")
        elif value is None or model.sign * value + model.constant != Fraction(proof["exact_bound"]):
            raise VerificationError("the stated bound is not the proved one")
        elif model.sign * (Fraction(proof["bound"]) - Fraction(proof["exact_bound"])) > 0:
            raise VerificationError("the rounded bound claims more than the proof")
    except (KeyError, TypeError, ValueError, ZeroDivisionError) as e:
        raise VerificationError(f"the proof is damaged: {e}") from e
    return True


def objective_gap(problem: ProblemIR, plan: Mapping[str, float], *, baseline: Mapping[str, float] | None = None, max_nodes: int = 500) -> dict[str, Any]:
    """Feasibility of the plan, its proven largest distance from the optimum and its difference to a baseline plan."""
    report = problem.check(plan)
    proof = prove_bound(problem, max_nodes=max_nodes)
    sign = -1 if problem.sense == "max" else 1
    out: dict[str, Any] = {"feasible": report.feasible, "objective": report.objective, "violations": report.violations,
                           "bound": proof.get("bound"), "gap": None, "relative_gap": None, "proof": proof}
    if report.feasible and proof["status"] == "bounded":
        out["gap"] = max(0.0, sign * (report.objective - proof["bound"]))
        out["relative_gap"] = out["gap"] / max(1e-12, abs(report.objective))
    if baseline is not None:
        other = problem.check(baseline)
        out["baseline"] = {"feasible": other.feasible, "objective": other.objective,
                           "improvement": sign * (other.objective - report.objective) if other.feasible and report.feasible else None}
    return out
