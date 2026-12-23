"""HiGHS LP/MILP adapter through scipy.optimize (register NEW-007, GL-011, FP-17)."""
from __future__ import annotations

import numpy as np

from ..errors import SolverUnavailableError, ValidationError
from ..problem.ir import ProblemIR
from .base import SolveOutcome, require_solver, timed


@timed
def solve_highs(problem: ProblemIR, *, time_limit: float | None = None, mip_rel_gap: float | None = None) -> SolveOutcome:
    """Solve a linear ProblemIR (continuous or mixed-integer) with HiGHS.

    LPs go through ``scipy.optimize.linprog(method='highs')`` so dual values
    (shadow prices: change of the objective per unit of a constraint's right-hand side) are returned in ``duals``; MILPs go through ``scipy.optimize.milp``.
    """
    require_solver("highs")
    if not problem.is_linear():
        raise ValidationError("HiGHS adapter accepts linear objectives only; use solve_qp or a QUBO solver",
                              remediation="Linearise the objective or call sansqrit.solvers.solve_qp.")
    from scipy import optimize
    m = problem.to_matrices()
    names = m["names"]
    if not names:
        return SolveOutcome("highs", "optimal", {}, problem.constant)
    options: dict = {}
    if time_limit:
        options["time_limit"] = float(time_limit)
    if problem.has_integers():
        cons = []
        if m["A_ub"] is not None:
            cons.append(optimize.LinearConstraint(m["A_ub"], -np.inf, m["b_ub"]))
        if m["A_eq"] is not None:
            cons.append(optimize.LinearConstraint(m["A_eq"], m["b_eq"], m["b_eq"]))
        lb = np.array([b[0] for b in m["bounds"]], dtype=float)
        ub = np.array([np.inf if b[1] is None else b[1] for b in m["bounds"]], dtype=float)
        if mip_rel_gap is not None:
            options["mip_rel_gap"] = mip_rel_gap
        res = optimize.milp(m["c"], constraints=cons, integrality=m["integrality"],
                            bounds=optimize.Bounds(lb, ub), options=options)
        status = {0: "optimal", 1: "time_limit", 2: "infeasible", 3: "unbounded"}.get(res.status, "error")
        x = {}
        obj = None
        if res.x is not None:
            xs = np.where(m["integrality"] == 1, np.round(res.x), res.x)
            x = {n: float(v) for n, v in zip(names, xs)}
            obj = problem.objective_value(x)
            if status == "time_limit":
                status = "feasible"
        bound = None
        if getattr(res, "mip_dual_bound", None) is not None and np.isfinite(res.mip_dual_bound):
            bound = float(m["sign"] * res.mip_dual_bound + problem.constant)
        return SolveOutcome("highs", status, x, obj, bound, message=str(res.message),
                            extra={"mip_gap": getattr(res, "mip_gap", None), "node_count": getattr(res, "mip_node_count", None)})
    res = optimize.linprog(m["c"], A_ub=m["A_ub"], b_ub=m["b_ub"], A_eq=m["A_eq"], b_eq=m["b_eq"],
                           bounds=m["bounds"], method="highs", options=options or None)
    status = {0: "optimal", 1: "time_limit", 2: "infeasible", 3: "unbounded"}.get(res.status, "error")
    x, obj, duals = {}, None, {}
    if res.x is not None and res.status == 0:
        x = {n: float(v) for n, v in zip(names, res.x)}
        obj = problem.objective_value(x)
        sign = m["sign"]
        if getattr(res, "ineqlin", None) is not None and m["ub_names"]:
            senses = [c.sense for c in problem.constraints if c.hard and c.sense != "=="]
            for nm, sense, mu in zip(m["ub_names"], senses, res.ineqlin.marginals):
                duals[nm] = float(sign * mu) * (-1.0 if sense == ">=" else 1.0)  # ">=" rows were negated for the solver
        if getattr(res, "eqlin", None) is not None and m["eq_names"]:
            for nm, mu in zip(m["eq_names"], res.eqlin.marginals):
                duals[nm] = float(sign * mu)
    return SolveOutcome("highs", status, x, obj, obj if status == "optimal" else None, duals=duals,
                        message=str(res.message))


@timed
def solve_qp(problem: ProblemIR, *, x0: np.ndarray | None = None, maxiter: int = 500) -> SolveOutcome:
    """Continuous quadratic program with linear constraints via SLSQP (convex QPs reach the optimum)."""
    require_solver("scipy-slsqp")
    if problem.has_integers():
        raise ValidationError("solve_qp handles continuous variables only")
    from scipy import optimize
    names = problem.names
    idx = {n: i for i, n in enumerate(names)}
    n = len(names)
    sign = 1.0 if problem.sense == "min" else -1.0
    c = np.zeros(n)
    for v, coef in problem.linear.items():
        c[idx[v]] = coef
    H = np.zeros((n, n))
    for (a, b), coef in problem.quadratic.items():
        i, j = idx[a], idx[b]
        if i == j:
            H[i, i] += 2 * coef
        else:
            H[i, j] += coef
            H[j, i] += coef

    def f(x):
        return sign * (c @ x + 0.5 * x @ H @ x + problem.constant)

    def g(x):
        return sign * (c + H @ x)

    cons = []
    for con in problem.constraints:
        if not con.hard:
            continue
        a = np.zeros(n)
        for v, coef in con.coeffs.items():
            a[idx[v]] = coef
        if con.sense == "==":
            cons.append({"type": "eq", "fun": (lambda x, a=a, b=con.rhs: a @ x - b), "jac": (lambda x, a=a: a)})
        elif con.sense == "<=":
            cons.append({"type": "ineq", "fun": (lambda x, a=a, b=con.rhs: b - a @ x), "jac": (lambda x, a=a: -a)})
        else:
            cons.append({"type": "ineq", "fun": (lambda x, a=a, b=con.rhs: a @ x - b), "jac": (lambda x, a=a: a)})
    bounds = [(v.lb if np.isfinite(v.lb) else None, v.ub if np.isfinite(v.ub) else None) for v in problem.variables.values()]
    if x0 is None:
        x0 = np.array([max(b[0] or 0.0, min(b[1] if b[1] is not None else 1.0, 1.0 / max(1, n))) for b in bounds])
    res = optimize.minimize(f, x0, jac=g, bounds=bounds, constraints=cons, method="SLSQP",
                            options={"maxiter": maxiter, "ftol": 1e-12})
    x = {nm: float(v) for nm, v in zip(names, res.x)}
    chk = problem.check(x, tol=1e-6)
    status = "optimal" if res.success and chk.feasible else ("feasible" if chk.feasible else "error")
    return SolveOutcome("scipy-slsqp", status, x, problem.objective_value(x), message=str(res.message),
                        extra={"iterations": int(res.nit)})


def highs_available() -> bool:
    try:
        require_solver("highs")
        return True
    except SolverUnavailableError:
        return False
