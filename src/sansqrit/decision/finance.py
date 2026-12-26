"""finance.portfolio_allocation (FP-21; IND-001, V2-140).

Classical by default: a convex mean-variance QP (SLSQP, cross-checked with trust-constr), an exact
cardinality-constrained QP by subset enumeration for small universes, or a mean-absolute-deviation
MILP on HiGHS (cardinality, minimum positions). The QUBO/QAOA path selects K equal-weight assets
and is reported as research next to the exact discrete optimum. Not investment advice.
"""
from __future__ import annotations

import itertools
import math
import time
from typing import Any

import numpy as np

from ..contracts import ExecutionMode, Maturity, ResourceEstimate
from ..errors import InfeasibleProblemError, ResourceLimitExceeded, ValidationError
from ..evidence import Check, verdict
from ..problem.ir import BINARY, ProblemIR
from ..problem.qubo import QUBO
from ..registry import DecisionFunction, register
from ..solvers.base import SOLVERS, SolveOutcome, SolverInfo
from ..solvers.highs import solve_highs, solve_qp
from ._common import assemble, make_plan, manifest, mode_guard, require, spec

SOLVERS.setdefault("scipy-trust-constr", SolverInfo("scipy-trust-constr", "qp", True, ("scipy",), None,
                                                    "trust-region constrained solver (independent QP cross-check)"))
SOLVERS.setdefault("subset-enumeration-qp", SolverInfo("subset-enumeration-qp", "miqp", True, ("scipy",), None,
                                                       "exact cardinality-constrained mean-variance by enumerating supports"))
MAX_SUBSETS = 3000


class PortfolioAllocation(DecisionFunction):
    manifest = manifest(
        "finance.portfolio_allocation", "Portfolio allocation (mean-variance or mean-absolute-deviation)",
        "Choose weights that sum to the budget within per-asset bounds, maximising expected return minus risk_aversion x "
        "risk, or minimising risk subject to a target return. Optional cardinality (max assets held) and minimum position. "
        "Risk models: 'variance' (covariance matrix) or 'mad' (return scenarios, solved as a MILP). Not investment advice.",
        domain="finance",
        inputs=[spec("expected_returns", "list[float]", "per asset (or give returns)", False),
                spec("covariance", "matrix", "per asset (or give returns)", False),
                spec("returns", "matrix (T x n)", "historical or scenario returns", False),
                spec("risk_aversion", "float", "lambda in mu.w - lambda * risk", False, 1.0),
                spec("target_return", "float", "minimise risk subject to this return", False),
                spec("max_assets", "int", "cardinality limit", False), spec("min_weight", "float", "per asset", False, 0.0),
                spec("max_weight", "float", "per asset", False, 1.0), spec("min_position", "float", "if held", False),
                spec("budget", "float", "sum of weights", False, 1.0), spec("risk_model", "str", "variance | mad", False, "variance"),
                spec("risk_free_rate", "float", "for the Sharpe ratio", False, 0.0), spec("assets", "list[str]", "names", False)],
        outputs=["weights", "expected_return", "risk", "volatility"],
        solvers=["scipy-slsqp", "scipy-trust-constr", "subset-enumeration-qp", "highs", "qaoa-statevector"],
        register_ids=["IND-001", "FP-21", "V2-140"],
        keywords=["portfolio", "allocation", "markowitz", "mean variance", "finance", "assets", "investment", "risk", "weights"],
        example='sq.run("finance.portfolio_allocation", expected_returns=[0.1,0.2,0.15], covariance=[[0.1,0,0],[0,0.3,0],[0,0,0.2]], risk_aversion=2)',
        limitations="Cardinality with the variance model is exact only up to 3,000 candidate supports; use risk_model='mad' above that.",
        modes=(ExecutionMode.CLASSICAL, ExecutionMode.SIMULATOR))

    def validate(self, inputs):
        R = inputs.get("returns")
        if R is not None:
            R = np.asarray(R, dtype=float)
            if R.ndim != 2 or R.shape[0] < 2:
                raise ValidationError("returns must be a T x n matrix with T >= 2")
        mu = inputs.get("expected_returns")
        cov = inputs.get("covariance")
        if mu is None:
            if R is None:
                raise ValidationError("give expected_returns and covariance, or a returns matrix", code="SQ-202")
            mu = R.mean(axis=0)
        mu = np.asarray(mu, dtype=float)
        n = len(mu)
        if cov is None:
            if R is None and inputs.get("risk_model", "variance") == "variance":
                raise ValidationError("variance risk model needs a covariance matrix or returns", code="SQ-202")
            cov = np.cov(R, rowvar=False) if R is not None else np.eye(n)
        cov = np.atleast_2d(np.asarray(cov, dtype=float))
        if cov.shape != (n, n):
            raise ValidationError(f"covariance shape {cov.shape} does not match {n} assets")
        if not np.allclose(cov, cov.T, atol=1e-10):
            raise ValidationError("covariance must be symmetric")
        if np.linalg.eigvalsh((cov + cov.T) / 2).min() < -1e-9:
            raise ValidationError("covariance must be positive semidefinite")
        if not np.all(np.isfinite(mu)) or not np.all(np.isfinite(cov)):
            raise ValidationError("expected returns and covariance must be finite")
        lo, hi = float(inputs.get("min_weight", 0.0)), float(inputs.get("max_weight", 1.0))
        budget = float(inputs.get("budget", 1.0))
        if lo > hi or n * hi < budget - 1e-12 or n * lo > budget + 1e-12:
            raise InfeasibleProblemError(f"bounds [{lo}, {hi}] cannot reach the budget {budget} with {n} assets",
                                         details={"conflicts": ["min_weight", "max_weight", "budget"]})
        K = inputs.get("max_assets")
        if K is not None:
            K = int(K)
            if K < 1 or K * hi < budget - 1e-12:
                raise InfeasibleProblemError(f"max_assets={K} with max_weight={hi} cannot reach the budget {budget}")
        model = inputs.get("risk_model", "variance")
        if model not in {"variance", "mad"}:
            raise ValidationError("risk_model must be 'variance' or 'mad'")
        if model == "mad" and R is None:
            raise ValidationError("risk_model='mad' needs a returns (scenario) matrix")
        tgt = inputs.get("target_return")
        if tgt is not None and float(tgt) > mu.max() * budget + 1e-12:
            raise InfeasibleProblemError(f"target_return {tgt} exceeds the best single-asset return {mu.max() * budget:.6g}")
        inputs.update(mu=mu, cov=cov, R=R, n=n, lo=lo, hi=hi, budget=budget, K=K, model=model,
                      lam=float(inputs.get("risk_aversion", 1.0)), tgt=None if tgt is None else float(tgt),
                      minpos=inputs.get("min_position"), rf=float(inputs.get("risk_free_rate", 0.0)),
                      names=list(inputs.get("assets") or [f"asset{i}" for i in range(n)]))
        if len(inputs["names"]) != n:
            raise ValidationError("assets must name every asset")
        return inputs

    def plan(self, inputs, request):
        mode = mode_guard(request, self.manifest)
        n, K, model = inputs["n"], inputs["K"], inputs["model"]
        reasons = [f"{n} assets, risk model {model}"]
        if mode == ExecutionMode.SIMULATOR:
            if n > 16:
                raise ResourceLimitExceeded(f"QAOA asset selection needs {n} qubits (limit 16)",
                                            details={"alternatives": ["mode='classical'"]})
            solver, baseline = "qaoa-statevector", "exact-enumeration"
            reasons.append("simulator mode: QAOA selects K equal-weight assets (research path); exact discrete optimum is the baseline")
        elif model == "mad":
            solver, baseline = "highs", None
            reasons.append("MAD risk is linear: exact MILP on HiGHS")
        elif K is not None or inputs["minpos"]:
            k = K or n
            subsets = sum(math.comb(n, r) for r in range(1, k + 1)) if inputs["minpos"] else math.comb(n, k)
            if subsets > MAX_SUBSETS:
                raise ResourceLimitExceeded(f"exact cardinality-constrained variance model needs {subsets:,} supports (limit {MAX_SUBSETS})",
                                            details={"alternatives": ["risk_model='mad' (MILP)", "drop max_assets"]})
            solver, baseline = "subset-enumeration-qp", None
            reasons.append(f"cardinality: exact enumeration of {subsets} supports")
        else:
            solver, baseline = "scipy-slsqp", "scipy-trust-constr"
            reasons.append("convex QP: SLSQP, cross-checked by trust-constr")
        return make_plan(self.manifest, request, solver=solver, baseline=baseline,
                         resources=ResourceEstimate(variables=n, constraints=n + 2, memory_bytes=8 * n * n,
                                                    qubits=n if mode == ExecutionMode.SIMULATOR else 0,
                                                    representation="QUBO" if mode == ExecutionMode.SIMULATOR else model),
                         reasons=reasons, quantum_path="QAOA equal-weight selection" if (mode == ExecutionMode.SIMULATOR or request.compare_quantum) else None)

    # ------------------------------------------------------------------
    def execute(self, inputs, request, plan):
        if plan.solver == "qaoa-statevector":
            return self._quantum_primary(inputs, request, plan)
        if plan.solver == "highs":
            prim = _mad_milp(inputs, request.time_limit)
        elif plan.solver == "subset-enumeration-qp":
            prim = _subset_qp(inputs)
        else:
            prim = _qp(inputs, "scipy-slsqp")
        if not prim.ok:
            raise InfeasibleProblemError(f"{plan.solver}: {prim.message or prim.status}")
        base = _qp(inputs, "scipy-trust-constr") if plan.baseline_solver == "scipy-trust-constr" else None
        w = np.array(prim.extra["w"])
        checks, kp = verify_portfolio(w, inputs)
        if base is not None and base.ok:
            checks.append(Check("cross-check with trust-constr", abs(base.objective - kp["objective"]) <= 1e-5 * max(1, abs(kp["objective"])),
                                f"{base.objective:.9g} vs {kp['objective']:.9g}"))
        quantum = _quantum_compare(inputs, request) if request.compare_quantum else None
        sense = "min" if inputs["tgt"] is not None else "max"
        sol = {"weights": {nm: round(float(x), 10) for nm, x in zip(inputs["names"], w)},
               "held": [nm for nm, x in zip(inputs["names"], w) if x > 1e-8], **{k: kp[k] for k in ("expected_return", "risk", "volatility")}}
        report = {k: round(v, 8) if isinstance(v, float) else v for k, v in kp.items()}
        report["note"] = "Model output, not investment advice."
        return assemble(self.manifest, plan, outcome=prim, solution=sol, objective=kp["objective"], checks=checks, sense=sense,
                        report=report, baseline=base, quantum=quantum, maturity=Maturity.PRODUCTION.value)

    def _quantum_primary(self, inputs, request, plan):
        q = _quantum_compare(inputs, request, force=True)
        if not q.get("ran") or not q.get("feasible"):
            raise ValidationError(f"quantum path produced no valid selection: {q.get('verdict') or q.get('skipped')}")
        w = np.array([inputs["budget"] / q["k"] if nm in q["selected"] else 0.0 for nm in inputs["names"]])
        checks, kp = verify_portfolio(w, {**inputs, "lo": 0.0})
        prim = SolveOutcome("qaoa-statevector", "feasible", objective=q["objective"], runtime=q["runtime_seconds"])
        base = SolveOutcome("exact-enumeration", "optimal", objective=q["exact_objective"])
        sol = {"weights": {nm: float(x) for nm, x in zip(inputs["names"], w)}, "held": q["selected"],
               "expected_return": kp["expected_return"], "risk": kp["risk"], "volatility": kp["volatility"]}
        return assemble(self.manifest, plan, outcome=prim, solution=sol, objective=q["objective"], checks=checks,
                        sense="max", report={"selection_objective": q["objective"], "exact_selection_objective": q["exact_objective"],
                                             "note": "Research path: equal-weight K-asset selection only."},
                        baseline=base, quantum=q, executed_mode=ExecutionMode.SIMULATOR, maturity=Maturity.EDUCATIONAL.value)


def _qp(inputs, which: str) -> SolveOutcome:
    t0 = time.perf_counter()
    mu, cov, lo, hi, budget, lam, tgt, n = (inputs[k] for k in ("mu", "cov", "lo", "hi", "budget", "lam", "tgt", "n"))
    if which == "scipy-slsqp":
        p = ProblemIR("portfolio", sense="min" if tgt is not None else "max")
        names = [f"w{i}" for i in range(n)]
        for nm in names:
            p.add_variable(nm, lb=lo, ub=hi)
        quad = {(names[i], names[j]): (cov[i, j] if i == j else 2 * cov[i, j]) for i in range(n) for j in range(i, n) if cov[i, j]}
        if tgt is None:
            p.set_objective({nm: mu[i] for i, nm in enumerate(names)}, {k: -lam * v for k, v in quad.items()})
        else:
            p.set_objective({}, quad)
            p.add_constraint("target", {nm: mu[i] for i, nm in enumerate(names)}, ">=", tgt)
        p.add_constraint("budget", {nm: 1.0 for nm in names}, "==", budget)
        o = solve_qp(p, x0=np.full(n, budget / n).clip(lo, hi))
        w = [o.x[nm] for nm in names]
        return SolveOutcome("scipy-slsqp", o.status, objective=_obj(np.array(w), inputs), runtime=time.perf_counter() - t0,
                            message=o.message, extra={"w": w})
    from scipy import optimize
    sign = 1.0 if tgt is not None else -1.0
    f = (lambda w: w @ cov @ w) if tgt is not None else (lambda w: -(mu @ w - lam * w @ cov @ w))
    g = (lambda w: 2 * cov @ w) if tgt is not None else (lambda w: -(mu - 2 * lam * cov @ w))
    cons = [optimize.LinearConstraint(np.ones((1, n)), budget, budget)]
    if tgt is not None:
        cons.append(optimize.LinearConstraint(mu.reshape(1, -1), tgt, np.inf))
    res = optimize.minimize(f, np.full(n, budget / n).clip(lo, hi), jac=g, method="trust-constr", constraints=cons,
                            bounds=optimize.Bounds(np.full(n, lo), np.full(n, hi)), options={"gtol": 1e-10, "xtol": 1e-12, "maxiter": 3000})
    w = np.clip(res.x, lo, hi)
    return SolveOutcome("scipy-trust-constr", "optimal" if res.success else "feasible", objective=_obj(w, inputs),
                        runtime=time.perf_counter() - t0, extra={"w": w.tolist()})


def _obj(w: np.ndarray, inputs) -> float:
    if inputs["tgt"] is not None:
        return float(_risk(w, inputs))
    return float(inputs["mu"] @ w - inputs["lam"] * _risk(w, inputs))


def _risk(w: np.ndarray, inputs) -> float:
    if inputs["model"] == "mad":
        R = inputs["R"]
        return float(np.mean(np.abs((R - R.mean(axis=0)) @ w)))
    return float(w @ inputs["cov"] @ w)


def _subset_qp(inputs) -> SolveOutcome:
    t0 = time.perf_counter()
    n, K, minpos = inputs["n"], inputs["K"] or inputs["n"], inputs["minpos"]
    best = None
    sizes = range(1, K + 1) if minpos else [K]
    for k in sizes:
        for S in itertools.combinations(range(n), k):
            sub = {**inputs, "mu": inputs["mu"][list(S)], "cov": inputs["cov"][np.ix_(S, S)], "n": k,
                   "lo": max(inputs["lo"], float(minpos or 0.0)), "hi": inputs["hi"]}
            if sub["lo"] * k > sub["budget"] + 1e-12 or sub["hi"] * k < sub["budget"] - 1e-12:
                continue
            if sub["tgt"] is not None and sub["mu"].max() * sub["budget"] < sub["tgt"] - 1e-12:
                continue
            o = _qp(sub, "scipy-slsqp")
            if not o.ok:
                continue
            w = np.zeros(n)
            w[list(S)] = o.extra["w"]
            val = _obj(w, inputs)
            better = best is None or ((val < best[0] - 1e-12) if inputs["tgt"] is not None else (val > best[0] + 1e-12))
            if better:
                best = (val, w)
    if best is None:
        return SolveOutcome("subset-enumeration-qp", "infeasible", message="no support satisfies the constraints")
    return SolveOutcome("subset-enumeration-qp", "optimal", objective=best[0], runtime=time.perf_counter() - t0,
                        extra={"w": best[1].tolist()})


def _mad_milp(inputs, time_limit) -> SolveOutcome:
    t0 = time.perf_counter()
    R, mu, n, lo, hi, budget, lam, tgt, K, minpos = (inputs[k] for k in ("R", "mu", "n", "lo", "hi", "budget", "lam", "tgt", "K", "minpos"))
    T = R.shape[0]
    D = R - R.mean(axis=0)
    p = ProblemIR("mad", sense="min" if tgt is not None else "max")
    w = [p.add_variable(f"w{i}", lb=0.0 if (K or minpos) else lo, ub=hi) for i in range(n)]
    d = [p.add_variable(f"d{t}", lb=0.0) for t in range(T)]
    binary = bool(K or minpos or lo > 0 and (K or minpos))
    if K or minpos:
        z = [p.add_variable(f"z{i}", vtype=BINARY) for i in range(n)]
        for i in range(n):
            p.add_constraint(f"ub{i}", {w[i]: 1, z[i]: -hi}, "<=", 0)
            floor = max(lo, float(minpos or 0.0))
            if floor > 0:
                p.add_constraint(f"lb{i}", {w[i]: 1, z[i]: -floor}, ">=", 0)
        if K:
            p.add_constraint("card", {zi: 1 for zi in z}, "<=", K)
    for t in range(T):
        row = {w[i]: D[t, i] for i in range(n) if D[t, i]}
        p.add_constraint(f"dp{t}", {d[t]: 1, **{k: -v for k, v in row.items()}}, ">=", 0)
        p.add_constraint(f"dn{t}", {d[t]: 1, **row}, ">=", 0)
    p.add_constraint("budget", {wi: 1 for wi in w}, "==", budget)
    if tgt is None:
        p.set_objective({**{w[i]: mu[i] for i in range(n)}, **{dt: -lam / T for dt in d}})
    else:
        p.add_constraint("target", {w[i]: mu[i] for i in range(n)}, ">=", tgt)
        p.set_objective({dt: 1.0 / T for dt in d})
    o = solve_highs(p, time_limit=time_limit)
    if not o.ok:
        return SolveOutcome("highs", o.status, message=o.message)
    wv = [o.x[wi] for wi in w]
    return SolveOutcome("highs", o.status, objective=_obj(np.array(wv), inputs), bound=o.bound, runtime=time.perf_counter() - t0,
                        extra={"w": wv, "binary": binary})


def verify_portfolio(w: np.ndarray, inputs) -> tuple[list[Check], dict[str, Any]]:
    tol = 1e-6
    lo = 0.0 if (inputs["K"] or inputs["minpos"]) else inputs["lo"]
    checks = [Check("budget", abs(w.sum() - inputs["budget"]) <= tol, f"sum of weights {w.sum():.9g}"),
              Check("weight bounds", bool(np.all(w >= lo - tol) and np.all(w <= inputs["hi"] + tol)),
                    f"min {w.min():.6g}, max {w.max():.6g}")]
    held = int(np.sum(w > 1e-7))
    if inputs["K"]:
        checks.append(Check("cardinality", held <= inputs["K"], f"{held} assets held (limit {inputs['K']})"))
    if inputs["minpos"]:
        small = [i for i in range(len(w)) if 1e-7 < w[i] < float(inputs["minpos"]) - tol]
        checks.append(Check("minimum position", not small, f"below minimum: {small}" if small else "ok"))
    ret = float(inputs["mu"] @ w)
    if inputs["tgt"] is not None:
        checks.append(Check("target return", ret >= inputs["tgt"] - tol, f"{ret:.9g} >= {inputs['tgt']}"))
    var = float(w @ inputs["cov"] @ w)
    vol = math.sqrt(max(var, 0.0))
    risk = _risk(w, inputs)
    kp = {"expected_return": ret, "risk": risk, "variance": var, "volatility": vol, "assets_held": held,
          "objective": _obj(w, inputs), "sharpe": (ret - inputs["rf"]) / vol if vol > 0 else None}
    return checks, kp


def _quantum_compare(inputs, request, force: bool = False) -> dict[str, Any]:
    from ..solvers.qubo_solvers import solve_qubo_exact, solve_qubo_qaoa
    n = inputs["n"]
    K = inputs["K"] or max(1, min(n - 1, round(n / 2)))
    if n > 16:
        return {"method": "qaoa-statevector", "ran": False, "skipped": f"{n} qubits exceeds the 16-qubit simulator path"}
    mu, cov, lam, B = inputs["mu"], inputs["cov"], inputs["lam"], inputs["budget"]
    s = B / K
    # maximise s*mu.x - lam*s^2 x'Cx subject to sum x = K  ->  minimise the negative with a penalty
    A = 1.0 + float(np.abs(s * mu).sum() + lam * s * s * np.abs(cov).sum())
    Q = np.zeros((n, n))
    for i in range(n):
        Q[i, i] += -s * mu[i] + lam * s * s * cov[i, i] + A * (1 - 2 * K)
        for j in range(i + 1, n):
            Q[i, j] += 2 * lam * s * s * cov[i, j] + 2 * A
    q = QUBO(Q, A * K * K)
    ex = solve_qubo_exact(q)
    qo = solve_qubo_qaoa(q, p=2, seed=request.seed or 0)

    def score(bits):
        x = np.array(bits, dtype=float)
        return float(s * mu @ x - lam * s * s * x @ cov @ x)
    eb = [int(round(ex.x[nm])) for nm in q.names]
    qb = [int(round(qo.x[nm])) for nm in q.names]
    feasible = sum(qb) == K
    out = {"method": "qaoa-statevector", "ran": True, "qubits": n, "k": K, "execution_mode": "simulator",
           "feasible": feasible, "exact_objective": score(eb), "runtime_seconds": qo.runtime,
           "exact_selected": [nm for nm, b in zip(inputs["names"], eb) if b]}
    if feasible:
        out["objective"] = score(qb)
        out["selected"] = [nm for nm, b in zip(inputs["names"], qb) if b]
        out["verdict"] = verdict("qaoa-statevector", out["objective"], "exact enumeration", out["exact_objective"], "max",
                                 primary_is_quantum=True)
    else:
        out["verdict"] = (f"The quantum path did not help on this instance: the best QAOA sample holds {sum(qb)} assets, "
                          f"not {K}, and was rejected by the verifier.")
    return out


register(PortfolioAllocation(), aliases=("finance.portfolio", "finance.portfolio_optimization"))
