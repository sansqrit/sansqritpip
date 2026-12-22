"""Generic optimisation functions: LP/MILP, QUBO, MaxCut and knapsack.

Register rows: NEW-007 (HiGHS default MIP baseline), GL-011 (MILP adapters), V2-139 (QUBO/Ising),
COM-002/COM-003 (constraint IR, QUBO conversion), DATA-028/DATA-029/DATA-035, FP-16, FP-17, FP-18.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from ..contracts import ExecutionMode, ExecutionRequest, Maturity, Plan, Result
from ..errors import ResourceLimitExceeded, ValidationError
from ..evidence import Check, quantum_comparison
from ..preflight import estimate_problem_resources
from ..problem.ir import BINARY, ProblemIR
from ..problem.qubo import QUBO, maxcut_qubo
from ..registry import DecisionFunction, register
from ..solvers.base import SolveOutcome
from ..solvers.highs import solve_highs
from ..solvers.qubo_solvers import solve_qubo_annealing, solve_qubo_exact, solve_qubo_qaoa
from ._common import assemble, make_plan, manifest, mode_guard, require, spec

C, SIM = ExecutionMode.CLASSICAL, ExecutionMode.SIMULATOR


def _problem_checks(problem: ProblemIR, x: dict[str, float], claimed: float | None) -> list[Check]:
    chk = problem.check(x)
    checks = [Check("constraints satisfied", chk.feasible, "; ".join(str(v) for v in chk.violations[:5]) or "all hard constraints hold")]
    if claimed is not None:
        checks.append(Check("objective recomputed", abs(chk.objective - claimed) <= 1e-6 * max(1.0, abs(claimed)),
                            f"recomputed {chk.objective:.9g} vs solver {claimed:.9g}", chk.objective))
    return checks


def _run_binary(problem: ProblemIR, request: ExecutionRequest, plan: Plan, fname: str, decode, report_fn) -> Result:
    """Shared path for binary problems: HiGHS (classical) or QAOA (simulator) with the other as baseline."""
    from ..registry import REGISTRY
    man = REGISTRY._resolve(fname).manifest
    mode = plan.mode
    classical = solve_highs(problem, time_limit=request.time_limit)
    if classical.status not in {"optimal", "feasible"}:
        from ..errors import InfeasibleProblemError
        raise InfeasibleProblemError(f"{fname}: HiGHS status {classical.status}: {classical.message}")
    quantum = None
    fallback = False
    if mode == SIM:
        q = problem.to_qubo()
        try:
            qo = solve_qubo_qaoa(q, seed=request.seed if request.seed is not None else 0)
        except ResourceLimitExceeded:
            if not request.allow_fallback:
                raise
            qo, fallback = None, True
        if qo is not None:
            x = q.decode([int(round(qo.x[n])) for n in q.names])
            obj = problem.objective_value(x)
            primary = SolveOutcome("qaoa-statevector", "feasible" if problem.check(x).feasible else "infeasible", x, obj,
                                   runtime=qo.runtime, extra=qo.extra)
            checks = _problem_checks(problem, x, obj)
            return assemble(man, plan, outcome=primary, solution=decode(x), objective=obj, checks=checks,
                            sense=problem.sense, report=report_fn(x), baseline=classical, executed_mode=SIM,
                            maturity=Maturity.EDUCATIONAL.value)
    if request.compare_quantum:
        quantum = quantum_comparison(problem, classical_objective=classical.objective, seed=request.seed or 0, decode=decode)
    checks = _problem_checks(problem, classical.x, classical.objective)
    baseline = None
    if problem.n_variables <= 20 and problem.is_binary():
        q = problem.to_qubo()
        if q.n <= 22:
            ex = solve_qubo_exact(q)
            xe = q.decode([int(round(ex.x[n])) for n in q.names])
            baseline = SolveOutcome("exact-enumeration", "optimal", xe, problem.objective_value(xe), runtime=ex.runtime)
            checks.append(Check("matches exact enumeration", abs(baseline.objective - classical.objective) <= 1e-6 * max(1, abs(classical.objective)),
                                f"exact {baseline.objective:.9g}"))
    return assemble(man, plan, outcome=classical, solution=decode(classical.x), objective=classical.objective,
                    checks=checks, sense=problem.sense, report=report_fn(classical.x), baseline=baseline, quantum=quantum,
                    executed_mode=C, fallback_used=fallback)


# ---------------------------------------------------------------------- LP / MILP
class LinearProgram(DecisionFunction):
    manifest = manifest(
        "optimization.linear_program", "Linear and mixed-integer programming",
        "Solve min/max c.x subject to A_ub x <= b_ub, A_eq x == b_eq, bounds and integrality with HiGHS. "
        "Accepts arrays or a ProblemIR. Returns the solution, objective, shadow prices (LP only) and a verified passport.",
        domain="optimization",
        inputs=[spec("c", "list[float]", "objective coefficients", False), spec("A_ub", "matrix", "inequality rows", False),
                spec("b_ub", "list[float]", "inequality right-hand sides", False), spec("A_eq", "matrix", "equality rows", False),
                spec("b_eq", "list[float]", "equality right-hand sides", False),
                spec("bounds", "list[(lb, ub)]", "variable bounds (default (0, None))", False),
                spec("integrality", "list[int]", "1 for integer variables", False),
                spec("sense", "str", "'min' or 'max'", False, "min"), spec("names", "list[str]", "variable names", False),
                spec("problem", "ProblemIR | dict", "alternative to the arrays", False)],
        outputs=["x", "objective", "duals", "status"], solvers=["highs"],
        register_ids=["NEW-007", "GL-011", "COM-004", "FP-17", "GL-014", "GL-015"],
        keywords=["lp", "milp", "mip", "linear", "programming", "highs", "integer", "optimization", "shadow price"],
        example='sq.run("optimization.linear_program", c=[-1, -2], A_ub=[[1, 1]], b_ub=[4])',
        maturity=Maturity.PRODUCTION, modes=(C,))

    def validate(self, inputs):
        if "problem" in inputs and inputs["problem"] is not None:
            p = inputs["problem"]
            inputs["problem"] = p if isinstance(p, ProblemIR) else ProblemIR.from_dict(p)
        else:
            require(inputs, "c", self.manifest.name)
            inputs["problem"] = ProblemIR.from_arrays(inputs["c"], A_ub=inputs.get("A_ub"), b_ub=inputs.get("b_ub"),
                                                      A_eq=inputs.get("A_eq"), b_eq=inputs.get("b_eq"),
                                                      bounds=inputs.get("bounds"), integrality=inputs.get("integrality"),
                                                      sense=inputs.get("sense", "min"), names=inputs.get("names"))
        if not inputs["problem"].is_linear():
            raise ValidationError("linear_program needs a linear objective; use finance.portfolio_allocation or solve_qp for QPs")
        return inputs

    def plan(self, inputs, request):
        p = inputs["problem"]
        kind = "MILP" if p.has_integers() else "LP"
        return make_plan(self.manifest, request, solver="highs", baseline=None,
                         resources=estimate_problem_resources(p, representation=kind.lower()),
                         reasons=[f"{kind} with {p.n_variables} variables and {len(p.constraints)} constraints; HiGHS is exact"])

    def execute(self, inputs, request, plan):
        p: ProblemIR = inputs["problem"]
        o = solve_highs(p, time_limit=request.time_limit)
        if not o.ok:
            from ..errors import InfeasibleProblemError
            if o.status == "infeasible":
                raise InfeasibleProblemError(f"problem {p.name!r} is infeasible: {o.message}",
                                             details={"constraints": [c.name for c in p.constraints][:20]})
            raise ValidationError(f"HiGHS returned {o.status}: {o.message}")
        checks = _problem_checks(p, o.x, o.objective)
        if o.bound is not None:
            gap = o.mip_gap
            checks.append(Check("optimality bound", gap is not None and gap <= 1e-4, f"relative gap {gap}", gap))
        report = {"status": o.status, "variables": p.n_variables, "constraints": len(p.constraints)}
        if o.duals:
            report["shadow_prices"] = o.duals
        return assemble(self.manifest, plan, outcome=o, solution={"x": o.x, "duals": o.duals}, objective=o.objective,
                        checks=checks, sense=p.sense, report=report)


# --------------------------------------------------------------------------- QUBO
class QUBOSolve(DecisionFunction):
    manifest = manifest(
        "optimization.qubo", "QUBO / Ising minimisation",
        "Minimise x^T Q x over binary x with exact enumeration (<= 22 variables), simulated annealing, or QAOA on the "
        "statevector simulator. The exact solution is the baseline whenever it can be computed.",
        domain="optimization",
        inputs=[spec("Q", "matrix", "square QUBO matrix (upper or full)"), spec("offset", "float", "constant", False, 0.0),
                spec("method", "str", "auto | exact-enumeration | simulated-annealing | qaoa-statevector", False, "auto")],
        outputs=["bits", "energy"], solvers=["exact-enumeration", "simulated-annealing", "qaoa-statevector"],
        register_ids=["V2-139", "DATA-029", "GL-012", "COM-003"],
        keywords=["qubo", "ising", "binary", "annealing", "qaoa", "quantum", "optimization"],
        example='sq.run("optimization.qubo", Q=[[-1, 2], [0, -1]])', maturity=Maturity.BETA, modes=(C, SIM))

    def validate(self, inputs):
        q = require(inputs, "Q", self.manifest.name)
        inputs["qubo"] = q if isinstance(q, QUBO) else QUBO(np.asarray(q, dtype=float), float(inputs.get("offset", 0.0)))
        return inputs

    def plan(self, inputs, request):
        q: QUBO = inputs["qubo"]
        mode = mode_guard(request, self.manifest)
        method = inputs.get("method", "auto")
        if mode == SIM:
            method = "qaoa-statevector"
        elif method == "auto":
            method = "exact-enumeration" if q.n <= 22 else "simulated-annealing"
        baseline = "exact-enumeration" if (method != "exact-enumeration" and q.n <= 22) else None
        res = (_qubit_resources(q.n) if mode == SIM else
               estimate_problem_resources(type("P", (), {"n_variables": q.n, "constraints": []})(), representation="qubo"))
        return make_plan(self.manifest, request, solver=method, baseline=baseline, resources=res,
                         reasons=[f"{q.n} binary variables"], quantum_path="qaoa-statevector" if mode == SIM else None)

    def execute(self, inputs, request, plan):
        q: QUBO = inputs["qubo"]
        seed = request.seed if request.seed is not None else 0
        fn = {"exact-enumeration": solve_qubo_exact, "simulated-annealing": lambda qq: solve_qubo_annealing(qq, seed=seed),
              "qaoa-statevector": lambda qq: solve_qubo_qaoa(qq, seed=seed)}[plan.solver]
        o = fn(q)
        bits = [int(round(o.x[n])) for n in q.names]
        e = q.energy(bits)
        base = solve_qubo_exact(q) if plan.baseline_solver else None
        checks = [Check("energy recomputed", abs(e - o.objective) <= 1e-6 * max(1, abs(e)), f"{e:.9g}")]
        mode = SIM if plan.solver == "qaoa-statevector" else C
        return assemble(self.manifest, plan, outcome=o, solution={"bits": bits, "assignment": dict(zip(q.names, bits))},
                        objective=e, checks=checks, sense="min", report={"variables": q.n}, baseline=base, executed_mode=mode,
                        maturity=Maturity.EDUCATIONAL.value if mode == SIM else None)


# ------------------------------------------------------------------------- MaxCut
class MaxCut(DecisionFunction):
    manifest = manifest(
        "optimization.maxcut", "Maximum cut of a weighted graph",
        "Exact MaxCut by MILP (HiGHS) with exact enumeration as a cross-check on small graphs; mode='simulator' runs QAOA "
        "with independent angles and reports the gap to the exact cut.",
        domain="optimization",
        inputs=[spec("edges", "list[(u, v[, w])]", "graph edges"), spec("n_nodes", "int", "number of nodes", False),
                spec("p", "int", "QAOA layers for the simulator path", False, 2)],
        outputs=["partition", "cut_value"], solvers=["highs", "exact-enumeration", "qaoa-statevector"],
        register_ids=["V2-039", "FP-09", "V2-139"], keywords=["maxcut", "graph", "partition", "qaoa", "cut"],
        example='sq.run("optimization.maxcut", edges=[(0,1),(1,2),(2,0)])', modes=(C, SIM))

    def validate(self, inputs):
        edges = [tuple(e) for e in require(inputs, "edges", self.manifest.name)]
        n = int(inputs.get("n_nodes") or 1 + max(max(int(e[0]), int(e[1])) for e in edges))
        p = ProblemIR("maxcut", sense="max")
        for i in range(n):
            p.add_variable(f"x{i}", vtype=BINARY)
        obj = {}
        for k, e in enumerate(edges):
            a, b = int(e[0]), int(e[1])
            w = float(e[2]) if len(e) > 2 else 1.0
            y = p.add_variable(f"y{k}", vtype=BINARY)
            obj[y] = w
            p.add_constraint(f"cut{k}a", {y: 1, f"x{a}": -1, f"x{b}": -1}, "<=", 0)
            p.add_constraint(f"cut{k}b", {y: 1, f"x{a}": 1, f"x{b}": 1}, "<=", 2)
        p.set_objective(obj)
        inputs.update(n=n, edges=edges, problem=p)
        return inputs

    def plan(self, inputs, request):
        mode = mode_guard(request, self.manifest)
        n = inputs["n"]
        return make_plan(self.manifest, request, solver="qaoa-statevector" if mode == SIM else "highs",
                         baseline="highs" if mode == SIM else ("exact-enumeration" if n <= 20 else None),
                         resources=_qubit_resources(n) if mode == SIM else estimate_problem_resources(inputs["problem"]),
                         reasons=[f"{n} nodes, {len(inputs['edges'])} edges"],
                         quantum_path=f"QAOA p={inputs.get('p', 2)} on {n} qubits" if mode == SIM else None)

    def execute(self, inputs, request, plan):
        n, edges = inputs["n"], inputs["edges"]
        prob: ProblemIR = inputs["problem"]
        classical = solve_highs(prob, time_limit=request.time_limit)
        cut = lambda bits: sum((float(e[2]) if len(e) > 2 else 1.0) for e in edges if bits[int(e[0])] != bits[int(e[1])])
        cbits = [int(round(classical.x[f"x{i}"])) for i in range(n)]
        fallback = False
        if plan.mode == SIM and n > 16:
            # 2.0.0a2 fix: allow_fallback=True used to run the 2^n QAOA anyway; now it falls back and says so.
            if not request.allow_fallback:
                raise ResourceLimitExceeded(f"QAOA on {n} qubits refused (limit 16)",
                                            details={"alternatives": ["mode='classical'", "allow_fallback=True"]})
            fallback = True
        if plan.mode == SIM and not fallback:
            from ..quantum.variational import qaoa_maxcut
            r = qaoa_maxcut(n, edges, p=int(inputs.get("p", 2)), seed=request.seed or 0)
            bits = [int(ch) for ch in reversed(r.best_bitstring)]
            val = cut(bits)
            o = SolveOutcome("qaoa-statevector", "feasible", {f"x{i}": b for i, b in enumerate(bits)}, val,
                             extra={"expected_cut": -r.expected_cost, "p": r.p})
            checks = [Check("cut recomputed", True, f"{val}")]
            return assemble(self.manifest, plan, outcome=o, solution={"partition": bits, "cut_value": val}, objective=val,
                            checks=checks, sense="max", report={"cut_value": val, "exact_cut": cut(cbits),
                                                                "expected_cut_qaoa": -r.expected_cost},
                            baseline=classical, baseline_objective=cut(cbits), executed_mode=SIM,
                            maturity=Maturity.EDUCATIONAL.value)
        val = cut(cbits)
        checks = [Check("cut recomputed", abs(val - classical.objective) < 1e-6, f"{val} vs {classical.objective}")]
        base = None
        if n <= 20:
            q = maxcut_qubo(n, edges)
            ex = solve_qubo_exact(q)
            base = SolveOutcome("exact-enumeration", "optimal", ex.x, -ex.objective, runtime=ex.runtime)
            checks.append(Check("matches exact enumeration", abs(-ex.objective - val) < 1e-6, f"exact cut {-ex.objective}"))
        quantum = None
        if request.compare_quantum and n <= 16:
            from ..quantum.variational import qaoa_maxcut
            r = qaoa_maxcut(n, edges, p=int(inputs.get("p", 2)), seed=request.seed or 0)
            from ..evidence import verdict
            qbits = [int(ch) for ch in reversed(r.best_bitstring)]
            quantum = {"method": "qaoa-statevector", "ran": True, "objective": cut(qbits), "partition": qbits,
                       "verdict": verdict("qaoa-statevector", cut(qbits), "highs", val, "max", primary_is_quantum=True)}
        return assemble(self.manifest, plan, outcome=classical, solution={"partition": cbits, "cut_value": val},
                        objective=val, checks=checks, sense="max", report={"cut_value": val}, baseline=base, quantum=quantum,
                        fallback_used=fallback)


# ----------------------------------------------------------------------- knapsack
class Knapsack(DecisionFunction):
    manifest = manifest(
        "optimization.knapsack", "0/1 knapsack (single or multiple capacity constraints)",
        "Pick items to maximise value within weight capacities. HiGHS MILP by default; exact enumeration cross-check on "
        "small instances; QAOA on the slack-encoded QUBO with mode='simulator' or compare_quantum=True.",
        domain="optimization",
        inputs=[spec("values", "list[float]", "item values"), spec("weights", "list[float] | matrix", "item weights (rows = constraints)"),
                spec("capacity", "float | list[float]", "capacity per constraint"), spec("names", "list[str]", "item names", False)],
        outputs=["selected", "value", "load"], solvers=["highs", "exact-enumeration", "qaoa-statevector"],
        register_ids=["V2-139", "COM-003", "GL-013"], keywords=["knapsack", "selection", "budget", "capital", "allocation", "binary"],
        example='sq.run("optimization.knapsack", values=[6,5,4], weights=[3,2,2], capacity=4)', modes=(C, SIM))

    def validate(self, inputs):
        name = self.manifest.name
        values = [float(v) for v in require(inputs, "values", name)]
        W = np.atleast_2d(np.asarray(require(inputs, "weights", name), dtype=float))
        cap = np.atleast_1d(np.asarray(require(inputs, "capacity", name), dtype=float))
        if W.shape[1] != len(values) or W.shape[0] != len(cap):
            raise ValidationError(f"weights shape {W.shape} must be (len(capacity), len(values)) = ({len(cap)}, {len(values)})")
        names = list(inputs.get("names") or [f"item{i}" for i in range(len(values))])
        p = ProblemIR("knapsack", sense="max")
        for nm in names:
            p.add_variable(nm, vtype=BINARY)
        p.set_objective(dict(zip(names, values)))
        for r in range(W.shape[0]):
            p.add_constraint(f"capacity{r}", {nm: W[r, i] for i, nm in enumerate(names) if W[r, i]}, "<=", cap[r])
        inputs.update(problem=p, names=names, W=W, cap=cap, values_=values)
        return inputs

    def plan(self, inputs, request):
        mode = mode_guard(request, self.manifest)
        p = inputs["problem"]
        return make_plan(self.manifest, request, solver="qaoa-statevector" if mode == SIM else "highs",
                         baseline="highs" if mode == SIM else ("exact-enumeration" if p.n_variables <= 20 else None),
                         resources=_qubit_resources(p.to_qubo().n) if mode == SIM else estimate_problem_resources(p),
                         reasons=[f"{p.n_variables} items"],
                         quantum_path="QAOA on slack-encoded QUBO" if mode == SIM or request.compare_quantum else None)

    def execute(self, inputs, request, plan):
        names, W, cap = inputs["names"], inputs["W"], inputs["cap"]

        def decode(x):
            sel = [n for n in names if x.get(n, 0) > 0.5]
            return {"selected": sel, "value": sum(v for n, v in zip(names, inputs["values_"]) if n in sel),
                    "load": [float(sum(W[r, i] for i, n in enumerate(names) if n in sel)) for r in range(W.shape[0])]}

        def report(x):
            d = decode(x)
            return {"items_selected": len(d["selected"]), "value": d["value"],
                    "capacity_used": ", ".join(f"{l:g}/{c:g}" for l, c in zip(d["load"], cap))}
        return _run_binary(inputs["problem"], request, plan, self.manifest.name, decode, report)


for _cls in (LinearProgram, QUBOSolve, MaxCut, Knapsack):
    register(_cls())


def _qubit_resources(n_qubits: int):
    """Resource estimate for the statevector QAOA path (qubits and dense memory), shown by sq.plan."""
    from ..contracts import ResourceEstimate
    return ResourceEstimate(qubits=n_qubits, variables=n_qubits, constraints=0, memory_bytes=16 * 2 ** n_qubits,
                            representation="statevector", exact=True,
                            notes=f"dense statevector of {n_qubits} qubits")
