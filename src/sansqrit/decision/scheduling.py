"""Workforce rostering and job-shop scheduling (FP-20; IND-021, IND-059, NEW-008, GL-021, V2-141).

Both run on OR-Tools CP-SAT when the ``ortools`` extra is installed and on an exact
HiGHS MILP otherwise; when both are installed the other one is the baseline. Every
schedule is re-verified (coverage, availability, rest rules, precedence, machine overlap).
"""
from __future__ import annotations

import time
from typing import Any

from ..contracts import ExecutionMode, Maturity, ResourceEstimate
from ..data_io import load_table
from ..errors import InfeasibleProblemError, ResourceLimitExceeded, ValidationError
from ..evidence import Check
from ..problem.ir import BINARY, CONTINUOUS, INTEGER, ProblemIR
from ..registry import DecisionFunction, register
from ..solvers.base import SolveOutcome
from ..solvers.highs import solve_highs
from ._common import assemble, baseline_for, choose_solver, make_plan, manifest, mode_guard, require, spec


def _no_simulator(name: str, request, man) -> None:
    if mode_guard(request, man) == ExecutionMode.SIMULATOR:
        raise ResourceLimitExceeded(
            f"{name}: the QUBO form of realistic instances needs far more than 16 qubits; the simulator path is not offered. "
            "Use mode='classical' (CP-SAT or HiGHS) or optimization.qubo on a reduced model.",
            details={"alternatives": ["mode='classical'"]})


# =============================================================== rostering
class StaffRostering(DecisionFunction):
    manifest = manifest(
        "health.staff_rostering", "Staff rostering (shift scheduling with coverage, availability and rest rules)",
        "Assign staff to shifts over a horizon of days. Hard: coverage per day and shift, availability, one shift per day, "
        "maximum and minimum shifts per person, no forbidden shift sequences (e.g. night then morning). Soft (weighted): "
        "preferences, fairness of total shifts. Returns the roster, coverage table and a soft-constraint score breakdown.",
        domain="health",
        inputs=[spec("staff", "list[str] | list[dict]", "names, or dicts with name, max_shifts, min_shifts, skills"),
                spec("days", "int | list[str]", "number of days or day labels"),
                spec("shifts", "list[str]", "shift names, e.g. ['morning', 'evening', 'night']"),
                spec("demand", "int | dict[(day, shift)] -> int | dict[shift] -> int", "required staff"),
                spec("unavailable", "list[(person, day[, shift])]", "hard unavailability", False),
                spec("preferences", "dict[(person, day, shift)] -> float", "positive = wants, negative = avoid", False),
                spec("forbidden_sequences", "list[(shift_today, shift_tomorrow)]", "rest rules", False, [("night", "morning")]),
                spec("max_shifts", "int", "default per person", False), spec("min_shifts", "int", "default per person", False, 0),
                spec("fairness_weight", "float", "weight on max-min spread of shifts", False, 1.0)],
        outputs=["roster", "assignments", "coverage", "score_breakdown"], solvers=["ortools-cpsat", "highs"],
        register_ids=["IND-021", "FP-20", "NEW-008", "GL-021", "V2-141", "GL-020"],
        keywords=["roster", "rostering", "nurse", "staff", "shift", "workforce", "scheduling", "cp-sat", "employee"],
        example='sq.run("health.staff_rostering", staff=["Asha","Ben","Chen"], days=3, shifts=["day","night"], demand={"day":1,"night":1})',
        extras=("ortools",), modes=(ExecutionMode.CLASSICAL,))

    def validate(self, inputs):
        name = self.manifest.name
        staff_in = require(inputs, "staff", name)
        if isinstance(staff_in, str) or hasattr(staff_in, "columns"):
            staff_in = load_table(staff_in)
        staff = []
        for s in staff_in:
            if isinstance(s, dict):
                staff.append({"name": str(s.get("name") or s.get("staff") or s.get("id")),
                              "max": s.get("max_shifts"), "min": s.get("min_shifts"),
                              "skills": set(s.get("skills") or [])})
            else:
                staff.append({"name": str(s), "max": None, "min": None, "skills": set()})
        names = [s["name"] for s in staff]
        if len(set(names)) != len(names):
            raise ValidationError("staff names must be unique")
        days = require(inputs, "days", name)
        days = [f"d{i + 1}" for i in range(int(days))] if isinstance(days, int) else [str(d) for d in days]
        shifts = [str(s) for s in require(inputs, "shifts", name)]
        dem_in = require(inputs, "demand", name)
        demand: dict[tuple[str, str], int] = {}
        for d in days:
            for sh in shifts:
                if isinstance(dem_in, dict) and (d, sh) in dem_in:
                    demand[d, sh] = int(dem_in[d, sh])
                elif isinstance(dem_in, dict) and sh in dem_in:
                    demand[d, sh] = int(dem_in[sh])
                elif isinstance(dem_in, int):
                    demand[d, sh] = dem_in
                else:
                    demand[d, sh] = 0
        unav = set()
        for u in inputs.get("unavailable") or []:
            u = tuple(str(x) for x in u)
            if u[0] not in names:
                raise ValidationError(f"unavailable entry names unknown person {u[0]!r}")
            if len(u) == 2:
                for sh in shifts:
                    unav.add((u[0], u[1], sh))
            else:
                unav.add(u[:3])
        prefs = {tuple(str(x) for x in k): float(v) for k, v in (inputs.get("preferences") or {}).items()}
        forb = [tuple(map(str, f)) for f in inputs.get("forbidden_sequences", [("night", "morning")]) if f[0] in shifts and f[1] in shifts]
        dmax = inputs.get("max_shifts") or len(days)
        dmin = inputs.get("min_shifts") or 0
        for s in staff:
            s["max"] = int(s["max"] if s["max"] is not None else dmax)
            s["min"] = int(s["min"] if s["min"] is not None else dmin)
        need = sum(demand.values())
        if need > sum(s["max"] for s in staff):
            raise InfeasibleProblemError(f"total demand {need} shift-slots exceeds total staff capacity {sum(s['max'] for s in staff)}",
                                         details={"conflicts": ["max_shifts", "demand"]})
        for d in days:
            if sum(demand[d, sh] for sh in shifts) > len(staff):
                raise InfeasibleProblemError(f"day {d} needs more people than there are staff (one shift per person per day)")
        inputs.update(staff_=staff, names=names, days_=days, shifts_=shifts, demand_=demand, unav=unav, prefs=prefs,
                      forb=forb, fw=float(inputs.get("fairness_weight", 1.0)))
        return inputs

    def plan(self, inputs, request):
        _no_simulator(self.manifest.name, request, self.manifest)
        solver, reasons = choose_solver(request, ["ortools-cpsat", "highs"], kind="rostering")
        nv = len(inputs["names"]) * len(inputs["days_"]) * len(inputs["shifts_"])
        reasons.append(f"{len(inputs['names'])} staff x {len(inputs['days_'])} days x {len(inputs['shifts_'])} shifts")
        return make_plan(self.manifest, request, solver=solver, baseline=baseline_for(solver, ["highs", "ortools-cpsat"]),
                         resources=ResourceEstimate(variables=nv, constraints=nv, memory_bytes=nv * 64,
                                                    representation="CP-SAT model" if solver == "ortools-cpsat" else "MILP"),
                         reasons=reasons)

    def execute(self, inputs, request, plan):
        prim = _roster_solve(plan.solver, inputs, request.time_limit)
        if not prim.ok:
            raise InfeasibleProblemError(f"{plan.solver}: no feasible roster ({prim.message})",
                                         details={"conflicts": ["coverage vs availability, rest rules or max_shifts"]})
        base = _roster_solve(plan.baseline_solver, inputs, request.time_limit) if plan.baseline_solver else None
        assign = prim.extra["assign"]
        checks, score = verify_roster(assign, inputs)
        days, shifts, names = inputs["days_"], inputs["shifts_"], inputs["names"]
        roster = {p: {d: next((sh for sh in shifts if (p, d, sh) in assign), None) for d in days} for p in names}
        coverage = {f"{d}/{sh}": {"required": inputs["demand_"][d, sh], "assigned": sum((p, d, sh) in assign for p in names)}
                    for d in days for sh in shifts}
        sol = {"roster": roster, "assignments": sorted([list(a) for a in assign]), "coverage": coverage,
               "score_breakdown": score, "shifts_per_person": {p: sum(1 for a in assign if a[0] == p) for p in names}}
        report = {"penalty": round(score["total_penalty"], 6), "preference_score": score["preference_score"],
                  "shift_spread": score["spread"], "assignments": len(assign)}
        return assemble(self.manifest, plan, outcome=prim, solution=sol, objective=score["total_penalty"], checks=checks,
                        sense="min", report=report, baseline=base, maturity=Maturity.PRODUCTION.value)


def _roster_objective_terms(inputs):
    return {k: -v for k, v in inputs["prefs"].items()}


def _roster_solve(solver: str | None, inputs: dict[str, Any], time_limit: float | None) -> SolveOutcome:
    t0 = time.perf_counter()
    staff, days, shifts, demand = inputs["staff_"], inputs["days_"], inputs["shifts_"], inputs["demand_"]
    names = inputs["names"]
    keys = [(p, d, sh) for p in names for d in days for sh in shifts if (p, d, sh) not in inputs["unav"]]
    cost = _roster_objective_terms(inputs)
    fw = inputs["fw"]
    if solver == "ortools-cpsat":
        from ortools.sat.python import cp_model
        m = cp_model.CpModel()
        x = {k: m.NewBoolVar("x_" + "_".join(k)) for k in keys}
        for d in days:
            for sh in shifts:
                m.Add(sum(x[p, d, sh] for p in names if (p, d, sh) in x) == demand[d, sh])
            for p in names:
                m.Add(sum(x[p, d, sh] for sh in shifts if (p, d, sh) in x) <= 1)
        tot = {}
        for s in staff:
            p = s["name"]
            tot[p] = sum(x[k] for k in keys if k[0] == p)
            m.Add(tot[p] <= s["max"]); m.Add(tot[p] >= s["min"])
        for i in range(len(days) - 1):
            for a, b in inputs["forb"]:
                for p in names:
                    if (p, days[i], a) in x and (p, days[i + 1], b) in x:
                        m.Add(x[p, days[i], a] + x[p, days[i + 1], b] <= 1)
        hi, lo = m.NewIntVar(0, len(days), "hi"), m.NewIntVar(0, len(days), "lo")
        for p in names:
            m.Add(hi >= tot[p]); m.Add(lo <= tot[p])
        SCALE = 1000
        m.Minimize(sum(int(round(SCALE * cost.get(k, 0.0))) * x[k] for k in keys) + int(round(SCALE * fw)) * (hi - lo))
        sv = cp_model.CpSolver()
        sv.parameters.max_time_in_seconds = float(time_limit or 20.0)
        sv.parameters.num_workers = 4
        sv.parameters.random_seed = 0
        st = sv.Solve(m)
        if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            return SolveOutcome("ortools-cpsat", "infeasible", runtime=time.perf_counter() - t0, message=sv.StatusName(st))
        assign = {k for k in keys if sv.Value(x[k])}
        status = "optimal" if st == cp_model.OPTIMAL else "feasible"
        return SolveOutcome("ortools-cpsat", status, objective=_roster_penalty(assign, inputs), runtime=time.perf_counter() - t0,
                            extra={"assign": assign})
    if solver == "highs":
        p = ProblemIR("roster", sense="min")
        var = {k: p.add_variable("x|" + "|".join(k), vtype=BINARY) for k in keys}
        p.add_variable("hi", lb=0, ub=len(days), vtype=CONTINUOUS); p.add_variable("lo", lb=0, ub=len(days), vtype=CONTINUOUS)
        p.set_objective({**{var[k]: cost.get(k, 0.0) for k in keys}, "hi": fw, "lo": -fw})
        for d in days:
            for sh in shifts:
                p.add_constraint(f"cover|{d}|{sh}", {var[k]: 1 for k in keys if k[1] == d and k[2] == sh} or {"hi": 0}, "==", demand[d, sh])
            for nm in names:
                c = {var[k]: 1 for k in keys if k[0] == nm and k[1] == d}
                if c:
                    p.add_constraint(f"one|{nm}|{d}", c, "<=", 1)
        for s in staff:
            c = {var[k]: 1 for k in keys if k[0] == s["name"]}
            p.add_constraint(f"max|{s['name']}", c or {"hi": 0}, "<=", s["max"])
            p.add_constraint(f"min|{s['name']}", c or {"hi": 0}, ">=", s["min"])
            p.add_constraint(f"hi|{s['name']}", {"hi": 1, **{k: -1 for k in c}}, ">=", 0)
            p.add_constraint(f"lo|{s['name']}", {"lo": 1, **{k: -1 for k in c}}, "<=", 0)
        for i in range(len(days) - 1):
            for a, b in inputs["forb"]:
                for nm in names:
                    k1, k2 = (nm, days[i], a), (nm, days[i + 1], b)
                    if k1 in var and k2 in var:
                        p.add_constraint(f"rest|{nm}|{i}|{a}|{b}", {var[k1]: 1, var[k2]: 1}, "<=", 1)
        o = solve_highs(p, time_limit=time_limit or 60.0)
        if not o.ok:
            return SolveOutcome("highs", o.status, runtime=time.perf_counter() - t0, message=o.message)
        assign = {k for k in keys if o.x[var[k]] > 0.5}
        return SolveOutcome("highs", o.status, objective=_roster_penalty(assign, inputs), runtime=time.perf_counter() - t0,
                            extra={"assign": assign})
    raise ValidationError(f"unknown rostering solver {solver!r}")


def _roster_penalty(assign: set, inputs: dict[str, Any]) -> float:
    pref = sum(inputs["prefs"].get(k, 0.0) for k in assign)
    tots = [sum(1 for a in assign if a[0] == p) for p in inputs["names"]]
    return -pref + inputs["fw"] * (max(tots) - min(tots))


def verify_roster(assign: set, inputs: dict[str, Any]) -> tuple[list[Check], dict[str, Any]]:
    days, shifts, names, demand = inputs["days_"], inputs["shifts_"], inputs["names"], inputs["demand_"]
    bad_cov = [f"{d}/{sh}" for d in days for sh in shifts if sum((p, d, sh) in assign for p in names) != demand[d, sh]]
    bad_av = sorted("/".join(a) for a in assign if a in inputs["unav"])
    double = [f"{p}/{d}" for p in names for d in days if sum((p, d, sh) in assign for sh in shifts) > 1]
    rest = [f"{p}/{days[i]}" for p in names for i in range(len(days) - 1) for a, b in inputs["forb"]
            if (p, days[i], a) in assign and (p, days[i + 1], b) in assign]
    tots = {p: sum(1 for a in assign if a[0] == p) for p in names}
    lim = [p for s in inputs["staff_"] for p in [s["name"]] if not (s["min"] <= tots[p] <= s["max"])]
    checks = [Check("coverage met exactly", not bad_cov, f"wrong coverage: {bad_cov[:5]}" if bad_cov else "every shift covered"),
              Check("availability respected", not bad_av, f"{bad_av[:5]}" if bad_av else "no unavailable assignments"),
              Check("one shift per person per day", not double, f"{double[:5]}" if double else "ok"),
              Check("rest rules", not rest, f"{rest[:5]}" if rest else f"{len(inputs['forb'])} forbidden sequence(s) respected"),
              Check("min/max shifts per person", not lim, f"{lim}" if lim else "ok")]
    pref = sum(inputs["prefs"].get(k, 0.0) for k in assign)
    spread = max(tots.values()) - min(tots.values()) if tots else 0
    score = {"preference_score": pref, "spread": spread, "fairness_penalty": inputs["fw"] * spread,
             "total_penalty": -pref + inputs["fw"] * spread,
             "unmet_preferences": sorted("/".join(k) for k, v in inputs["prefs"].items() if v > 0 and k not in assign)[:20],
             "violated_avoidances": sorted("/".join(k) for k, v in inputs["prefs"].items() if v < 0 and k in assign)[:20]}
    return checks, score


# ================================================================= job shop
class JobShop(DecisionFunction):
    manifest = manifest(
        "manufacturing.job_shop_scheduling", "Job-shop scheduling (minimise makespan)",
        "Each job is an ordered list of (machine, duration) operations. Machines run one operation at a time; operations "
        "of a job run in order. Optional release times and due dates (weighted tardiness added to the objective). "
        "CP-SAT interval model, or a disjunctive big-M MILP on HiGHS.",
        domain="manufacturing",
        inputs=[spec("jobs", "list[list[(machine, duration)]] | dict[name, list]", "operations per job"),
                spec("release_times", "dict[job] -> float", "earliest start", False),
                spec("due_dates", "dict[job] -> float", "soft due dates", False),
                spec("tardiness_weight", "float", "weight per unit of tardiness", False, 0.0)],
        outputs=["schedule", "makespan", "gantt"], solvers=["ortools-cpsat", "highs"],
        register_ids=["IND-059", "FP-20", "NEW-008", "V2-141"],
        keywords=["job shop", "jobshop", "scheduling", "makespan", "machines", "manufacturing", "cp-sat", "production"],
        example='sq.run("manufacturing.job_shop_scheduling", jobs=[[(0,3),(1,2)],[(1,2),(0,1)]])',
        extras=("ortools",), modes=(ExecutionMode.CLASSICAL,))

    def validate(self, inputs):
        jobs_in = require(inputs, "jobs", self.manifest.name)
        jobs = dict(jobs_in) if isinstance(jobs_in, dict) else {f"job{i}": ops for i, ops in enumerate(jobs_in)}
        clean = {}
        for j, ops in jobs.items():
            if not ops:
                raise ValidationError(f"job {j} has no operations")
            lst = []
            for op in ops:
                m, d = (op["machine"], op["duration"]) if isinstance(op, dict) else op
                if float(d) < 0:
                    raise ValidationError(f"job {j}: negative duration")
                lst.append((str(m), float(d)))
            clean[str(j)] = lst
        inputs.update(jobs_=clean, rel={str(k): float(v) for k, v in (inputs.get("release_times") or {}).items()},
                      due={str(k): float(v) for k, v in (inputs.get("due_dates") or {}).items()},
                      tw=float(inputs.get("tardiness_weight", 0.0)))
        inputs["machines"] = sorted({m for ops in clean.values() for m, _ in ops})
        inputs["horizon"] = sum(d for ops in clean.values() for _, d in ops) + max(inputs["rel"].values(), default=0.0)
        return inputs

    def plan(self, inputs, request):
        _no_simulator(self.manifest.name, request, self.manifest)
        nops = sum(len(o) for o in inputs["jobs_"].values())
        prefs = ["ortools-cpsat", "highs"]
        solver, reasons = choose_solver(request, prefs, kind="job-shop scheduling")
        if solver == "highs" and nops > 60:
            reasons.append(f"{nops} operations: big-M MILP may be slow; install ortools for CP-SAT")
        reasons.append(f"{len(inputs['jobs_'])} jobs, {len(inputs['machines'])} machines, {nops} operations")
        baseline = baseline_for(solver, ["highs", "ortools-cpsat"]) if nops <= 40 else None
        return make_plan(self.manifest, request, solver=solver, baseline=baseline,
                         resources=ResourceEstimate(variables=nops * nops, constraints=nops * nops,
                                                    memory_bytes=64 * nops * nops,
                                                    representation="interval model" if solver == "ortools-cpsat" else "disjunctive MILP"),
                         reasons=reasons)

    def execute(self, inputs, request, plan):
        prim = _jobshop_solve(plan.solver, inputs, request.time_limit)
        if not prim.ok:
            raise InfeasibleProblemError(f"{plan.solver}: no schedule found ({prim.message})")
        base = _jobshop_solve(plan.baseline_solver, inputs, request.time_limit) if plan.baseline_solver else None
        starts = prim.extra["starts"]
        checks, kpis = verify_schedule(starts, inputs)
        sched = [{"job": j, "op": k, "machine": m, "start": round(starts[j, k], 6), "end": round(starts[j, k] + d, 6)}
                 for j, ops in inputs["jobs_"].items() for k, (m, d) in enumerate(ops)]
        gantt = {m: sorted(([s["job"], s["start"], s["end"]] for s in sched if s["machine"] == m), key=lambda t: t[1])
                 for m in inputs["machines"]}
        obj = kpis["makespan"] + inputs["tw"] * kpis["weighted_tardiness_units"]
        return assemble(self.manifest, plan, outcome=prim, solution={"schedule": sched, "makespan": kpis["makespan"], "gantt": gantt,
                                                                      "tardiness": kpis["tardiness"]},
                        objective=obj, checks=checks, sense="min",
                        report={"makespan": kpis["makespan"], "total_tardiness": sum(kpis["tardiness"].values()),
                                "machine_utilisation": kpis["utilisation"]},
                        baseline=base, maturity=Maturity.PRODUCTION.value)


def _jobshop_solve(solver: str | None, inputs: dict[str, Any], time_limit: float | None) -> SolveOutcome:
    t0 = time.perf_counter()
    jobs, rel, due, tw = inputs["jobs_"], inputs["rel"], inputs["due"], inputs["tw"]
    H = inputs["horizon"]
    ops = [(j, k, m, d) for j, lst in jobs.items() for k, (m, d) in enumerate(lst)]
    if solver == "ortools-cpsat":
        from ortools.sat.python import cp_model
        integral = all(float(d).is_integer() for *_, d in ops) and all(float(v).is_integer() for v in [*rel.values(), *due.values()])
        S = 1 if integral else 1000
        m = cp_model.CpModel()
        Hs = int(round(H * S)) + 1
        st, en, iv = {}, {}, {}
        for j, k, mach, d in ops:
            di = int(round(d * S))
            st[j, k] = m.NewIntVar(int(round(rel.get(j, 0.0) * S)) if k == 0 else 0, Hs, f"s_{j}_{k}")
            en[j, k] = m.NewIntVar(0, Hs, f"e_{j}_{k}")
            iv[j, k] = m.NewIntervalVar(st[j, k], di, en[j, k], f"i_{j}_{k}")
        for mach in inputs["machines"]:
            m.AddNoOverlap([iv[j, k] for j, k, mm, _ in ops if mm == mach])
        for j, lst in jobs.items():
            for k in range(len(lst) - 1):
                m.Add(st[j, k + 1] >= en[j, k])
        mk = m.NewIntVar(0, Hs, "makespan")
        m.AddMaxEquality(mk, [en[j, len(l) - 1] for j, l in jobs.items()])
        tard = []
        for j, dd in due.items():
            if j in jobs:
                t = m.NewIntVar(0, Hs, f"t_{j}")
                m.Add(t >= en[j, len(jobs[j]) - 1] - int(round(dd * S)))
                tard.append(t)
        m.Minimize(mk * 1000 + int(round(1000 * tw)) * sum(tard) if tard and tw else mk)
        sv = cp_model.CpSolver()
        sv.parameters.max_time_in_seconds = float(time_limit or 20.0)
        sv.parameters.num_workers = 4
        r = sv.Solve(m)
        if r not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            return SolveOutcome("ortools-cpsat", "infeasible", runtime=time.perf_counter() - t0, message=sv.StatusName(r))
        starts = {(j, k): sv.Value(st[j, k]) / S for j, k, *_ in ops}
        status = "optimal" if r == cp_model.OPTIMAL else "feasible"
        return SolveOutcome("ortools-cpsat", status, objective=_js_obj(starts, inputs), runtime=time.perf_counter() - t0,
                            extra={"starts": starts})
    if solver == "highs":
        p = ProblemIR("jobshop", sense="min")
        for j, k, mach, d in ops:
            p.add_variable(f"s|{j}|{k}", lb=rel.get(j, 0.0) if k == 0 else 0.0, ub=H)
        p.add_variable("Cmax", lb=0.0, ub=H)
        obj = {"Cmax": 1.0}
        for j, lst in jobs.items():
            last = len(lst) - 1
            for k in range(last):
                p.add_constraint(f"prec|{j}|{k}", {f"s|{j}|{k + 1}": 1, f"s|{j}|{k}": -1}, ">=", lst[k][1])
            p.add_constraint(f"cmax|{j}", {"Cmax": 1, f"s|{j}|{last}": -1}, ">=", lst[last][1])
            if j in due and tw:
                p.add_variable(f"T|{j}", lb=0.0, ub=H)
                p.add_constraint(f"tard|{j}", {f"T|{j}": 1, f"s|{j}|{last}": -1}, ">=", lst[last][1] - due[j])
                obj[f"T|{j}"] = tw
        M = H
        by_m: dict[str, list] = {}
        for j, k, mach, d in ops:
            by_m.setdefault(mach, []).append((j, k, d))
        for mach, lst in by_m.items():
            for a in range(len(lst)):
                for b in range(a + 1, len(lst)):
                    (j1, k1, d1), (j2, k2, d2) = lst[a], lst[b]
                    y = p.add_variable(f"y|{j1}|{k1}|{j2}|{k2}", vtype=BINARY)
                    # y=1: op1 before op2
                    p.add_constraint(f"d1|{y}", {f"s|{j2}|{k2}": 1, f"s|{j1}|{k1}": -1, y: -M}, ">=", d1 - M)
                    p.add_constraint(f"d2|{y}", {f"s|{j1}|{k1}": 1, f"s|{j2}|{k2}": -1, y: M}, ">=", d2)
        p.set_objective(obj)
        o = solve_highs(p, time_limit=time_limit or 60.0)
        if not o.ok:
            return SolveOutcome("highs", o.status, runtime=time.perf_counter() - t0, message=o.message)
        starts = {(j, k): o.x[f"s|{j}|{k}"] for j, k, *_ in ops}
        starts = _left_shift(starts, inputs)
        return SolveOutcome("highs", o.status, objective=_js_obj(starts, inputs), runtime=time.perf_counter() - t0,
                            extra={"starts": starts})
    raise ValidationError(f"unknown job-shop solver {solver!r}")


def _left_shift(starts: dict, inputs: dict) -> dict:
    """Remove numerical slack from MILP start times while keeping machine order (semi-active schedule)."""
    jobs, rel = inputs["jobs_"], inputs["rel"]
    dur = {(j, k): d for j, lst in jobs.items() for k, (_, d) in enumerate(lst)}
    mach = {(j, k): m for j, lst in jobs.items() for k, (m, _) in enumerate(lst)}
    order = sorted(starts, key=lambda o: starts[o])
    new: dict = {}
    m_free: dict[str, float] = {}
    for o in order:
        j, k = o
        t = rel.get(j, 0.0) if k == 0 else new[(j, k - 1)] + dur[(j, k - 1)]
        t = max(t, m_free.get(mach[o], 0.0))
        new[o] = round(t, 9)
        m_free[mach[o]] = new[o] + dur[o]
    return new


def _js_obj(starts, inputs) -> float:
    jobs = inputs["jobs_"]
    ends = {j: starts[j, len(l) - 1] + l[-1][1] for j, l in jobs.items()}
    tard = sum(max(0.0, ends[j] - d) for j, d in inputs["due"].items() if j in ends)
    return max(ends.values()) + inputs["tw"] * tard


def verify_schedule(starts: dict, inputs: dict[str, Any]) -> tuple[list[Check], dict[str, Any]]:
    jobs, rel = inputs["jobs_"], inputs["rel"]
    tol = 1e-6
    prec = [f"{j}:{k}" for j, l in jobs.items() for k in range(len(l) - 1) if starts[j, k + 1] < starts[j, k] + l[k][1] - tol]
    rel_bad = [j for j, l in jobs.items() if starts[j, 0] < rel.get(j, 0.0) - tol]
    overlap = []
    util = {}
    ends = {j: starts[j, len(l) - 1] + l[-1][1] for j, l in jobs.items()}
    makespan = max(ends.values())
    for mach in inputs["machines"]:
        iv = sorted((starts[j, k], starts[j, k] + d, j) for j, l in jobs.items() for k, (m, d) in enumerate(l) if m == mach)
        for (s1, e1, j1), (s2, e2, j2) in zip(iv, iv[1:]):
            if s2 < e1 - tol:
                overlap.append(f"{mach}:{j1}/{j2}")
        util[mach] = round(sum(e - s for s, e, _ in iv) / makespan, 4) if makespan else 0.0
    tard = {j: round(max(0.0, ends[j] - d), 6) for j, d in inputs["due"].items() if j in ends}
    checks = [Check("operation order within each job", not prec, f"{prec[:5]}" if prec else "ok"),
              Check("release times", not rel_bad, f"{rel_bad}" if rel_bad else "ok"),
              Check("no machine overlap", not overlap, f"{overlap[:5]}" if overlap else "ok")]
    return checks, {"makespan": round(makespan, 6), "tardiness": tard, "weighted_tardiness_units": sum(tard.values()),
                    "utilisation": util}


register(StaffRostering(), aliases=("workforce.rostering", "workforce.staff_rostering"))
register(JobShop(), aliases=("manufacturing.job_shop", "manufacturing.jobshop"))
