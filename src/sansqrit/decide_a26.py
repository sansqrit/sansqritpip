"""Solving a planning problem under real conditions: certificates, several solvers, a deadline, a previous plan, large models.

    from sansqrit.decide_a26 import tournament, solve_before, repair, decompose, improve
    print(tournament(problem).text())              # every solver on the same problem, checked the same way
    r = solve_before(problem, seconds=2)           # the best checked answer in time, or a DeadlineError

All functions take a ``ProblemIR`` with a linear objective. An answer counts only after it was checked against the problem
itself, and "optimal" is written only next to a bound that proves it.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .errors import JobTimeoutError, ResourceLimitExceeded, SansqritError, SolverUnavailableError, ValidationError
from .problem.ir import CONTINUOUS, ProblemIR
from .solvers.base import SolveOutcome, module_available

TOL = 1e-6


class DeadlineError(JobTimeoutError):
    """No checked answer was found before the deadline."""

    code = "SQ-610"


def _linear(p: ProblemIR) -> ProblemIR:
    if not isinstance(p, ProblemIR) or not p.is_linear():
        raise ValidationError("a ProblemIR with a linear objective is needed")
    if any(not c.hard for c in p.constraints):
        raise ValidationError("soft constraints are not supported; add a variable for the amount by which the rule is broken")
    if not 1 <= p.n_variables <= 20_000 or len(p.constraints) > 20_000:
        raise ResourceLimitExceeded("at most 20,000 variables and constraints")
    return p


def _copy(p: ProblemIR) -> ProblemIR:
    return ProblemIR.from_dict(p.to_dict())


def _worse(p: ProblemIR, a: float, b: float) -> float:
    """How much worse the value a is than b."""
    return a - b if p.sense == "min" else b - a


# ------------------------------------------------------------------ certificates
def dual_bound(problem: ProblemIR, duals: Mapping[str, float]) -> float | None:
    """The bound that these multipliers prove for the problem without its whole-number rules, by weak duality.

    It holds for any multipliers, so a solver does not have to be trusted: wrong ones give a weak bound or None, never a false one.
    """
    p = _linear(problem)
    sign = 1.0 if p.sense == "min" else -1.0
    reduced = {v: sign * p.linear.get(v, 0.0) for v in p.names}
    total = sign * p.constant
    for c in p.constraints:
        y = sign * float(duals.get(c.name, 0.0))
        if not math.isfinite(y):
            return None
        y = max(y, 0.0) if c.sense == ">=" else min(y, 0.0) if c.sense == "<=" else y
        total += y * c.rhs
        for v, a in c.coeffs.items():
            reduced[v] -= y * a
    for v, r in reduced.items():
        x = p.variables[v]
        if abs(r) < 1e-9 * max(1.0, abs(p.linear.get(v, 0.0))):
            if math.isinf(x.lb) or math.isinf(x.ub):
                continue
        at = x.lb if r > 0 else x.ub
        if r and math.isinf(at):
            return None
        total += r * at if r else 0.0
    return sign * total


def certify(problem: ProblemIR, outcome: SolveOutcome, *, tolerance: float = 1e-6) -> dict[str, Any]:
    """What is known about an answer: whether it keeps every rule, how far it can be from the best one, and what that rests on.

    ``optimal`` is True only if the answer is feasible and a bound within the tolerance exists. A solver that says "optimal"
    without giving a bound is reported as feasible, with ``claim_without_proof``.
    """
    p = _linear(problem)
    check = p.check(outcome.x)
    if not check.feasible:
        return {"feasible": False, "optimal": False, "objective": None, "bound": None, "gap": None, "basis": "the answer breaks the rules", "violations": check.violations, "claim_without_proof": outcome.status == "optimal"}
    bound, basis = None, "no bound is known"
    if outcome.duals and all(v.vtype == CONTINUOUS for v in p.variables.values()):
        bound, basis = dual_bound(p, outcome.duals), "multipliers of the solver, recomputed here"
    if bound is None and outcome.bound is not None and math.isfinite(outcome.bound):
        bound, basis = float(outcome.bound), f"bound reported by {outcome.solver}"
    gap = None
    if bound is not None:
        gap = _worse(p, check.objective, bound) / max(1.0, abs(check.objective))
        if gap < -1e-6:  # an answer better than the "bound" shows that the bound is wrong
            bound, gap, basis = None, None, f"the bound of {outcome.solver} is contradicted by the answer itself"
    optimal = gap is not None and gap <= tolerance
    return {"feasible": True, "optimal": optimal, "objective": check.objective, "bound": bound, "gap": None if gap is None else max(0.0, gap), "basis": basis, "violations": [],
            "claim_without_proof": outcome.status == "optimal" and not optimal}


# ------------------------------------------------------------------ solvers
def solve_highs_model(p: ProblemIR, *, seconds: float = 30.0, seed: int = 0, start: Mapping[str, float] | None = None) -> SolveOutcome:
    from .solvers.highs import solve_highs
    return solve_highs(p, time_limit=seconds, mip_rel_gap=0.0 if p.has_integers() else None)


def solve_cpsat_model(p: ProblemIR, *, seconds: float = 30.0, seed: int = 0, start: Mapping[str, float] | None = None) -> SolveOutcome:
    """CP-SAT for models with whole-number variables and whole coefficients."""
    if not module_available("ortools"):
        raise SolverUnavailableError("CP-SAT needs OR-Tools; pip install 'sansqrit[ortools]'")
    from ortools.sat.python import cp_model
    if any(v.vtype == CONTINUOUS or math.isinf(v.lb) or math.isinf(v.ub) for v in p.variables.values()) or any(a != round(a) for c in p.constraints for a in (*c.coeffs.values(), c.rhs)):
        raise ValidationError("CP-SAT needs bounded whole-number variables and whole coefficients")
    scale = next((s for s in (1, 10, 100, 1000, 10 ** 4, 10 ** 6) if all(abs(a * s - round(a * s)) < 1e-9 * s for a in p.linear.values())), None)
    if scale is None:
        raise ValidationError("the objective has more than six decimal places")
    m = cp_model.CpModel()
    x = {v.name: m.new_int_var(math.ceil(v.lb), math.floor(v.ub), v.name) for v in p.variables.values()}
    for c in p.constraints:
        e = sum(int(a) * x[v] for v, a in c.coeffs.items())
        m.add(e <= int(c.rhs) if c.sense == "<=" else e >= int(c.rhs) if c.sense == ">=" else e == int(c.rhs))
    goal = sum(round(a * scale) * x[v] for v, a in p.linear.items())
    m.minimize(goal) if p.sense == "min" else m.maximize(goal)
    for v, a in (start or {}).items():
        m.add_hint(x[v], int(round(a)))
    s = cp_model.CpSolver()
    s.parameters.max_time_in_seconds, s.parameters.num_workers, s.parameters.random_seed = max(0.01, seconds), 1, seed
    t = time.perf_counter()
    status = {cp_model.OPTIMAL: "optimal", cp_model.FEASIBLE: "feasible", cp_model.INFEASIBLE: "infeasible"}.get(s.solve(m), "time_limit")
    took = time.perf_counter() - t
    if status not in ("optimal", "feasible"):
        return SolveOutcome("cpsat", status, runtime=took)
    values = {k: float(s.value(v)) for k, v in x.items()}
    return SolveOutcome("cpsat", status, values, p.objective_value(values), s.best_objective_bound / scale + p.constant, runtime=took)


def dive(problem: ProblemIR, *, seconds: float = 30.0, seed: int = 0, start: Mapping[str, float] | None = None) -> SolveOutcome:
    """Quick answer without proof: round the relaxed solution step by step, and repair what remains broken."""
    p, t0 = _linear(problem), time.perf_counter()
    work = _copy(p)
    whole = [v for v in p.names if p.variables[v].vtype != CONTINUOUS]
    for v in whole:
        x = work.variables[v]
        x.vtype = CONTINUOUS
    relaxed = solve_highs_model(work, seconds=seconds)
    bound = relaxed.objective if relaxed.status == "optimal" else None
    if relaxed.status == "infeasible":
        return SolveOutcome("dive", "infeasible", runtime=time.perf_counter() - t0)
    out, free = relaxed, set(whole)
    while free and out.x and time.perf_counter() - t0 < seconds:
        order = sorted(free, key=lambda v: (abs(out.x[v] - round(out.x[v])), v))
        for v in order[:max(1, len(order) // 4)]:  # fix those that are closest to whole numbers
            work.variables[v].lb = work.variables[v].ub = float(round(out.x[v]))
            free.discard(v)
        left = seconds - (time.perf_counter() - t0)
        trial = solve_highs_model(work, seconds=max(0.01, left))
        if trial.status != "optimal":
            break
        out = trial
    x = {v: float(round(out.x[v])) if v in set(whole) else out.x[v] for v in p.names} if out.x else {}
    if not x or not p.check(x).feasible:
        left = seconds - (time.perf_counter() - t0)
        if not x or left <= 0.01:
            return SolveOutcome("dive", "time_limit", bound=bound, runtime=time.perf_counter() - t0)
        fixed = repair(p, x, seconds=left)
        x = fixed["solution"] or {}
    if not x:
        return SolveOutcome("dive", "infeasible" if fixed["status"] == "infeasible" else "time_limit", bound=bound, runtime=time.perf_counter() - t0)
    return SolveOutcome("dive", "feasible", x, p.objective_value(x), bound, runtime=time.perf_counter() - t0)


def solve_annealing_model(p: ProblemIR, *, seconds: float = 30.0, seed: int = 0, start: Mapping[str, float] | None = None) -> SolveOutcome:
    """The problem as a QUBO, by simulated annealing, for yes/no variables only."""
    from .industry_a25 import solve_annealing
    if not p.is_binary():
        raise ValidationError("the QUBO form needs yes/no variables only")
    t0, best = time.perf_counter(), None
    for penalty in (0.15, 0.5, 1.5):
        x, ok, _ = solve_annealing(p, penalty=penalty, seed=seed)
        value = p.objective_value(x)
        if ok and (best is None or _worse(p, value, best[0]) < 0):
            best = value, x
        if time.perf_counter() - t0 > seconds:
            break
    if best is None:
        return SolveOutcome("annealing", "time_limit", runtime=time.perf_counter() - t0)
    return SolveOutcome("annealing", "feasible", best[1], best[0], runtime=time.perf_counter() - t0)


Solver = Callable[..., SolveOutcome]
SOLVERS: dict[str, Solver] = {"highs": solve_highs_model, "cpsat": solve_cpsat_model, "dive": dive, "annealing": solve_annealing_model}


# ------------------------------------------------------------------ tournament
@dataclass
class Tournament:
    problem: str
    rows: list[dict[str, Any]]
    winner: str | None
    best_bound: float | None
    settings: dict[str, Any] = field(default_factory=dict)

    def text(self) -> str:
        lines = [f"{self.problem}: {len(self.rows)} solvers, {self.settings['seconds']:g} s each, price {self.settings['price_per_hour']:g} per hour"]
        for r in self.rows:
            if r["skipped"]:
                lines.append(f"  {r['solver']}: not run, {r['skipped']}")
            elif r["objective"] is None:
                lines.append(f"  {r['solver']}: {r['answers']} of {r['runs']} runs gave a valid answer, {r['seconds']:.3g} s")
            else:
                proof = "proven optimal" if r["optimal"] else "gap unknown" if r["gap"] is None else f"at most {r['gap']:.2%} from the best"
                lines.append(f"  {r['solver']}: {r['objective']:.6g} ({proof}), valid in {r['answers']} of {r['runs']} runs, {r['seconds']:.3g} s, cost {r['cost']:.2g}")
        lines.append(f"  best: {self.winner}" if self.winner else "  no solver found a valid answer")
        return "\n".join(lines)


def tournament(problem: ProblemIR, solvers: Sequence[str] | Mapping[str, Solver] | None = None, *, seconds: float = 10.0, seeds: Sequence[int] = (0,), price_per_hour: float = 0.10) -> Tournament:
    """Quality, time and cost of several solvers on one problem.

    Every answer is checked against the problem. The gaps use the best bound of any solver, so a heuristic is judged by the proof
    of an exact one. The winner has the best value; equal values are decided by time. A solver that cannot take the problem is
    listed with the reason.
    """
    p = _linear(problem)
    if not 0 < seconds <= 3600 or not seeds or len(seeds) > 100 or not price_per_hour >= 0:
        raise ValidationError("settings out of range")
    chosen = dict(solvers) if isinstance(solvers, Mapping) else {k: SOLVERS[k] for k in (solvers or SOLVERS) if k in SOLVERS or _unknown(k)}
    rows, bounds = [], []
    for name, solve in chosen.items():
        found, values, times, skipped = [], [], [], None
        for seed in seeds:
            t = time.perf_counter()
            try:
                out = solve(p, seconds=seconds, seed=seed)
            except (ValidationError, SolverUnavailableError, ResourceLimitExceeded) as exc:
                skipped = str(exc)
                break
            times.append(time.perf_counter() - t)
            c = certify(p, out) if out.x else None
            if c and c["feasible"]:
                found.append(c)
                values.append(c["objective"])
                if c["bound"] is not None:
                    bounds.append(c["bound"])
        best = min(found, key=lambda c: _worse(p, c["objective"], 0.0)) if found else None
        took = float(np.mean(times)) if times else None
        rows.append({"solver": name, "skipped": skipped, "runs": len(times), "answers": len(found), "objective": best["objective"] if best else None, "mean_objective": float(np.mean(values)) if values else None,
                     "seconds": took, "cost": None if took is None else took / 3600 * price_per_hour})
    top = None if not bounds else max(bounds) if p.sense == "min" else min(bounds)
    for r in rows:
        r["gap"] = None if top is None or r["objective"] is None else max(0.0, _worse(p, r["objective"], top) / max(1.0, abs(r["objective"])))
        r["optimal"] = r["gap"] is not None and r["gap"] <= TOL
    valid = [r for r in rows if r["objective"] is not None]
    ahead = min((_worse(p, r["objective"], 0.0) for r in valid), default=None)
    level = [r for r in valid if _worse(p, r["objective"], 0.0) <= ahead + TOL * max(1.0, abs(ahead))]
    return Tournament(p.name, rows, min(level, key=lambda r: r["seconds"])["solver"] if level else None, top, {"seconds": seconds, "seeds": list(seeds), "price_per_hour": price_per_hour})


def _unknown(name: str) -> bool:
    raise ValidationError(f"unknown solver {name!r}; choose from {sorted(SOLVERS)}")


# ------------------------------------------------------------------ deadline
def _worker(solve, data, seconds, seed, pipe) -> None:
    try:
        out = solve(ProblemIR.from_dict(data), seconds=seconds, seed=seed)
        pipe.send(("ok", out))
    except Exception as exc:
        pipe.send(("error", f"{type(exc).__name__}: {exc}"))
    finally:
        pipe.close()


class DeadlineRouter:
    """Solves under a deadline and records how long it really took.

    A quick method runs first and gives a fallback. Then the main solver runs in a process of its own, which is stopped when the
    time is up. What is returned was checked against the problem before the deadline; otherwise DeadlineError is raised.
    """

    def __init__(self, *, main: str | Solver = "highs", quick: str | Solver | None = "dive", reserve: float = 0.1):
        if not 0 <= reserve <= 60:
            raise ValidationError("reserve must be between 0 and 60 seconds")
        self.main, self.quick, self.reserve = (SOLVERS[m] if isinstance(m, str) and (m in SOLVERS or _unknown(m)) else m for m in (main, quick, reserve))
        self.log: list[dict[str, Any]] = []

    def solve(self, problem: ProblemIR, *, seconds: float, seed: int = 0) -> dict[str, Any]:
        import multiprocessing as mp
        t0 = time.perf_counter()
        p = _linear(problem)
        if not 0 < seconds <= 24 * 3600:
            raise ValidationError("the deadline must be between 0 seconds and one day")
        end = t0 + seconds
        steps, best = [], None

        def consider(step, out):
            nonlocal best
            c = certify(p, out) if out.x else None
            steps.append({"step": step, "at": time.perf_counter() - t0, "result": out.status if c is None else "breaks the rules" if not c["feasible"] else "valid"})
            if c and c["feasible"] and (best is None or _worse(p, c["objective"], best[1]["objective"]) < 0 or c["optimal"] and not best[1]["optimal"]):
                best = step, c, out.x

        room = seconds - self.reserve
        if self.quick is not None and room > 0:
            try:
                consider("quick", self.quick(p, seconds=max(0.02, room / 2), seed=seed))
            except SansqritError as exc:
                steps.append({"step": "quick", "at": time.perf_counter() - t0, "result": f"{type(exc).__name__}: {exc}"})
        left = end - self.reserve - time.perf_counter()
        if left > 0 and not (best and best[1]["optimal"]):
            ctx = mp.get_context("spawn")
            here, there = ctx.Pipe(duplex=False)
            job = ctx.Process(target=_worker, args=(self.main, p.to_dict(), left, seed, there), daemon=True)
            job.start()
            there.close()
            try:
                if here.poll(max(0.0, end - self.reserve - time.perf_counter())):
                    kind, value = here.recv()
                    if kind == "ok":
                        consider("main", value)
                    else:
                        steps.append({"step": "main", "at": time.perf_counter() - t0, "result": value})
                else:
                    steps.append({"step": "main", "at": time.perf_counter() - t0, "result": "stopped at the deadline"})
            except EOFError:
                steps.append({"step": "main", "at": time.perf_counter() - t0, "result": "the process ended without an answer"})
            finally:
                here.close()
                if job.is_alive():
                    job.kill()
        took = time.perf_counter() - t0
        row = {"deadline": seconds, "seconds": took, "missed": best is None or took > seconds, "used": best[0] if best else None, "steps": steps}
        self.log.append(row)
        if best is None:
            raise DeadlineError(f"no valid answer within {seconds:g} s", details={"steps": steps, "seconds": took})
        if took > seconds:
            raise DeadlineError(f"the answer came after {took:.3g} s, later than the deadline of {seconds:g} s", details={"steps": steps, "seconds": took})
        return {"solution": best[2], **{k: best[1][k] for k in ("objective", "optimal", "bound", "gap", "basis")}, "used": best[0], "fallback": best[0] == "quick" and not best[1]["optimal"], "seconds": took, "deadline": seconds, "steps": steps}

    def report(self) -> dict[str, Any]:
        """Deadline misses and the latency that was measured."""
        if not self.log:
            return {"requests": 0, "missed": 0}
        t = np.array([r["seconds"] for r in self.log])
        return {"requests": len(t), "missed": sum(r["missed"] for r in self.log), "fallbacks": sum(r["used"] == "quick" for r in self.log),
                "seconds": {f"p{q}": float(np.quantile(t, q / 100)) for q in (50, 95, 99)} | {"max": float(t.max())}}


def solve_before(problem: ProblemIR, *, seconds: float, main: str | Solver = "highs", quick: str | Solver | None = "dive", seed: int = 0) -> dict[str, Any]:
    """One problem under one deadline; see DeadlineRouter."""
    return DeadlineRouter(main=main, quick=quick).solve(problem, seconds=seconds, seed=seed)


# ------------------------------------------------------------------ repair
def repair(problem: ProblemIR, proposed: Mapping[str, float], *, pins: Mapping[str, float] | None = None, weights: Mapping[str, float] | None = None, seconds: float = 10.0) -> dict[str, Any]:
    """The valid plan closest to a proposed one, for whole-number and continuous variables.

    ``pins`` are decisions of a person that must stay; ``weights`` say how much it matters to keep each value. Among plans at the
    same distance the one with the best objective is chosen. The report lists the broken rules before and after.
    """
    p = _linear(problem)
    pins, weights = dict(pins or {}), dict(weights or {})
    if set(proposed) != set(p.names) or any(not math.isfinite(v) for v in proposed.values()):
        raise ValidationError("the proposed plan needs one finite value for every variable")
    if (set(pins) | set(weights)) - set(p.names) or any(not math.isfinite(w) or w < 0 for w in weights.values()) or any(not math.isfinite(v) for v in pins.values()):
        raise ValidationError("pins and weights must name variables of the problem; weights are at least 0")
    before = p.check(proposed)
    q = _copy(p)
    taken = {*q.variables, *(c.name for c in q.constraints)}
    mark = next(m for m in (f"_repair{k}_" for k in range(10 ** 6)) if not any(t.startswith(m) for t in taken))
    distance: dict[str, float] = {}
    for v in p.names:
        x, w = p.variables[v], float(weights.get(v, 1.0))
        if v in pins:
            if not x.lb - TOL <= pins[v] <= x.ub + TOL or x.vtype != CONTINUOUS and abs(pins[v] - round(pins[v])) > TOL:
                return {"status": "infeasible", "solution": None, "reason": f"the pinned value of {v} is outside its own limits", "before": before.violations}
            q.add_constraint(f"{mark}pin_{v}", {v: 1.0}, "==", float(pins[v]))
            continue
        d = q.add_variable(f"{mark}{v}", lb=0.0)
        q.add_constraint(f"{mark}up_{v}", {v: 1.0, d: -1.0}, "<=", float(proposed[v]))
        q.add_constraint(f"{mark}down_{v}", {v: 1.0, d: 1.0}, ">=", float(proposed[v]))
        distance[d] = w
    t0 = time.perf_counter()
    q.sense = "min"
    q.set_objective(distance)
    first = solve_highs_model(q, seconds=seconds)
    if not first.ok:
        return {"status": first.status, "solution": None, "reason": "no valid plan exists with these pins" if first.status == "infeasible" else "out of time", "before": before.violations}
    out, proven = first, first.status == "optimal"
    left = seconds - (time.perf_counter() - t0)
    if proven and left > 0.01:
        q.add_constraint(f"{mark}distance", distance, "<=", first.objective + 1e-7 * max(1.0, first.objective))
        q.sense = p.sense
        q.set_objective(p.linear, constant=p.constant)
        second = solve_highs_model(q, seconds=left)
        out = second if second.ok and p.check({v: second.x[v] for v in p.names}).feasible else first
    x = {v: out.x[v] for v in p.names}
    after = p.check(x)
    if not after.feasible:
        raise SansqritError("the repaired plan failed the check", details={"violations": after.violations})
    changed = {v: {"from": proposed[v], "to": x[v]} for v in p.names if abs(x[v] - proposed[v]) > TOL}
    return {"status": "repaired" if changed else "unchanged", "solution": x, "changed": changed, "distance": sum(weights.get(v, 1.0) * abs(x[v] - proposed[v]) for v in p.names if v not in pins), "closest_proven": proven,
            "before": before.violations, "after": after.violations, "feasible_before": before.feasible, "feasible_after": True, "objective_before": before.objective, "objective_after": after.objective}


# ------------------------------------------------------------------ starting from a previous plan
def improve(problem: ProblemIR, start: Mapping[str, float], *, rounds: int = 20, free: float = 0.3, seconds: float = 10.0, seed: int = 0, hints: Sequence[str] = ()) -> dict[str, Any]:
    """Improve a valid plan by solving small parts of the problem again (large neighbourhood search).

    Each round frees a share of the variables, chosen around a random rule or, first, around ``hints``, and keeps the others. The
    value never gets worse. ``history`` has the value after each round, so runs from different starts can be compared.
    """
    p = _linear(problem)
    if not 0 <= rounds <= 10_000 or not 0 < free <= 1 or seconds <= 0:
        raise ValidationError("settings out of range")
    if not p.check(start).feasible:
        raise ValidationError("the start breaks a rule; use repair() first")
    rng, t0 = np.random.default_rng(seed), time.perf_counter()
    x, history = {v: float(start[v]) for v in p.names}, [p.objective_value(start)]
    size = max(1, math.ceil(free * p.n_variables))
    rules = [list(c.coeffs) for c in p.constraints if c.coeffs]
    names = np.array(p.names, dtype=object)
    for k in range(rounds):
        left = seconds - (time.perf_counter() - t0)
        if left <= 0:
            break
        chosen: dict[str, None] = dict.fromkeys(hints) if k == 0 else {}
        while rules and len(chosen) < size and rng.random() < 0.9:
            chosen.update(dict.fromkeys(rules[rng.integers(len(rules))]))
        chosen.update(dict.fromkeys(rng.permutation(names)[:size]) if len(chosen) < size else {})
        keep = set(p.names) - set(list(chosen)[:max(size, len(hints) if k == 0 else 0)])
        part = _copy(p)
        for v in keep:
            part.variables[v].lb = part.variables[v].ub = x[v]
        out = solve_highs_model(part, seconds=left)
        if out.x and p.check(out.x).feasible and _worse(p, p.objective_value(out.x), history[-1]) < 0:
            x = {v: out.x[v] for v in p.names}
        history.append(p.objective_value(x))
    return {"solution": x, "objective": history[-1], "history": history, "rounds": len(history) - 1, "seconds": time.perf_counter() - t0}


def warm_start(problem: ProblemIR, previous: Mapping[str, float], *, rounds: int = 10, free: float = 0.3, seconds: float = 20.0, seed: int = 0) -> dict[str, Any]:
    """Solve a changed problem from the previous plan and from nothing, with the same number of rounds, and compare.

    Variables that the previous plan does not know start at the value closest to 0. The cold run starts from ``dive``.
    """
    p = _linear(problem)
    t0 = time.perf_counter()
    guess = {v: float(previous.get(v, min(max(0.0, x.lb), x.ub))) for v, x in p.variables.items()}
    fixed = repair(p, guess, seconds=seconds)
    if fixed["solution"] is None:
        raise ValidationError(f"no valid plan was found from the previous one: {fixed['reason']}")
    warm = improve(p, fixed["solution"], rounds=rounds, free=free, seconds=seconds, seed=seed)
    warm_seconds, t1 = time.perf_counter() - t0, time.perf_counter()
    first = dive(p, seconds=seconds)
    cold = improve(p, first.x, rounds=rounds, free=free, seconds=seconds, seed=seed) if first.x else None
    bound = first.bound
    gap = (lambda v: None if bound is None or v is None else max(0.0, _worse(p, v, bound) / max(1.0, abs(v))))
    c = cold["objective"] if cold else None
    return {"solution": warm["solution"], "warm": {"objective": warm["objective"], "history": warm["history"], "seconds": warm_seconds, "gap_to_relaxation": gap(warm["objective"]), "changed_by_repair": len(fixed["changed"])},
            "cold": {"objective": c, "history": cold["history"] if cold else [], "seconds": time.perf_counter() - t1, "gap_to_relaxation": gap(c)},
            "better": "warm" if cold is None or _worse(p, warm["objective"], c) < -TOL else "cold" if _worse(p, warm["objective"], c) > TOL else "equal"}


def reoptimize(old: ProblemIR, plan: Mapping[str, float], new: ProblemIR, *, rounds: int = 5, free: float = 0.25, seconds: float = 20.0, seed: int = 0, compare: bool = True) -> dict[str, Any]:
    """Adapt a plan after some data changed, working around what changed, and optionally compare with a full solution."""
    a, b = _linear(old), _linear(new)
    if a.sense != b.sense:
        raise ValidationError("both problems must have the same sense")
    before = {c.name: (c.coeffs, c.sense, c.rhs) for c in a.constraints}
    after = {c.name: (c.coeffs, c.sense, c.rhs) for c in b.constraints}
    if len(before) != len(a.constraints) or len(after) != len(b.constraints):
        raise ValidationError("constraints need different names")
    rules = [n for n in after if before.get(n) != after[n]] + [n for n in before if n not in after]
    touched = {v: None for v in b.names if v not in a.variables or a.linear.get(v, 0) != b.linear.get(v, 0) or vars(a.variables[v]) != vars(b.variables[v])}
    for n in rules:
        touched.update({v: None for v in (after.get(n) or before[n])[0] if v in b.variables})
    t0 = time.perf_counter()
    guess = {v: float(plan.get(v, min(max(0.0, x.lb), x.ub))) for v, x in b.variables.items()}
    if not touched and b.check(guess).feasible:
        out = {"solution": guess, "objective": b.objective_value(guess), "rounds": 0, "history": [b.objective_value(guess)]}
    else:
        fixed = repair(b, guess, seconds=seconds)
        if fixed["solution"] is None:
            raise ValidationError(f"the plan cannot be adapted: {fixed['reason']}")
        out = improve(b, fixed["solution"], rounds=rounds, free=free, seconds=seconds, seed=seed, hints=list(touched))
    took = time.perf_counter() - t0
    r = {"solution": out["solution"], "objective": out["objective"], "seconds": took, "changed_rules": rules, "touched_variables": len(touched), "moved": [v for v in b.names if v in plan and abs(out["solution"][v] - plan[v]) > TOL]}
    if compare:
        t1 = time.perf_counter()
        full = solve_highs_model(b, seconds=seconds)
        c = certify(b, full) if full.x else {"objective": None, "optimal": False}
        r["full"] = {"objective": c["objective"], "optimal": c["optimal"], "seconds": time.perf_counter() - t1}
        r["loss"] = None if c["objective"] is None else _worse(b, out["objective"], c["objective"]) / max(1.0, abs(c["objective"]))
    return r


# ------------------------------------------------------------------ decomposition
def decompose(problem: ProblemIR, blocks: Mapping[str, Sequence[str]], *, rounds: int = 60, seconds: float = 60.0, solver: Solver | None = None, compare: bool = False) -> dict[str, Any]:
    """Solve a problem in blocks that share some rules, and join the parts into one checked plan.

    ``blocks`` divides the variables. Rules within one block stay in its subproblem; for the others a price is adjusted round by
    round (Lagrangian relaxation with subgradients). The prices prove a bound, so ``loss_at_most`` limits what the division can
    have cost, even without solving the whole. With ``compare`` the whole is solved too and the actual ``loss`` is given.
    ``solver`` solves the blocks; the bound uses the bound it reports, and is left out if there is none.
    """
    p, t0 = _linear(problem), time.perf_counter()
    owner = {v: b for b, names in blocks.items() for v in names}
    if len(owner) != sum(len(b) for b in blocks.values()) or set(owner) != set(p.names):
        raise ValidationError("the blocks must contain every variable exactly once")
    if not 1 <= rounds <= 10_000 or not seconds > 0:
        raise ValidationError("settings out of range")
    solve = solver or solve_highs_model
    linking = [c for c in p.constraints if len({owner[v] for v in c.coeffs}) > 1]
    sign = 1.0 if p.sense == "min" else -1.0

    def part(b, prices):
        q = ProblemIR(f"{p.name}:{b}", sense="min")
        for v in blocks[b]:
            x = p.variables[v]
            q.add_variable(v, lb=x.lb, ub=x.ub, vtype=x.vtype)
        cost = {v: sign * p.linear.get(v, 0.0) for v in blocks[b]}
        for c, y in zip(linking, prices):
            for v, a in c.coeffs.items():
                if owner[v] == b:
                    cost[v] += y * a if c.sense != ">=" else -y * a
        q.set_objective(cost)
        for c in p.constraints:
            if c.coeffs and owner[next(iter(c.coeffs))] == b and c not in linking:
                q.add_constraint(c.name, c.coeffs, c.sense, c.rhs)
        return q

    prices = np.zeros(len(linking))
    size = np.array([math.sqrt(sum(a * a for a in c.coeffs.values())) or 1.0 for c in linking])
    best, bound, step, stale, history = None, -math.inf, 1.0, 0, []
    for k in range(rounds):
        x, total = {}, sign * p.constant - sum(y * (c.rhs if c.sense != ">=" else -c.rhs) for c, y in zip(linking, prices))
        for b in blocks:
            out = solve(part(b, prices), seconds=max(0.05, seconds - (time.perf_counter() - t0)), seed=k)
            if out.status == "infeasible":
                return {"status": "infeasible", "solution": None, "reason": f"block {b!r} has no valid plan on its own"}
            if not out.x:
                raise ResourceLimitExceeded(f"block {b!r} was not solved; a variable without an upper limit or too little time can be the reason")
            x |= out.x
            total += -math.inf if out.bound is None else out.bound
        improved = total > bound + 1e-9 * max(1.0, abs(total))
        bound, stale = max(bound, total), 0 if improved else stale + 1
        broken = np.array([(c.activity(x) - c.rhs) * (1 if c.sense != ">=" else -1) for c in linking])
        if k % 5 == 0 or k == rounds - 1 or (broken <= TOL).all():
            left = seconds - (time.perf_counter() - t0)
            joined = repair(p, x, seconds=max(0.1, left / 4))
            if joined["solution"] is None and joined["status"] == "infeasible":
                return {"status": "infeasible", "solution": None, "reason": "the whole problem has no valid plan"}
            if joined["solution"] is not None and (best is None or _worse(p, joined["objective_after"], best[0]) < 0):
                best = joined["objective_after"], joined["solution"], len(joined["changed"])
        history.append(sign * bound)
        gap = math.inf if best is None else sign * best[0] - bound
        if gap <= TOL * max(1.0, abs(bound)) or not linking or time.perf_counter() - t0 > seconds:
            break
        if stale >= 4:
            step, stale = step / 2, 0
        norm = float((broken / size) @ (broken / size)) if len(broken) else 0.0
        if norm == 0:
            break
        target = max(gap if math.isfinite(gap) else 0.0, 1e-3 * max(1.0, abs(total)))
        prices = prices + step * target / norm * broken / size ** 2
        prices = np.array([y if c.sense == "==" else max(0.0, y) for c, y in zip(linking, prices)])
    if best is None:
        raise ResourceLimitExceeded("no valid plan was put together in time")
    known = math.isfinite(bound)
    check = p.check(best[1])
    r = {"status": "feasible", "solution": best[1], "objective": best[0], "feasible": check.feasible, "bound": sign * bound if known else None, "loss_at_most": max(0.0, (sign * best[0] - bound) / max(1.0, abs(best[0]))) if known else None,
         "blocks": len(blocks), "linking_rules": len(linking), "changed_when_joined": best[2], "rounds": len(history), "history": history if known else [], "seconds": time.perf_counter() - t0}
    if known and r["loss_at_most"] <= TOL:
        r["status"] = "optimal"
    if compare:
        full = solve_highs_model(p, seconds=seconds)
        c = certify(p, full) if full.x else {"objective": None, "optimal": False}
        r["whole"] = {"objective": c["objective"], "optimal": c["optimal"], "seconds": full.runtime}
        r["loss"] = None if c["objective"] is None else _worse(p, best[0], c["objective"]) / max(1.0, abs(c["objective"]))
    return r


__all__ = ["DeadlineError", "dual_bound", "certify", "SOLVERS", "solve_highs_model", "solve_cpsat_model", "dive", "solve_annealing_model", "Tournament", "tournament", "DeadlineRouter", "solve_before", "repair", "improve", "warm_start",
           "reoptimize", "decompose"]
