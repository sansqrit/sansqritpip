"""Industry studies: a QUBO method against the established classical method, on instances it was not tuned on.

    from sansqrit.industry_a25 import study
    print(study("IND-062").text())

Each case (see ``CASES``) generates random instances of one planning problem, states it as an integer program, and measures
the result in the terms of the business: unsettled value, peak load, restoration time and so on. ``study`` works in two steps:

1. The penalty weight of the QUBO is chosen on tuning instances.
2. Both methods solve new instances from other seeds. Every answer is checked against the original constraints, and the report
   gives the measures, violations, end-to-end times, their cost at a stated price, and bootstrap intervals over the instances.
   Averages of the measures cover the instances in which both answers keep every rule.

The QUBO is solved by simulated annealing on a classical computer, or by simulated QAOA if it is small and this is asked for.
The instances are generated, small and not data of any company; the results show how the methods compare on them, and no more.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

import numpy as np

from .errors import FeatureNotAvailableError, ResourceLimitExceeded, SolverUnavailableError, ValidationError
from .problem.ir import ProblemIR

PENALTIES = (0.05, 0.15, 0.5, 1.5)
TUNING_SEED, HELD_OUT_SEED = 1_000, 9_000_000


# ------------------------------------------------------------------ models
class Expr:
    """A linear expression over binary variables."""

    __slots__ = ("c", "k")

    def __init__(self, c: Mapping[str, float] | None = None, k: float = 0.0):
        self.c, self.k = dict(c or {}), k

    def __add__(self, other):
        if not isinstance(other, Expr):
            return Expr(self.c, self.k + other)
        c = dict(self.c)
        for v, a in other.c.items():
            c[v] = c.get(v, 0) + a
        return Expr(c, self.k + other.k)

    __radd__ = __add__

    def __mul__(self, a: float):
        return Expr({v: b * a for v, b in self.c.items()}, self.k * a)

    __rmul__ = __mul__

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return -self + other

    def value(self, x: Mapping[str, float]) -> float:
        return self.k + sum(a * x[v] for v, a in self.c.items())


class Model:
    """Collects binary variables, constraints with whole coefficients and a linear or quadratic objective."""

    def __init__(self, sense: str = "min"):
        self.p, self._n = ProblemIR("study", sense=sense), 0
        self.linear, self.quadratic = Expr(), {}

    def bit(self, name: str) -> Expr:
        self.p.add_variable(name, lb=0, ub=1, vtype="binary")
        return Expr({name: 1})

    def whole(self, name: str, top: int) -> Expr:
        """A whole number from 0 to ``top`` in binary digits; the last digit is shortened so that ``top`` is the largest value."""
        out, left, weight, k = Expr(), int(top), 1, 0
        while left > 0:
            w = min(weight, left)
            out = out + self.bit(f"{name}.{k}") * w
            left, weight, k = left - w, weight * 2, k + 1
        return out

    def add(self, expr: Expr, sense: str, rhs: float = 0) -> None:
        self._n += 1
        c = {v: a for v, a in expr.c.items() if a}
        if c:
            self.p.add_constraint(f"c{self._n}", c, sense, rhs - expr.k)
        elif not {"<=": expr.k <= rhs, ">=": expr.k >= rhs, "==": expr.k == rhs}[sense]:
            raise ValidationError("a constraint without variables does not hold")

    def cost(self, expr: Expr) -> None:
        self.linear = self.linear + expr

    def cost_product(self, a: Expr, b: Expr, weight: float) -> None:
        """Add weight * a * b."""
        for v, p in a.c.items():
            for w, q in b.c.items():
                if v == w:
                    self.linear = self.linear + Expr({v: weight * p * q})
                else:
                    key = (min(v, w), max(v, w))
                    self.quadratic[key] = self.quadratic.get(key, 0) + weight * p * q
        self.linear = self.linear + (a - a.k) * (weight * b.k) + (b - b.k) * (weight * a.k) + weight * a.k * b.k

    def problem(self) -> ProblemIR:
        self.p.set_objective({v: float(a) for v, a in self.linear.c.items() if a}, {k: float(a) for k, a in self.quadratic.items() if a}, constant=float(self.linear.k))
        return self.p


@dataclass
class Instance:
    """One generated problem. ``measure`` turns an assignment of the variables into business measures; the first one is optimised."""

    data: dict[str, Any]
    problem: ProblemIR
    measure: Callable[[Mapping[str, float]], dict[str, float]]
    baseline: Callable[[], tuple[dict[str, float], int]] | None = None  # measures and number of violated rules, from a method with its own model
    polish: Callable[[Mapping[str, float]], dict[str, float]] | None = None  # continuous part of a hybrid method


@dataclass(frozen=True)
class Case:
    id: str
    title: str
    measures: tuple[str, ...]
    better: str  # "low" or "high", for the first measure
    baseline: str
    generate: Callable[[np.random.Generator], Instance]
    method: str = "QUBO"


CASES: dict[str, Case] = {}


def case(id: str, title: str, measures: str, better: str, baseline: str, method: str = "QUBO"):
    def register(f):
        CASES[id] = Case(id, title, tuple(measures.split(", ")), better, baseline, f, method)
        return f
    return register


# ------------------------------------------------------------------ solvers
def linearised(p: ProblemIR) -> ProblemIR:
    """The same problem with a new variable for each product of two binary variables."""
    if not p.quadratic:
        return p
    out = ProblemIR.from_dict(p.to_dict())
    linear, sign = dict(p.linear), 1 if p.sense == "min" else -1
    for k, ((a, b), c) in enumerate(p.quadratic.items()):
        w = out.add_variable(f"product.{k}", lb=0, ub=1)
        linear[w] = c
        if sign * c > 0:
            out.add_constraint(f"product.{k}", {a: 1, b: 1, w: -1}, "<=", 1)
        else:
            out.add_constraint(f"product.{k}.a", {w: 1, a: -1}, "<=", 0)
            out.add_constraint(f"product.{k}.b", {w: 1, b: -1}, "<=", 0)
    out.set_objective(linear, constant=p.constant)
    return out


def solve_milp(p: ProblemIR) -> dict[str, float]:
    from .solvers.highs import solve_highs
    r = solve_highs(linearised(p))
    if r.status != "optimal":
        raise ValidationError(f"HiGHS returned {r.status}")
    return {v: float(round(r.x[v])) for v in p.names}


def solve_cpsat(p: ProblemIR, *, seconds: float = 30.0) -> dict[str, float]:
    """The same model for OR-Tools CP-SAT. Objective coefficients are used with six decimals."""
    try:
        from ortools.sat.python import cp_model
    except ImportError as exc:
        raise SolverUnavailableError('this baseline needs OR-Tools: pip install "sansqrit[ortools]"') from exc
    m = cp_model.CpModel()
    x = {v: m.new_bool_var(v) for v in p.names}
    for c in p.constraints:
        e = sum(int(round(a)) * x[v] for v, a in c.coeffs.items())
        r = int(round(c.rhs))
        m.add(e <= r if c.sense == "<=" else e >= r if c.sense == ">=" else e == r)
    terms = [int(round(a * 1e6)) * x[v] for v, a in p.linear.items()]
    for k, ((a, b), w) in enumerate(p.quadratic.items()):
        y = m.new_bool_var(f"product.{k}")
        m.add_multiplication_equality(y, [x[a], x[b]])
        terms.append(int(round(w * 1e6)) * y)
    (m.minimize if p.sense == "min" else m.maximize)(sum(terms))
    s = cp_model.CpSolver()
    s.parameters.max_time_in_seconds, s.parameters.num_workers, s.parameters.random_seed = seconds, 1, 0
    if s.solve(m) != cp_model.OPTIMAL:
        raise ValidationError("CP-SAT did not prove an optimum within the time limit")
    return {v: float(s.value(y)) for v, y in x.items()}


def anneal(Q: np.ndarray, *, sweeps: int = 300, replicas: int = 48, hot: float = 1.0, cold: float = 0.01, seed: int = 0) -> np.ndarray:
    """Final states of independent annealing runs, one per row, for the energy x^T Q x with upper triangular Q."""
    n = len(Q)
    rng = np.random.default_rng(seed)
    diag, S = np.diag(Q).copy(), Q + Q.T
    np.fill_diagonal(S, 0)
    x = rng.integers(0, 2, (replicas, n)).astype(float)
    f = x @ S
    size = np.abs(S).sum(1) / 2 + np.abs(diag)
    t0, t1 = hot * float(np.median(size)) + 1e-12, cold * float(np.min(np.abs(Q[Q != 0]))) + 1e-12
    best, energy = x.copy(), np.einsum("ri,ij,rj->r", x, Q, x)
    low = energy.copy()
    for t in np.geomspace(max(t0, t1), t1, sweeps):
        u = np.log(rng.random((n, replicas)))
        for i in rng.permutation(n):
            step = 1 - 2 * x[:, i]
            d = step * (diag[i] + f[:, i])
            go = np.flatnonzero(-d >= t * u[i])
            if len(go):
                x[go, i] += step[go]
                f[go] += step[go, None] * S[i]
                energy[go] += d[go]
        better = energy < low - 1e-12
        best[better], low[better] = x[better], energy[better]
    return best


def descend_feasible(p: ProblemIR, states: list[dict[str, float]]) -> tuple[dict[str, float], bool]:
    """The best state that keeps every constraint; without one, the state with the smallest violation."""
    sign, best, least = 1 if p.sense == "min" else -1, None, None
    for x in states:
        broken = sum(c.violation(x) for c in p.constraints)
        v = sign * p.objective_value(x)
        if broken <= 1e-9 and (best is None or v < best[0]):
            best = (v, x)
        if least is None or (broken, v) < least[0]:
            least = ((broken, v), x)
    return (best[1], True) if best else (least[1], False)


def solve_annealing(p: ProblemIR, *, penalty: float, seed: int = 0, sweeps: int = 300, replicas: int = 48) -> tuple[dict[str, float], bool, int]:
    q = p.to_qubo(penalty=penalty * _scale(p))
    unique = {tuple(row): None for row in anneal(q.Q, sweeps=sweeps, replicas=replicas, seed=seed)}
    x, ok = descend_feasible(p, [q.decode(row) for row in unique])
    return x, ok, q.n


def solve_qaoa(p: ProblemIR, *, penalty: float, seed: int = 0, shots: int = 1024, layers: int = 2, max_qubits: int = 14) -> tuple[dict[str, float], bool, int]:
    """Simulated QAOA; the best feasible one of the sampled bit strings is taken."""
    from .quantum.variational import qaoa
    q = p.to_qubo(penalty=penalty * _scale(p))
    if q.n > max_qubits:
        raise ResourceLimitExceeded(f"QAOA would need {q.n} qubits, the limit is {max_qubits}")
    r = qaoa(q.to_pauli_sum(), layers, shots=shots, seed=seed, restarts=1, bit_cost=lambda b: q.energy([int(ch) for ch in reversed(b)]))
    seen = [[int(ch) for ch in reversed(b)] for b in {r.best_bitstring, *getattr(r, "counts", {})}]
    x, ok = descend_feasible(p, [q.decode(b) for b in seen])
    return x, ok, q.n


def _scale(p: ProblemIR) -> float:
    """Range of the objective: a penalty of 1 makes any violation cost more than the objective can gain."""
    return 1.0 + sum(abs(a) for a in p.linear.values()) + sum(abs(a) for a in p.quadratic.values())


def _baseline(c: Case, i: Instance) -> tuple[dict[str, float], int]:
    if i.baseline is not None:
        return i.baseline()
    x = (solve_cpsat if "CP-SAT" in c.baseline else solve_milp)(i.problem)
    return i.measure(x), sum(v.violation(x) > 1e-6 for v in i.problem.constraints)


# ------------------------------------------------------------------ studies
@dataclass
class Study:
    case: Case
    rows: list[dict[str, Any]]
    summary: dict[str, Any]
    settings: dict[str, Any] = field(default_factory=dict)

    def text(self) -> str:
        s, c = self.summary, self.case
        lines = [f"{c.id} {c.title}: {c.method} against {c.baseline}, {len(self.rows)} held-out instances, seeds from {self.settings['held_out_seed']}"]
        for m in c.measures:
            a, b = s["baseline"][m], s["candidate"][m]
            if a["mean"] is None:
                continue
            lines.append(f"  {m}: baseline {a['mean']:.4g} [{a['low']:.4g}, {a['high']:.4g}], {c.method} {b['mean']:.4g} [{b['low']:.4g}, {b['high']:.4g}]")
        g = s["gap"]
        lines.append(f"  gap in {c.measures[0]}: {g['mean']:+.2%} [{g['low']:+.2%}, {g['high']:+.2%}]" if g["mean"] is not None else "  no feasible answer to compare")
        lines.append(f"  answers that keep every rule: baseline {s['feasible']['baseline']}/{len(self.rows)}, {c.method} {s['feasible']['candidate']}/{len(self.rows)}")
        lines.append(f"  mean seconds end to end: baseline {s['seconds']['baseline']:.3g}, {c.method} {s['seconds']['candidate']:.3g}; cost per answer at {self.settings['price_per_hour']} per hour: {s['cost']['baseline']:.2g} and {s['cost']['candidate']:.2g}")
        lines.append(f"  verdict: {s['verdict']}. Generated instances; no quantum computer was used.")
        return "\n".join(lines)


def _interval(values, seed: int = 0) -> dict[str, float | None]:
    """Mean with a 95 percent bootstrap interval over the instances."""
    v = np.asarray(values, dtype=float)
    if not len(v):
        return {"mean": None, "low": None, "high": None}
    means = v[np.random.default_rng(seed).integers(0, len(v), (2000, len(v)))].mean(1)
    return {"mean": float(v.mean()), "low": float(np.quantile(means, 0.025)), "high": float(np.quantile(means, 0.975))}


def _gap(better: str, base: float, value: float) -> float:
    """Relative loss against the baseline; positive if the baseline is better."""
    d = value - base if better == "low" else base - value
    return 0.0 if abs(d) < 1e-9 else d / max(abs(base), 1e-9 if base else 1.0)


def study(id: str, *, instances: int = 10, tuning: int = 3, method: str = "annealing", sweeps: int = 300, replicas: int = 48, price_per_hour: float = 0.10, seed: int = 0) -> Study:
    """Tune the penalty on ``tuning`` instances, then compare both methods on ``instances`` new ones.

    ``price_per_hour`` is an assumption for one computer core; the cost is this price times the measured time.
    """
    from . import industry_cases_a25  # noqa: F401  registers the cases
    if id not in CASES:
        raise ValidationError(f"there is no study {id!r}; choose from {sorted(CASES)}")
    if not 2 <= instances <= 200 or not 1 <= tuning <= 50 or not 1 <= sweeps <= 20_000 or not 1 <= replicas <= 2000 or not price_per_hour >= 0 or not 0 <= seed < 1000:
        raise ValidationError("settings out of range")
    if method not in ("annealing", "qaoa"):
        raise ValidationError("method must be 'annealing' or 'qaoa'")
    c = CASES[id]
    options = {"sweeps": sweeps, "replicas": replicas} if method == "annealing" else {}
    solve = solve_annealing if method == "annealing" else solve_qaoa

    def make(first, k):
        s = first + 1000 * seed + k
        return s, c.generate(np.random.default_rng(s))

    def candidate(i: Instance, penalty, s):
        x, ok, bits = solve(i.problem, penalty=penalty, seed=s, **options)
        return (i.polish(x) if i.polish and ok else i.measure(x)), sum(v.violation(x) > 1e-6 for v in i.problem.constraints), bits

    first = c.measures[0]
    scores, start = {}, time.perf_counter()
    trial = [make(TUNING_SEED, k) for k in range(tuning)]
    reference = [_baseline(c, i)[0][first] for _, i in trial]
    for penalty in PENALTIES:
        found = [candidate(i, penalty, s) for s, i in trial]
        scores[penalty] = float(np.mean([1.0 if broken else min(1.0, _gap(c.better, b, m[first])) for (m, broken, _), b in zip(found, reference)]))
    penalty = min(PENALTIES, key=lambda k: (scores[k], k))
    tuning_seconds = time.perf_counter() - start

    rows = []
    for k in range(instances):
        t0 = time.perf_counter()
        s, i = make(HELD_OUT_SEED, k)
        built = time.perf_counter() - t0
        t0 = time.perf_counter()
        base, base_broken = _baseline(c, i)
        t1 = time.perf_counter()
        got, broken, bits = candidate(i, penalty, s)
        t2 = time.perf_counter()
        rows.append({"seed": s, "baseline": base, "candidate": got, "baseline_violations": base_broken, "candidate_violations": broken, "variables": i.problem.n_variables, "constraints": len(i.problem.constraints),
                     "bits": bits, "gap": None if broken or base_broken else _gap(c.better, base[first], got[first]), "seconds": {"baseline": built + t1 - t0, "candidate": built + t2 - t1}})
    good = [r for r in rows if r["gap"] is not None]
    gap = _interval([r["gap"] for r in good])
    seconds = {k: float(np.mean([r["seconds"][k] for r in rows])) for k in ("baseline", "candidate")}
    if not good or len(good) < len(rows):
        verdict = f"the {c.method} method broke a rule in {sum(r['candidate_violations'] > 0 for r in rows)} of {len(rows)} instances"
    elif gap["low"] > 1e-9:
        verdict = "the baseline is better"
    elif gap["high"] < -1e-9:
        verdict = f"the {c.method} method is better than this baseline"
    else:
        verdict = "no difference in quality was found"
    if seconds["candidate"] > seconds["baseline"]:
        verdict += f"; the {c.method} method is slower"
    summary = {**{side: {m: _interval([r[side][m] for r in good]) for m in c.measures} for side in ("baseline", "candidate")}, "gap": gap,
               "feasible": {side: sum(r[f"{side}_violations"] == 0 for r in rows) for side in ("baseline", "candidate")}, "seconds": seconds, "tuning_seconds": tuning_seconds,
               "cost": {k: v / 3600 * price_per_hour for k, v in seconds.items()}, "verdict": verdict}
    return Study(c, rows, summary, {"tuning_seed": TUNING_SEED + 1000 * seed, "held_out_seed": HELD_OUT_SEED + 1000 * seed, "tuning_instances": tuning, "penalty": penalty, "penalty_scores": scores, "method": method,
                                    "price_per_hour": price_per_hour, **options})


def list_studies() -> list[dict[str, Any]]:
    from . import industry_cases_a25  # noqa: F401
    return [{"id": c.id, "title": c.title, "measures": list(c.measures), "better": c.better, "method": c.method, "baseline": c.baseline} for c in sorted(CASES.values(), key=lambda c: c.id)]


__all__ = ["Expr", "Model", "Instance", "Case", "CASES", "Study", "study", "list_studies", "anneal", "solve_annealing", "solve_qaoa", "solve_milp", "solve_cpsat", "linearised", "descend_feasible"]
