"""Problem IR: a solver-neutral description of an optimisation problem (FP-16, G-04, G-15).

The Problem IR describes the *business* problem (variables, objective,
constraints with a hard/soft flag). It is kept separate from the Circuit IR,
which describes a quantum program. Transforms connect them:

    ProblemIR --to_qubo()--> QUBO --to_ising()--> Ising --qaoa--> CircuitIR

Decoded solutions are always checked against the original ProblemIR with
:meth:`ProblemIR.check`, so a QUBO penalty can never hide a broken constraint.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from ..errors import ValidationError

CONTINUOUS = "continuous"
INTEGER = "integer"
BINARY = "binary"
_VTYPES = {CONTINUOUS, INTEGER, BINARY}
_SENSES = {"<=", ">=", "=="}


@dataclass
class Variable:
    name: str
    lb: float = 0.0
    ub: float = math.inf
    vtype: str = CONTINUOUS

    def __post_init__(self) -> None:
        if self.vtype not in _VTYPES:
            raise ValidationError(f"variable {self.name!r}: vtype must be one of {sorted(_VTYPES)}")
        if self.vtype == BINARY:
            self.lb, self.ub = 0.0, 1.0
        if self.lb > self.ub:
            raise ValidationError(f"variable {self.name!r}: lower bound {self.lb} exceeds upper bound {self.ub}")


@dataclass
class Constraint:
    """sum(coeffs[v] * v) <sense> rhs. Soft constraints are penalised with ``weight`` per unit violation."""

    name: str
    coeffs: dict[str, float]
    sense: str
    rhs: float
    hard: bool = True
    weight: float = 1.0

    def __post_init__(self) -> None:
        if self.sense not in _SENSES:
            raise ValidationError(f"constraint {self.name!r}: sense must be one of {sorted(_SENSES)}")

    def activity(self, x: Mapping[str, float]) -> float:
        return float(sum(c * x.get(v, 0.0) for v, c in self.coeffs.items()))

    def violation(self, x: Mapping[str, float]) -> float:
        a = self.activity(x)
        if self.sense == "<=":
            return max(0.0, a - self.rhs)
        if self.sense == ">=":
            return max(0.0, self.rhs - a)
        return abs(a - self.rhs)


@dataclass
class CheckReport:
    feasible: bool
    objective: float
    violations: list[dict[str, Any]] = field(default_factory=list)
    soft_penalty: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {"feasible": self.feasible, "objective": self.objective,
                "violations": self.violations, "soft_penalty": self.soft_penalty}


class ProblemIR:
    """Linear or quadratic, continuous or mixed-integer optimisation problem.

    >>> p = ProblemIR("knapsack", sense="max")
    >>> for i in range(3): p.add_variable(f"x{i}", vtype="binary")
    >>> p.set_objective({"x0": 6, "x1": 5, "x2": 4})
    >>> p.add_constraint("cap", {"x0": 3, "x1": 2, "x2": 2}, "<=", 4)
    """

    SCHEMA = "sansqrit.problem_ir/1"

    def __init__(self, name: str = "problem", *, sense: str = "min") -> None:
        if sense not in {"min", "max"}:
            raise ValidationError("sense must be 'min' or 'max'")
        self.name = name
        self.sense = sense
        self.variables: dict[str, Variable] = {}
        self.linear: dict[str, float] = {}
        self.quadratic: dict[tuple[str, str], float] = {}
        self.constant: float = 0.0
        self.constraints: list[Constraint] = []
        self.metadata: dict[str, Any] = {}

    # ----------------------------------------------------------------- build
    def add_variable(self, name: str, *, lb: float = 0.0, ub: float = math.inf, vtype: str = CONTINUOUS) -> str:
        if name in self.variables:
            raise ValidationError(f"duplicate variable {name!r}")
        lb, ub = float(lb), float(ub)
        if math.isnan(lb) or math.isnan(ub):
            raise ValidationError(f"variable {name!r}: bounds must not be NaN", code="SQ-203")
        if lb > ub:
            raise ValidationError(f"variable {name!r}: lower bound {lb} is above upper bound {ub}", code="SQ-203")
        self.variables[name] = Variable(name, lb, ub, vtype)
        return name

    def add_variables(self, names: Iterable[str], **kwargs: Any) -> list[str]:
        return [self.add_variable(n, **kwargs) for n in names]

    def set_objective(self, linear: Mapping[str, float] | None = None,
                      quadratic: Mapping[tuple[str, str], float] | None = None, constant: float = 0.0) -> None:
        self.linear = {}
        self.quadratic = {}
        for v, c in (linear or {}).items():
            self._require(v)
            self.linear[v] = self.linear.get(v, 0.0) + _finite(c, f"objective coefficient of {v!r}")
        for (a, b), c in (quadratic or {}).items():
            self._require(a); self._require(b)
            key = (a, b) if a <= b else (b, a)
            self.quadratic[key] = self.quadratic.get(key, 0.0) + _finite(c, f"objective coefficient of {a!r}*{b!r}")
        self.constant = _finite(constant, "objective constant")

    def add_constraint(self, name: str, coeffs: Mapping[str, float], sense: str, rhs: float, *,
                       hard: bool = True, weight: float = 1.0) -> Constraint:
        for v in coeffs:
            self._require(v)
        c = Constraint(name, {k: _finite(v, f"constraint {name!r} coefficient of {k!r}") for k, v in coeffs.items()},
                       sense, _finite(rhs, f"constraint {name!r} right-hand side"), hard,
                       _finite(weight, f"constraint {name!r} weight"))
        self.constraints.append(c)
        return c

    def _require(self, v: str) -> None:  # noqa: D401
        if v not in self.variables:
            raise ValidationError(f"unknown variable {v!r} in problem {self.name!r}")

    # ---------------------------------------------------------------- queries
    @property
    def n_variables(self) -> int:
        return len(self.variables)

    @property
    def names(self) -> list[str]:
        return list(self.variables)

    def is_linear(self) -> bool:
        return not any(abs(c) > 0 for c in self.quadratic.values())

    def is_binary(self) -> bool:
        return all(v.vtype == BINARY for v in self.variables.values())

    def has_integers(self) -> bool:
        return any(v.vtype in {INTEGER, BINARY} for v in self.variables.values())

    def objective_value(self, x: Mapping[str, float]) -> float:
        val = self.constant + sum(c * x.get(v, 0.0) for v, c in self.linear.items())
        val += sum(c * x.get(a, 0.0) * x.get(b, 0.0) for (a, b), c in self.quadratic.items())
        return float(val)

    def check(self, x: Mapping[str, float], *, tol: float = 1e-6) -> CheckReport:
        """Independent feasibility and objective check against the original problem."""
        violations: list[dict[str, Any]] = []
        for v in self.variables.values():
            val = x.get(v.name)
            if val is None:
                violations.append({"kind": "missing", "name": v.name})
                continue
            if not np.isfinite(val):
                violations.append({"kind":"nonfinite","name":v.name}); continue
            if val < v.lb - tol or val > v.ub + tol:
                violations.append({"kind": "bound", "name": v.name, "value": val, "lb": v.lb, "ub": v.ub})
            if v.vtype in {INTEGER, BINARY} and abs(val - round(val)) > tol:
                violations.append({"kind": "integrality", "name": v.name, "value": val})
        soft = 0.0
        for c in self.constraints:
            viol = c.violation(x)
            if viol > tol * max(1.0, abs(c.rhs)):
                if c.hard:
                    violations.append({"kind": "constraint", "name": c.name, "violation": viol})
                else:
                    soft += c.weight * viol
        return CheckReport(not violations, self.objective_value(x), violations, soft)

    # ------------------------------------------------------------- matrices
    def to_matrices(self) -> dict[str, Any]:
        """Dense matrices in the scipy.optimize convention (minimisation)."""
        names = self.names
        idx = {n: i for i, n in enumerate(names)}
        n = len(names)
        sign = 1.0 if self.sense == "min" else -1.0
        c = np.zeros(n)
        for v, coef in self.linear.items():
            c[idx[v]] = sign * coef
        A_ub, b_ub, A_eq, b_eq, ub_names, eq_names = [], [], [], [], [], []
        for con in self.constraints:
            if not con.hard:
                continue
            row = np.zeros(n)
            for v, coef in con.coeffs.items():
                row[idx[v]] = coef
            if con.sense == "<=":
                A_ub.append(row); b_ub.append(con.rhs); ub_names.append(con.name)
            elif con.sense == ">=":
                A_ub.append(-row); b_ub.append(-con.rhs); ub_names.append(con.name)
            else:
                A_eq.append(row); b_eq.append(con.rhs); eq_names.append(con.name)
        bounds = [(v.lb, None if math.isinf(v.ub) else v.ub) for v in self.variables.values()]
        integrality = np.array([0 if v.vtype == CONTINUOUS else 1 for v in self.variables.values()])
        return {"names": names, "c": c, "sign": sign,
                "A_ub": np.array(A_ub) if A_ub else None, "b_ub": np.array(b_ub) if b_ub else None,
                "A_eq": np.array(A_eq) if A_eq else None, "b_eq": np.array(b_eq) if b_eq else None,
                "ub_names": ub_names, "eq_names": eq_names, "bounds": bounds, "integrality": integrality}

    # ------------------------------------------------------------ transforms
    def to_qubo(self, penalty: float | None = None, *, slack: bool = True) -> "QUBO":
        from .qubo import problem_to_qubo
        return problem_to_qubo(self, penalty=penalty, slack=slack)

    # --------------------------------------------------------- serialisation
    def to_dict(self) -> dict[str, Any]:
        def _inf(x: float) -> Any:
            return None if math.isinf(x) else x
        return {
            "schema": self.SCHEMA, "name": self.name, "sense": self.sense,
            "variables": [{"name": v.name, "lb": _inf(v.lb) if v.lb != -math.inf else "-inf",
                           "ub": _inf(v.ub), "vtype": v.vtype} for v in self.variables.values()],
            "objective": {"linear": self.linear, "quadratic": [[a, b, c] for (a, b), c in self.quadratic.items()],
                          "constant": self.constant},
            "constraints": [{"name": c.name, "coeffs": c.coeffs, "sense": c.sense, "rhs": c.rhs,
                             "hard": c.hard, "weight": c.weight} for c in self.constraints],
            "metadata": self.metadata,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "ProblemIR":
        if d.get("schema", cls.SCHEMA) != cls.SCHEMA:
            raise ValidationError(f"incompatible problem schema {d.get('schema')!r}; expected {cls.SCHEMA}")
        p = cls(d.get("name", "problem"), sense=d.get("sense", "min"))
        for v in d["variables"]:
            lb = v.get("lb", 0.0)
            lb = -math.inf if lb == "-inf" else (0.0 if lb is None else lb)
            ub = v.get("ub")
            p.add_variable(v["name"], lb=lb, ub=math.inf if ub is None else ub, vtype=v.get("vtype", CONTINUOUS))
        obj = d.get("objective", {})
        p.set_objective(obj.get("linear", {}), {(a, b): c for a, b, c in obj.get("quadratic", [])},
                        obj.get("constant", 0.0))
        for c in d.get("constraints", []):
            p.add_constraint(c["name"], c["coeffs"], c["sense"], c["rhs"], hard=c.get("hard", True),
                             weight=c.get("weight", 1.0))
        p.metadata = dict(d.get("metadata", {}))
        return p

    @classmethod
    def from_json(cls, text: str) -> "ProblemIR":
        return cls.from_dict(json.loads(text))

    @classmethod
    def from_arrays(cls, c: Sequence[float], *, A_ub=None, b_ub=None, A_eq=None, b_eq=None,
                    bounds: Sequence[tuple[float | None, float | None]] | None = None,
                    integrality: Sequence[int] | None = None, sense: str = "min",
                    names: Sequence[str] | None = None, name: str = "lp") -> "ProblemIR":
        """Build from scipy-style arrays (A_ub x <= b_ub, A_eq x == b_eq)."""
        c = list(c)
        n = len(c)
        names = list(names) if names else [f"x{i}" for i in range(n)]
        if len(names) != n:
            raise ValidationError("names must have the same length as c")
        p = cls(name, sense=sense)
        bounds = list(bounds) if bounds is not None else [(0.0, None)] * n
        if len(bounds) == 1 and n > 1:
            bounds = bounds * n
        integrality = list(integrality) if integrality is not None else [0] * n
        for i, nm in enumerate(names):
            lb, ub = bounds[i]
            vt = INTEGER if integrality[i] else CONTINUOUS
            if integrality[i] and lb == 0 and ub == 1:
                vt = BINARY
            p.add_variable(nm, lb=-math.inf if lb is None else float(lb), ub=math.inf if ub is None else float(ub), vtype=vt)
        p.set_objective({names[i]: float(c[i]) for i in range(n) if c[i]})
        for k, (A, b, sense_k) in enumerate(((A_ub, b_ub, "<="), (A_eq, b_eq, "=="))):
            if A is None:
                continue
            A = np.atleast_2d(np.asarray(A, dtype=float))
            b = np.asarray(b, dtype=float).ravel()
            if A.shape != (len(b), n):
                raise ValidationError(f"constraint matrix shape {A.shape} does not match ({len(b)}, {n})")
            for r in range(A.shape[0]):
                p.add_constraint(f"{'ub' if k == 0 else 'eq'}{r}", {names[i]: A[r, i] for i in range(n) if A[r, i]},
                                 sense_k, b[r])
        return p

    def __repr__(self) -> str:
        return (f"ProblemIR({self.name!r}, sense={self.sense}, vars={self.n_variables}, "
                f"constraints={len(self.constraints)}, linear={self.is_linear()})")


from .qubo import QUBO  # noqa: E402  (circular-safe re-export)


def _finite(value: float, what: str) -> float:
    """Reject NaN and infinite numbers in objectives and constraints (precision policy ME-031)."""
    try:
        f = float(value)
    except (TypeError, ValueError):
        raise ValidationError(f"{what} must be a number, got {value!r}", code="SQ-203") from None
    if not math.isfinite(f):
        raise ValidationError(f"{what} must be finite, got {value!r}", code="SQ-203")
    return f
