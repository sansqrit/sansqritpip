"""Solver adapter registry (register COM-006, NEW-007, NEW-008, G-03).

Adapters declare what they can solve. The planner picks one explicitly and
writes the reason into the Plan; if a requested solver is missing,
:class:`SolverUnavailableError` is raised instead of silently using another one.
"""
from __future__ import annotations

import importlib.util
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from ..errors import SolverUnavailableError


def module_available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


@dataclass
class SolverInfo:
    name: str
    kind: str                 # "lp", "milp", "qp", "cp", "routing", "qubo"
    exact: bool
    requires: tuple[str, ...] = ()
    extra: str | None = None
    description: str = ""
    execution_mode: str = "classical"

    @property
    def available(self) -> bool:
        return all(module_available(m) for m in self.requires)

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "kind": self.kind, "exact": self.exact, "requires": list(self.requires),
                "extra": self.extra, "available": self.available, "description": self.description,
                "execution_mode": self.execution_mode}


SOLVERS: dict[str, SolverInfo] = {
    "highs": SolverInfo("highs", "milp", True, ("scipy",), None,
                        "HiGHS LP/MILP via scipy.optimize (default free MIP baseline)"),
    "scipy-slsqp": SolverInfo("scipy-slsqp", "qp", True, ("scipy",), None,
                              "SLSQP for smooth convex continuous problems (mean-variance QP)"),
    "ortools-routing": SolverInfo("ortools-routing", "routing", False, ("ortools",), "ortools",
                                  "OR-Tools routing library (guided local search)"),
    "ortools-cpsat": SolverInfo("ortools-cpsat", "cp", True, ("ortools",), "ortools",
                                "OR-Tools CP-SAT constraint programming solver"),
    "heuristic-savings": SolverInfo("heuristic-savings", "routing", False, (), None,
                                    "Clarke-Wright savings plus 2-opt (built in, feasible but not proven optimal)"),
    "exact-enumeration": SolverInfo("exact-enumeration", "qubo", True, ("numpy",), None,
                                    "Exhaustive enumeration of binary models (<= 24 variables)"),
    "simulated-annealing": SolverInfo("simulated-annealing", "qubo", False, ("numpy",), None,
                                      "Classical simulated annealing on a QUBO (quantum-inspired heuristic)"),
    "qaoa-statevector": SolverInfo("qaoa-statevector", "qubo", False, ("numpy",), None,
                                   "QAOA simulated on the dense statevector reference (<= 20 qubits)",
                                   execution_mode="simulator"),
}


def solver_info(name: str) -> SolverInfo:
    if name not in SOLVERS:
        raise SolverUnavailableError(f"unknown solver {name!r}; known: {sorted(SOLVERS)}")
    return SOLVERS[name]


def require_solver(name: str) -> SolverInfo:
    info = solver_info(name)
    if not info.available:
        hint = f"pip install 'sansqrit[{info.extra}]'" if info.extra else f"install {', '.join(info.requires)}"
        raise SolverUnavailableError(f"solver {name!r} needs {', '.join(info.requires)}; {hint}",
                                     details={"solver": name, "requires": list(info.requires)})
    return info


def list_solvers() -> list[dict[str, Any]]:
    return [s.to_dict() for s in SOLVERS.values()]


@dataclass
class SolveOutcome:
    """Raw solver output before domain decoding."""

    solver: str
    status: str               # optimal | feasible | infeasible | unbounded | time_limit | error
    x: dict[str, float] = field(default_factory=dict)
    objective: float | None = None
    bound: float | None = None
    runtime: float = 0.0
    duals: dict[str, float] = field(default_factory=dict)
    message: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.status in {"optimal", "feasible"}

    @property
    def mip_gap(self) -> float | None:
        if self.objective is None or self.bound is None:
            return None
        denom = max(1e-9, abs(self.objective))
        return abs(self.objective - self.bound) / denom


class Timer:
    def __enter__(self) -> "Timer":
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.elapsed = time.perf_counter() - self.t0


def timed(fn: Callable[..., SolveOutcome]) -> Callable[..., SolveOutcome]:
    import functools

    @functools.wraps(fn)  # 2.0.0a2: keep the real signature and module for help(), IDEs and the Function Reference
    def wrapper(*args: Any, **kwargs: Any) -> SolveOutcome:
        with Timer() as t:
            out = fn(*args, **kwargs)
        out.runtime = t.elapsed
        return out
    return wrapper
