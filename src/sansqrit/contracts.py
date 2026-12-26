"""Typed platform contracts (unified spec section 5, gap G-14).

These dataclasses are the shapes that every surface (Python, CLI, future REST,
Excel or MCP adapters) exchanges. They are deliberately plain, JSON
serialisable and versioned with ``schema_version`` so that a stored job or
evidence passport can be read back by a later release.

Contracts
---------
FunctionManifest  what a registered function is, its inputs, maturity and modes.
ExecutionRequest  what the caller asked for (function, inputs, mode, budgets).
Plan              what Sansqrit will do before it does it (solver, mode, cost).
EvidencePassport  provenance: backend actually used, baseline, gap, seeds, versions.
Result            the single result shape returned by every decision function.
ErrorInfo         the serialised form of a SansqritError.
"""
from __future__ import annotations

import hashlib
import json
import platform
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Mapping

SCHEMA_VERSION = "1.0"


class Maturity(str, Enum):
    """How much a function's output can be trusted.

    production    tested against an independent reference; safe default.
    beta          implemented and tested on small fixtures; API may change.
    educational   correct on small sizes, meant for teaching (e.g. statevector QAOA).
    toy           illustrative model or formula; not a general algorithm.
    classical_shortcut  answer computed classically, not by the quantum algorithm named.
    not_available listed in the roadmap; calling it raises FeatureNotAvailableError.
    """

    PRODUCTION = "production"
    BETA = "beta"
    EDUCATIONAL = "educational"
    TOY = "toy"
    CLASSICAL_SHORTCUT = "classical_shortcut"
    NOT_AVAILABLE = "not_available"


class ExecutionMode(str, Enum):
    """Where a job actually runs. Recorded on every result; never changed silently."""

    CLASSICAL = "classical"          # classical solver (HiGHS, OR-Tools, exact search)
    SIMULATOR = "simulator"          # local quantum simulator (statevector, MPS, stabilizer...)
    QUANTUM_HARDWARE = "quantum_hardware"  # remote QPU via a provider adapter
    HYBRID = "hybrid"                # quantum subroutine inside a classical loop
    AUTO = "auto"                    # planner decides; the decision is written to the plan


class JobState(str, Enum):
    """Job lifecycle (unified spec section 7, gap G-01)."""

    CREATED = "created"
    VALIDATED = "validated"
    PLANNED = "planned"
    AWAITING_APPROVAL = "awaiting_approval"
    QUEUED = "queued"
    RUNNING = "running"
    VERIFYING = "verifying"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"
    REJECTED = "rejected"


def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _jsonable(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if hasattr(value, "to_dict"):
        return value.to_dict()
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(v) for v in value]
    try:
        import numpy as np
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, np.ndarray):
            return value.tolist()
    except Exception:  # pragma: no cover
        pass
    if isinstance(value, complex):
        return {"re": value.real, "im": value.imag}
    if isinstance(value, float) and (value != value):
        return None
    return value


def to_jsonable(value: Any) -> Any:
    """Convert dataclasses, enums, numpy values and complex numbers to JSON-ready values."""
    if hasattr(value, "__dataclass_fields__") and not hasattr(value, "to_dict"):
        value = asdict(value)
    return _jsonable(value)


def stable_hash(obj: Any) -> str:
    """SHA-256 of the canonical JSON form of ``obj`` (used for input and artifact ids)."""
    text = json.dumps(to_jsonable(obj), sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def environment_versions() -> dict[str, str]:
    """Versions of Python, Sansqrit and the numeric/solver stack (for passports)."""
    from . import __version__
    versions = {"sansqrit": __version__, "python": sys.version.split()[0], "platform": platform.platform()}
    for mod in ("numpy", "scipy", "ortools", "pandas"):
        try:
            m = __import__(mod)
            versions[mod] = getattr(m, "__version__", "unknown")
        except Exception:
            pass
    return versions


@dataclass
class ParameterSpec:
    """One input of a function manifest."""

    name: str
    type: str
    description: str = ""
    required: bool = True
    default: Any = None
    unit: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return to_jsonable(asdict(self))


@dataclass
class FunctionManifest:
    """Versioned description of a registered function (register rows API-001, API-033)."""

    name: str
    version: str
    title: str
    description: str
    domain: str
    maturity: Maturity = Maturity.BETA
    modes: tuple[ExecutionMode, ...] = (ExecutionMode.CLASSICAL,)
    default_mode: ExecutionMode = ExecutionMode.CLASSICAL
    inputs: tuple[ParameterSpec, ...] = ()
    outputs: tuple[str, ...] = ()
    solvers: tuple[str, ...] = ()
    extras: tuple[str, ...] = ()
    register_ids: tuple[str, ...] = ()
    keywords: tuple[str, ...] = ()
    example: str = ""
    limitations: str = ""
    schema_version: str = SCHEMA_VERSION

    @property
    def available(self) -> bool:
        return self.maturity != Maturity.NOT_AVAILABLE

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["available"] = self.available
        return to_jsonable(d)


@dataclass
class ExecutionRequest:
    """What the caller asked for."""

    function: str
    inputs: dict[str, Any] = field(default_factory=dict)
    mode: ExecutionMode = ExecutionMode.AUTO
    solver: str | None = None
    seed: int | None = None
    time_limit: float | None = None
    max_cost: float | None = 0.0
    max_memory_bytes: int | None = None
    compare_quantum: bool = False
    allow_fallback: bool = False
    tags: dict[str, str] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION

    def input_hash(self) -> str:
        return stable_hash({"function": self.function, "inputs": self.inputs})

    def to_dict(self) -> dict[str, Any]:
        return to_jsonable(asdict(self))


@dataclass
class CostQuote:
    """Preflight cost quote (gap G-09). Simulators and classical solvers cost 0."""

    currency: str = "USD"
    amount: float = 0.0
    basis: str = "local execution"
    tariff_date: str | None = None
    tariff_source: str | None = None
    approval_required: bool = False

    def to_dict(self) -> dict[str, Any]:
        return to_jsonable(asdict(self))


@dataclass
class ResourceEstimate:
    """Preflight resource estimate (gap G-33)."""

    qubits: int = 0
    variables: int = 0
    constraints: int = 0
    memory_bytes: int = 0
    representation: str = ""
    exact: bool = True
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return to_jsonable(asdict(self))


@dataclass
class Plan:
    """What Sansqrit will do, shown before running (API-017 plan and dry run)."""

    function: str
    function_version: str
    mode: ExecutionMode
    solver: str
    baseline_solver: str | None
    reasons: list[str] = field(default_factory=list)
    resources: ResourceEstimate = field(default_factory=ResourceEstimate)
    cost: CostQuote = field(default_factory=CostQuote)
    quantum_path: str | None = None
    warnings: list[str] = field(default_factory=list)
    available: bool = True

    def to_dict(self) -> dict[str, Any]:
        return to_jsonable(asdict(self))

    def explain(self) -> str:
        lines = [f"Plan for {self.function} v{self.function_version}",
                 f"  mode: {self.mode.value}", f"  solver: {self.solver}",
                 f"  baseline: {self.baseline_solver or 'none'}"]
        if self.quantum_path:
            lines.append(f"  quantum comparison path: {self.quantum_path}")
        lines.append(f"  resources: {self.resources.representation} vars={self.resources.variables} "
                     f"constraints={self.resources.constraints} qubits={self.resources.qubits} "
                     f"memory~{self.resources.memory_bytes} B")
        lines.append(f"  cost: {self.cost.amount:.2f} {self.cost.currency} ({self.cost.basis})")
        for r in self.reasons:
            lines.append(f"  - {r}")
        for w in self.warnings:
            lines.append(f"  ! {w}")
        return "\n".join(lines)


@dataclass
class EvidencePassport:
    """Provenance attached to every Result (register GL-086, REV-023, FP-14)."""

    function: str
    function_version: str
    requested_mode: str
    executed_mode: str
    solver: str
    solver_status: str
    baseline_solver: str | None = None
    baseline_objective: float | None = None
    objective: float | None = None
    gap_to_baseline: float | None = None
    verdict: str = ""
    verified: bool = False
    checks: list[dict[str, Any]] = field(default_factory=list)
    seed: int | None = None
    input_hash: str = ""
    runtime_seconds: float = 0.0
    cost: CostQuote = field(default_factory=CostQuote)
    versions: dict[str, str] = field(default_factory=dict)
    created_at: str = field(default_factory=utcnow)
    fallback_used: bool = False
    data_egress: str = "none (local execution)"
    maturity: str = Maturity.BETA.value
    artifact_ids: list[str] = field(default_factory=list)
    schema_version: str = SCHEMA_VERSION
    overrides: dict[str, Any] = field(default_factory=dict)  # options the caller changed from their defaults

    def to_dict(self) -> dict[str, Any]:
        return to_jsonable(asdict(self))


@dataclass
class ErrorInfo:
    code: str
    type: str
    message: str
    remediation: str = ""
    details: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_exception(cls, exc: BaseException) -> "ErrorInfo":
        if hasattr(exc, "to_dict"):
            return cls(**exc.to_dict())  # type: ignore[arg-type]
        return cls(code="SQ-999", type=type(exc).__name__, message=str(exc))

    def to_dict(self) -> dict[str, Any]:
        return to_jsonable(asdict(self))


@dataclass
class Result:
    """Standard result object (register API-013, V2-004).

    ``solution`` holds the domain answer (routes, roster, weights, dispatch ...).
    ``objective`` is the value of the original objective, recomputed by the verifier.
    ``passport`` holds provenance. ``report`` holds human-readable KPI lines.
    """

    function: str
    status: str
    solution: Any = None
    objective: float | None = None
    feasible: bool | None = None
    passport: EvidencePassport | None = None
    report: dict[str, Any] = field(default_factory=dict)
    quantum: dict[str, Any] | None = None
    job_id: str | None = None
    error: ErrorInfo | None = None
    request: ExecutionRequest | None = None
    schema_version: str = SCHEMA_VERSION

    @property
    def ok(self) -> bool:
        return self.status in {"optimal", "feasible", "succeeded", "ok"}

    def to_dict(self) -> dict[str, Any]:
        return to_jsonable({
            "function": self.function, "status": self.status, "solution": self.solution,
            "objective": self.objective, "feasible": self.feasible,
            "passport": self.passport.to_dict() if self.passport else None,
            "report": self.report, "quantum": self.quantum, "job_id": self.job_id,
            "error": self.error.to_dict() if self.error else None, "schema_version": self.schema_version,
            "request": self.request.to_dict() if self.request else None,
        })

    def to_json(self, **kwargs: Any) -> str:
        return json.dumps(self.to_dict(), indent=kwargs.pop("indent", 2), sort_keys=True, default=str, **kwargs)

    def summary(self) -> str:
        p = self.passport
        lines = [f"{self.function}: {self.status}" + (f", objective={self.objective:.6g}" if self.objective is not None else "")]
        if p:
            lines.append(f"  executed: {p.executed_mode} via {p.solver} ({p.solver_status}); verified={p.verified}")
            if p.baseline_solver:
                lines.append(f"  baseline: {p.baseline_solver} objective={p.baseline_objective}")
            if p.verdict:
                lines.append(f"  verdict: {p.verdict}")
        for k, v in (self.report or {}).items():
            if isinstance(v, (int, float, str)):
                lines.append(f"  {k}: {v}")
        return "\n".join(lines)

    def __getitem__(self, key: str) -> Any:
        if isinstance(self.solution, Mapping) and key in self.solution:
            return self.solution[key]
        return getattr(self, key)
