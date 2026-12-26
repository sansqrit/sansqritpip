"""Shared plumbing for decision functions: solver choice, result assembly and quantum comparison."""
from __future__ import annotations

from typing import Any, Sequence

from ..contracts import (CostQuote, ExecutionMode, ExecutionRequest, FunctionManifest, Maturity, ParameterSpec, Plan,
                         ResourceEstimate, Result)
from ..errors import ExecutionModeError, SolverUnavailableError, ValidationError
from ..evidence import Check, checks_passed, relative_gap, verdict
from ..registry import make_passport
from ..solvers.base import SOLVERS, SolveOutcome


def choose_solver(request: ExecutionRequest, preferred: Sequence[str], *, kind: str) -> tuple[str, list[str]]:
    """Pick the first available solver from ``preferred``; an explicitly requested solver must be available."""
    reasons = []
    if request.solver:
        if request.solver not in preferred:
            raise ValidationError(f"solver {request.solver!r} cannot solve {kind}; options: {list(preferred)}")
        info = SOLVERS[request.solver]
        if not info.available:
            hint = f"pip install 'sansqrit[{info.extra}]'" if info.extra else ""
            raise SolverUnavailableError(f"requested solver {request.solver!r} is not installed; {hint}".strip("; "),
                                         details={"requires": list(info.requires)})
        return request.solver, [f"solver {request.solver} requested explicitly"]
    for name in preferred:
        info = SOLVERS[name]
        if info.available:
            skipped = [p for p in preferred[:preferred.index(name)]]
            if skipped:
                reasons.append(f"{', '.join(skipped)} not installed; using {name} (pip install 'sansqrit[ortools]' to enable)")
            else:
                reasons.append(f"{name} is the default {kind} solver")
            return name, reasons
    raise SolverUnavailableError(f"no {kind} solver available from {list(preferred)}")


def baseline_for(primary: str, candidates: Sequence[str]) -> str | None:
    for c in candidates:
        if c != primary and SOLVERS[c].available:
            return c
    return None


def mode_guard(request: ExecutionRequest, manifest: FunctionManifest) -> ExecutionMode:
    """Resolve the execution mode. Quantum hardware is never selected silently."""
    mode = request.mode
    if mode == ExecutionMode.AUTO:
        return manifest.default_mode
    if mode == ExecutionMode.QUANTUM_HARDWARE:
        raise ExecutionModeError(
            f"{manifest.name}: no quantum hardware provider adapter is configured in this release. Export the circuit with "
            "sansqrit.interop (Qiskit, Cirq, Braket, PennyLane) and submit it with the provider SDK, or use mode='simulator'.",
            code="SQ-303")
    return mode


def make_plan(manifest: FunctionManifest, request: ExecutionRequest, *, solver: str, baseline: str | None,
              resources: ResourceEstimate, reasons: list[str], quantum_path: str | None = None,
              warnings: list[str] | None = None) -> Plan:
    mode = mode_guard(request, manifest)
    return Plan(manifest.name, manifest.version, mode, solver, baseline, reasons, resources, CostQuote(),
                quantum_path, list(warnings or []))


def assemble(manifest: FunctionManifest, plan: Plan, *, outcome: SolveOutcome, solution: Any, objective: float | None,
             checks: list[Check], sense: str, report: dict[str, Any], baseline: SolveOutcome | None = None,
             baseline_objective: float | None = None, quantum: dict[str, Any] | None = None,
             executed_mode: ExecutionMode = ExecutionMode.CLASSICAL, fallback_used: bool = False,
             maturity: str | None = None) -> Result:
    verified = checks_passed(checks)
    b_obj = baseline_objective if baseline_objective is not None else (baseline.objective if baseline else None)
    gap = relative_gap(objective, b_obj, sense)
    vt = verdict(outcome.solver, objective, baseline.solver if baseline else None, b_obj, sense,
                 primary_is_quantum=executed_mode in {ExecutionMode.SIMULATOR, ExecutionMode.HYBRID},
                 primary_runtime=outcome.runtime, baseline_runtime=baseline.runtime if baseline else None)
    if not verified:
        failed = [c.name for c in checks if not c.passed]
        vt = f"Verification failed ({', '.join(failed)}); the result must not be used. " + vt
    passport = make_passport(manifest.name, plan, solver=outcome.solver, status=outcome.status,
                             executed_mode=executed_mode, objective=objective,
                             baseline_solver=baseline.solver if baseline else None, baseline_objective=b_obj, gap=gap,
                             verdict_text=vt, verified=verified, checks=[c.to_dict() for c in checks],
                             fallback_used=fallback_used, maturity=maturity or manifest.maturity.value)
    status = outcome.status if verified else "failed_verification"
    return Result(manifest.name, status, solution, objective, verified, passport, report, quantum)


def spec(name: str, type_: str, description: str = "", required: bool = True, default: Any = None,
         unit: str | None = None) -> ParameterSpec:
    return ParameterSpec(name, type_, description, required, default, unit)


def manifest(name: str, title: str, description: str, *, domain: str, inputs: Sequence[ParameterSpec],
             outputs: Sequence[str], solvers: Sequence[str], register_ids: Sequence[str], keywords: Sequence[str],
             example: str, limitations: str = "", maturity: Maturity = Maturity.BETA,
             modes: Sequence[ExecutionMode] = (ExecutionMode.CLASSICAL, ExecutionMode.SIMULATOR),
             extras: Sequence[str] = (), version: str = "1.0.0") -> FunctionManifest:
    return FunctionManifest(name, version, title, description, domain, maturity, tuple(modes), ExecutionMode.CLASSICAL,
                            tuple(inputs), tuple(outputs), tuple(solvers), tuple(extras), tuple(register_ids),
                            tuple(keywords), example, limitations)


def require(inputs: dict[str, Any], key: str, fn: str) -> Any:
    if key not in inputs or inputs[key] is None:
        raise ValidationError(f"{fn}: missing required input {key!r}; see sq.describe({fn!r})", code="SQ-202")
    return inputs[key]
