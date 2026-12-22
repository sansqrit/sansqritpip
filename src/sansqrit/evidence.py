"""Verification, baseline comparison, verdicts and evidence packs (gaps G-04, G-05, G-37;
register COM-027, COM-031, COM-032, API-030, API-041, GL-086, GL-010, FP-14, FP-18, FP-24).

The verdict is written in plain words, including "the quantum path did not help on
this instance", which is the expected outcome on most small instances today.
"""
from __future__ import annotations

import html
import json
from dataclasses import dataclass
from typing import Any, Callable

from .contracts import EvidencePassport, Result, to_jsonable

# ------------------------------------------------------------------ checks


@dataclass
class Check:
    name: str
    passed: bool
    detail: str = ""
    value: Any = None

    def to_dict(self) -> dict[str, Any]:
        return to_jsonable({"name": self.name, "passed": self.passed, "detail": self.detail, "value": self.value})


def checks_passed(checks: list[Check]) -> bool:
    return all(c.passed for c in checks)


def relative_gap(value: float | None, reference: float | None, sense: str = "min") -> float | None:
    """Signed relative gap: >0 means ``value`` is worse than ``reference`` for this sense."""
    if value is None or reference is None:
        return None
    diff = (value - reference) if sense == "min" else (reference - value)
    return diff / max(1e-9, abs(reference))


def verdict(primary_name: str, primary_obj: float | None, baseline_name: str | None, baseline_obj: float | None,
            sense: str = "min", *, tol: float = 1e-6, primary_is_quantum: bool = False,
            primary_runtime: float | None = None, baseline_runtime: float | None = None) -> str:
    """Plain-language comparison of a candidate against the baseline (equal-budget reporting)."""
    if baseline_name is None or baseline_obj is None:
        return f"{primary_name} result verified against the original constraints; no independent baseline was run."
    gap = relative_gap(primary_obj, baseline_obj, sense)
    if gap is None:
        return f"{primary_name} produced no objective; baseline {baseline_name} objective {baseline_obj:.6g}."
    timing = ""
    if primary_runtime is not None and baseline_runtime is not None:
        timing = f" ({primary_runtime:.3g}s vs {baseline_runtime:.3g}s)"
    if primary_is_quantum:
        if gap > tol:
            return (f"The quantum path did not help on this instance: {primary_name} reached {primary_obj:.6g} while the "
                    f"classical baseline {baseline_name} reached {baseline_obj:.6g} ({gap:.2%} worse){timing}.")
        return (f"{primary_name} matched the classical baseline {baseline_name} ({baseline_obj:.6g}){timing}; "
                "matching a baseline on a small simulated instance is not evidence of quantum advantage.")
    if abs(gap) <= tol:
        return f"{primary_name} and baseline {baseline_name} agree on the objective {baseline_obj:.6g}{timing}."
    if gap < 0:
        return f"{primary_name} beat baseline {baseline_name}: {primary_obj:.6g} vs {baseline_obj:.6g}{timing}."
    return f"{primary_name} is {gap:.2%} worse than baseline {baseline_name}: {primary_obj:.6g} vs {baseline_obj:.6g}{timing}."


# -------------------------------------------------------- quantum comparison


def quantum_comparison(problem: Any, *, classical_objective: float | None, method: str = "qaoa-statevector",
                       decode: Callable[[dict[str, float]], Any] | None = None, seed: int | None = 0,
                       max_qubits: int = 16, p: int = 2) -> dict[str, Any]:
    """Solve the binary ProblemIR through its QUBO with a quantum or quantum-inspired method, decode,
    re-check against the original constraints and write a verdict against the classical objective."""
    from .errors import ResourceLimitExceeded, ValidationError
    from .solvers.qubo_solvers import solve_qubo_annealing, solve_qubo_qaoa
    out: dict[str, Any] = {"method": method, "ran": False}
    try:
        q = problem.to_qubo()
    except ValidationError as exc:
        out["skipped"] = f"no QUBO form: {exc.message}"
        return out
    out["qubits"] = q.n
    try:
        if method == "qaoa-statevector":
            o = solve_qubo_qaoa(q, p=p, seed=seed, max_qubits=max_qubits)
        elif method == "simulated-annealing":
            o = solve_qubo_annealing(q, seed=seed)
        else:
            raise ValidationError(f"unknown quantum comparison method {method!r}")
    except ResourceLimitExceeded as exc:
        out["skipped"] = f"{exc.message}; the quantum path is not attempted at this size"
        out["verdict"] = "Quantum path not run: the instance is too large for the simulator path."
        return out
    x = q.decode([int(round(o.x[n])) for n in q.names])
    chk = problem.check(x)
    out.update({"ran": True, "execution_mode": "simulator" if method == "qaoa-statevector" else "classical (quantum-inspired)",
                "feasible": chk.feasible, "objective": chk.objective if chk.feasible else None,
                "raw_qubo_energy": o.objective, "runtime_seconds": o.runtime,
                "violations": chk.violations[:10], "details": {k: v for k, v in o.extra.items() if k != "execution_mode"}})
    if decode is not None and chk.feasible:
        out["solution"] = decode(x)
    sense = problem.sense
    if not chk.feasible:
        out["verdict"] = ("The quantum path did not help on this instance: its best sample breaks constraints of the "
                          "original problem and was rejected by the verifier.")
    else:
        out["verdict"] = verdict(method, chk.objective, "classical baseline", classical_objective, sense,
                                 primary_is_quantum=True)
    return out


# ------------------------------------------------------------ evidence pack


def evidence_pack(result: Result, *, fmt: str = "markdown") -> str:
    """Two-page buyer-readable summary of inputs, baseline, result and limits (FP-24): markdown, html or json."""
    p = result.passport
    if fmt == "json":
        return result.to_json()
    rows = [("Function", f"{result.function} v{p.function_version if p else '?'}"),
            ("Status", result.status), ("Objective", "n/a" if result.objective is None else f"{result.objective:.6g}"),
            ("Feasible", str(result.feasible))]
    if p:
        rows += [("Executed mode", p.executed_mode), ("Solver", f"{p.solver} ({p.solver_status})"),
                 ("Baseline", f"{p.baseline_solver or 'none'}" + (f" = {p.baseline_objective:.6g}" if p.baseline_objective is not None else "")),
                 ("Verified", str(p.verified)), ("Verdict", p.verdict), ("Fallback used", str(p.fallback_used)),
                 ("Data egress", p.data_egress), ("Cost", f"{p.cost.amount:.2f} {p.cost.currency} ({p.cost.basis})"),
                 ("Runtime (s)", f"{p.runtime_seconds:.3f}"), ("Seed", str(p.seed)), ("Input hash", p.input_hash[:16]),
                 ("Maturity", p.maturity), ("Created", p.created_at),
                 ("Versions", ", ".join(f"{k} {v}" for k, v in p.versions.items() if k != "platform"))]
    kpis = [(k, v) for k, v in (result.report or {}).items() if isinstance(v, (int, float, str))]
    checks = p.checks if p else []
    q = result.quantum
    if fmt == "markdown":
        out = [f"# Evidence pack: {result.function}", "", "| Field | Value |", "|---|---|"]
        out += [f"| {a} | {str(b).replace('|', '/')} |" for a, b in rows]
        if kpis:
            out += ["", "## Key figures", ""] + [f"- **{k}**: {v}" for k, v in kpis]
        if checks:
            out += ["", "## Verification checks", ""] + [f"- {'PASS' if c['passed'] else 'FAIL'} {c['name']}: {c.get('detail', '')}" for c in checks]
        if q:
            out += ["", "## Quantum comparison", "", f"- method: {q.get('method')}", f"- verdict: {q.get('verdict', q.get('skipped', ''))}"]
        out += ["", "## Limits", "", "- Results are verified against the original constraints recomputed independently of the solver.",
                "- A quantum or quantum-inspired path is reported for comparison only; it is never the default.",
                "- Prices in cost quotes come from a dated public tariff table and may have changed."]
        return "\n".join(out) + "\n"
    if fmt == "html":
        e = html.escape
        body = "".join(f"<tr><th>{e(str(a))}</th><td>{e(str(b))}</td></tr>" for a, b in rows)
        kp = "".join(f"<li><b>{e(k)}</b>: {e(str(v))}</li>" for k, v in kpis)
        ch = "".join(f"<li>{'PASS' if c['passed'] else 'FAIL'} {e(c['name'])}: {e(str(c.get('detail', '')))}</li>" for c in checks)
        qv = f"<h2>Quantum comparison</h2><p>{e(str(q.get('verdict', q.get('skipped', ''))))}</p>" if q else ""
        return (f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>Evidence pack {e(result.function)}</title>"
                "<style>body{font-family:sans-serif;max-width:52em;margin:2em auto}th{text-align:left;padding-right:1em}"
                "td,th{border-bottom:1px solid #ddd;padding:4px}</style></head><body>"
                f"<h1>Evidence pack: {e(result.function)}</h1><table>{body}</table><h2>Key figures</h2><ul>{kp}</ul>"
                f"<h2>Verification checks</h2><ul>{ch}</ul>{qv}</body></html>")
    raise ValueError("fmt must be markdown, html or json")


def save_evidence_pack(result: Result, path: str, *, fmt: str | None = None) -> str:
    from .security import safe_path
    fmt = fmt or ("html" if path.endswith(".html") else "json" if path.endswith(".json") else "markdown")
    p = safe_path(path, write=True)
    p.write_text(evidence_pack(result, fmt=fmt), encoding="utf-8")
    return str(p)


def replay(result: Result | dict, *, tol: float = 1e-6) -> dict[str, Any]:
    """Re-run a result from its passport and inputs and compare objectives (API-031, GL-086)."""
    from .registry import REGISTRY
    d = result.to_dict() if isinstance(result, Result) else dict(result)
    req = d.get("request") or (d.get("report") or {}).get("_request")
    if not req:
        raise ValueError("result has no stored request; run with store=True or keep result.report['_request']")
    again = REGISTRY.run(req["function"], req.get("inputs") or {}, solver=req.get("solver"), seed=req.get("seed"),
                         mode=req.get("mode", "auto"), time_limit=req.get("time_limit"))
    a, b = d.get("objective"), again.objective
    same = (a is None and b is None) or (a is not None and b is not None and abs(a - b) <= tol * max(1.0, abs(a)))
    return {"reproduced": bool(same), "original_objective": a, "replayed_objective": b,
            "original_passport": d.get("passport"), "replayed_passport": again.passport.to_dict() if again.passport else None}


def passport_summary(p: EvidencePassport) -> str:
    return json.dumps(p.to_dict(), indent=2, sort_keys=True)
