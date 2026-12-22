"""Cost and resource preflight (gaps G-09, G-33; register NEW-009, GL-025, GL-026, V2-156, API-024, API-032, V2-066).

Quotes come from a dated public tariff table shipped with the package
(``data/tariffs.json``). Prices change: every quote carries the tariff date and
source URL, and ``max_cost`` is a hard cap that stops the job before submission.
Local simulators and classical solvers always cost 0.
"""
from __future__ import annotations

import json
import math
from functools import lru_cache
from importlib import resources
from typing import Any

from .contracts import CostQuote, ResourceEstimate
from .errors import BudgetExceededError, ResourceLimitExceeded, ValidationError


@lru_cache(maxsize=1)
def tariff_table() -> dict[str, Any]:
    """The bundled tariff table (provider -> device -> price terms)."""
    with resources.files("sansqrit").joinpath("data/tariffs.json").open("r", encoding="utf-8") as f:
        return json.load(f)


def list_tariffs() -> list[dict[str, Any]]:
    t = tariff_table()
    out = []
    for provider, info in t["providers"].items():
        for device, terms in info["devices"].items():
            out.append({"provider": provider, "device": device, **terms, "read": info["read"], "source": info["source"]})
    return out


def quote(provider: str, device: str, *, shots: int = 1000, tasks: int = 1, minutes: float | None = None,
          one_qubit_gates: int = 0, two_qubit_gates: int = 0, currency: str | None = None) -> CostQuote:
    """Estimate the provider charge for ``tasks`` jobs of ``shots`` shots.

    Supported price terms: per_task, per_shot, per_minute, per_1q_gate_shot,
    per_2q_gate_shot, minimum_per_run. Terms not in the table are not invented.
    """
    t = tariff_table()["providers"]
    if provider in {"local", "simulator", "classical"}:
        return CostQuote(amount=0.0, basis="local execution")
    if provider not in t:
        raise ValidationError(f"no tariff for provider {provider!r}; known: {sorted(t)}")
    info = t[provider]
    if device not in info["devices"]:
        raise ValidationError(f"no tariff for {provider}/{device}; known: {sorted(info['devices'])}")
    terms = info["devices"][device]
    amount = 0.0
    basis = []
    if "per_task" in terms:
        amount += terms["per_task"] * tasks; basis.append(f"{tasks} task(s) x {terms['per_task']}")
    if "per_shot" in terms:
        amount += terms["per_shot"] * shots * tasks; basis.append(f"{shots * tasks} shots x {terms['per_shot']}")
    if "per_minute" in terms:
        if minutes is None:
            raise ValidationError(f"{provider}/{device} is billed per minute; pass minutes=...")
        amount += terms["per_minute"] * minutes; basis.append(f"{minutes} min x {terms['per_minute']}")
    if "per_1q_gate_shot" in terms:
        amount += terms["per_1q_gate_shot"] * one_qubit_gates * shots * tasks
        amount += terms.get("per_2q_gate_shot", 0.0) * two_qubit_gates * shots * tasks
        basis.append("gate-shot pricing")
    if "minimum_per_run" in terms:
        amount = max(amount, terms["minimum_per_run"] * tasks); basis.append(f"minimum {terms['minimum_per_run']} per run")
    if not basis:
        raise ValidationError(f"tariff for {provider}/{device} has no usable price terms")
    return CostQuote(currency=currency or terms.get("currency", "USD"), amount=round(amount, 6), basis="; ".join(basis),
                     tariff_date=info["read"], tariff_source=info["source"])


def enforce_budget(cost: CostQuote, max_cost: float | None) -> None:
    """Hard spend cap: raise before submission when the quote exceeds ``max_cost`` (None = no cap)."""
    if max_cost is None:
        return
    if cost.amount > max_cost + 1e-12:
        raise BudgetExceededError(f"quoted {cost.amount:.2f} {cost.currency} exceeds the cap {max_cost:.2f}",
                                  details={"quote": cost.to_dict(), "max_cost": max_cost})


def dense_bytes(n_qubits: int, *, dtype_bytes: int = 16) -> int:
    return dtype_bytes * (1 << n_qubits)


def estimate_circuit_resources(circuit: Any, *, max_memory_bytes: int | None = None) -> ResourceEstimate:
    """Representation-aware estimate for a CircuitIR or legacy Circuit; refuses impossible dense plans."""
    from .quantum.circuit_ir import CircuitIR
    if not isinstance(circuit, CircuitIR):
        circuit = CircuitIR.from_legacy(circuit)
    n = circuit.n_qubits
    clifford = {"I", "X", "Y", "Z", "H", "S", "Sdg", "CNOT", "CZ", "CY", "SWAP", "measure", "barrier", "reset"}
    is_cliff = all(i.name in clifford for i in circuit.instructions)
    if is_cliff:
        rep, mem, exact = "stabilizer", 2 * n * n // 8 + 64, True
    else:
        rep, mem, exact = "dense statevector", dense_bytes(n), True
    est = ResourceEstimate(qubits=n, memory_bytes=mem, representation=rep, exact=exact,
                           notes=f"depth {circuit.depth()}, {len(circuit)} instructions")
    if max_memory_bytes is not None and mem > max_memory_bytes:
        raise ResourceLimitExceeded(f"{rep} for {n} qubits needs {mem:,} bytes (budget {max_memory_bytes:,})",
                                    details={"estimate": est.to_dict(),
                                             "alternatives": ["mps (bounded entanglement)", "sparse (few amplitudes)",
                                                              "hierarchical (independent blocks)"]})
    return est


def estimate_problem_resources(problem: Any, *, representation: str = "milp") -> ResourceEstimate:
    nv = getattr(problem, "n_variables", 0)
    nc = len(getattr(problem, "constraints", []))
    mem = 8 * (nv * max(1, nc)) + 1024
    qubits = 0
    if representation == "qubo":
        qubits = nv
        mem = 8 * nv * nv
    return ResourceEstimate(qubits=qubits, variables=nv, constraints=nc, memory_bytes=int(mem),
                            representation=representation, exact=True)


def qubo_qubits_for_tsp(n_cities: int) -> int:
    return n_cities * n_cities


def human_bytes(n: int) -> str:
    if n <= 0:
        return "0 B"
    k = int(math.log(n, 1024))
    return f"{n / 1024 ** k:.1f} {['B', 'KiB', 'MiB', 'GiB', 'TiB', 'PiB', 'EiB'][min(k, 6)]}"
