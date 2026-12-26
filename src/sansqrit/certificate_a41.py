"""Proof-carrying compilation (roadmap AR-214): the compiled circuit comes with a list of small steps that prove it.

    certificate = compile_with_proof(circuit)
    check_certificate(certificate, source=circuit)   # raises VerificationError if anything does not fit

Each step replaces a window of neighbouring gates by other gates. The checker does not use the compiler or its rules: it computes
both windows as matrices, on at most 6 qubits, applies the step and in the end compares the outcome with the result. So the work
grows with the number of steps and not with 2^qubits, and a circuit on hundreds of qubits can be checked. The idea is that of
proof-carrying code (Necula, POPL 1997).

What this is not: a proof in a proof assistant, or a signature. The matrices are floating point numbers; the certificate states a
bound on the sum of their differences. A certificate shows that the result equals the source it contains, so give your own
``source`` to the checker.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from typing import Any, Callable

import numpy as np

from .egraph_a41 import circuit_metrics, commute, default_cost, rewrite
from .errors import ResourceLimitExceeded, UnboundParameterError, ValidationError, VerificationError
from .interop import as_ir
from .quantum.circuit_ir import CircuitIR

__all__ = ["check_certificate", "compile_with_proof"]

SCHEMA = "sansqrit.rewrite-certificate/1"


def _digest(circuit: CircuitIR) -> str:
    return hashlib.sha256(json.dumps(circuit.to_dict(), sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _plain(i) -> tuple | None:
    if not i.is_gate or i.condition is not None or i.matrix is not None:
        return None
    return (i.name, tuple(i.qubits), tuple(float(p) for p in i.numeric_params()))


def compile_with_proof(source, *, cost: Callable[[str, tuple], float] | None = None, max_steps: int = 20_000) -> dict[str, Any]:
    """Cancel and merge gates, also over gates that can be passed, and write down every step."""
    c = as_ir(source)
    if not c.is_bound():
        raise UnboundParameterError("give every parameter a value first")
    if type(max_steps) is not int or max_steps < 0:
        raise ValidationError("max_steps must be a whole number")
    cost = cost or default_cost
    started = time.perf_counter()
    items = [(i, _plain(i)) for i in c]
    steps: list[dict[str, Any]] = []

    def total(gates) -> float:
        return sum(cost(g[0], g[1]) for g in gates)

    def apply(at: int, remove: int, insert) -> None:
        if len(steps) >= max_steps:
            raise ResourceLimitExceeded(f"more than {max_steps} steps")
        new = []
        for name, qubits, params in insert:
            new.append((CircuitIR(c.n_qubits, c.n_clbits).append(name, qubits, params).instructions[0], (name, qubits, params)))
        items[at:at + remove] = new
        steps.append({"at": at, "remove": remove, "insert": [[n, list(q), list(p)] for n, q, p in insert]})

    def reduce_at(i: int) -> bool:
        a = items[i][1]
        for size in (5, 3):
            window = [g for _, g in items[i:i + size]]
            if len(window) == size and None not in window:
                new = rewrite(window)
                if new is not None and total(new) < total(window):
                    apply(i, size, new)
                    return True
        for j in range(i + 1, min(len(items), i + 64)):
            b = items[j][1]
            if b is None:
                return False
            new = rewrite((a, b))
            if new is not None and total(new) < total((a, b)) and all(commute(items[m][1], b) for m in range(i + 1, j)):
                for m in range(j, i + 1, -1):  # move b next to a, one swap at a time
                    apply(m - 1, 2, [b, items[m - 1][1]])
                apply(i, 2, new)
                return True
        return False

    changed = True
    while changed:
        changed, i = False, 0
        while i < len(items):
            if items[i][1] is not None and reduce_at(i):
                changed, i = True, max(0, i - 4)
            else:
                i += 1
    result = CircuitIR(c.n_qubits, c.n_clbits, name=c.name, metadata=dict(c.metadata), global_phase=c.global_phase)
    for i, _ in items:
        result.append(i.name, i.qubits, i.params, clbits=i.clbits, condition=i.condition, matrix=i.matrix, label=i.label if i.is_gate else None)
    certificate = {"schema": SCHEMA, "source": c.to_dict(), "result": result.to_dict(), "source_digest": _digest(c), "result_digest": _digest(result),
                   "steps": steps}
    compiled = time.perf_counter() - started
    checked = check_certificate(certificate, source=c)
    certificate["report"] = {"before": circuit_metrics(c), "after": circuit_metrics(result), "compile_seconds": compiled,
                             "check_seconds": checked["seconds"], "steps": len(steps), "error_bound": checked["error_bound"]}
    return certificate


def _window_matrix(gates, wires) -> np.ndarray:
    c = CircuitIR(len(wires))
    for name, qubits, params in gates:
        c.append(name, [wires[q] for q in qubits], params)
    return c.unitary_matrix(max_qubits=len(wires))


def _read_insert(entry, n_qubits: int) -> tuple:
    if not (isinstance(entry, (list, tuple)) and len(entry) == 3 and isinstance(entry[0], str)):
        raise VerificationError("a step holds gates as [name, qubits, angles]")
    name, qubits, params = entry
    if not all(type(q) is int and 0 <= q < n_qubits for q in qubits):
        raise VerificationError("a step names a qubit that does not exist")
    if not all(isinstance(p, (int, float)) and math.isfinite(p) for p in params):
        raise VerificationError("a step holds an angle that is not a number")
    try:
        gate = CircuitIR(n_qubits).append(name, qubits, params).instructions[0]
    except Exception as e:
        raise VerificationError(f"a step holds a gate that does not exist: {e}") from e
    if not gate.is_gate:
        raise VerificationError("a step may only hold gates")
    return (gate.name, tuple(gate.qubits), tuple(float(p) for p in params))


def check_certificate(certificate: dict[str, Any], *, source=None, max_steps: int = 200_000, tolerance: float = 1e-9) -> dict[str, Any]:
    """Replay the steps. Returns the number of steps, the widest window and the bound on the error; raises when anything is wrong."""
    started = time.perf_counter()
    if not isinstance(certificate, dict) or certificate.get("schema") != SCHEMA:
        raise ValidationError(f"not a certificate of the form {SCHEMA}")
    try:
        a = CircuitIR.from_dict(certificate["source"])
        b = CircuitIR.from_dict(certificate["result"])
        steps = certificate["steps"]
        digests = certificate["source_digest"], certificate["result_digest"]
    except (KeyError, TypeError, ValueError) as e:
        raise VerificationError(f"the certificate is damaged: {e}") from e
    if not isinstance(steps, list) or len(steps) > max_steps:
        raise ResourceLimitExceeded(f"the steps must be a list of at most {max_steps}")
    if (_digest(a), _digest(b)) != digests:
        raise VerificationError("the circuits do not have the digests of the certificate")
    if source is not None and _digest(as_ir(source)) != digests[0]:
        raise VerificationError("the certificate is for another source circuit")
    if (a.n_qubits, a.n_clbits) != (b.n_qubits, b.n_clbits) or a.global_phase != b.global_phase:
        raise VerificationError("width or global phase differ")
    items = [(i.to_dict(), _plain(i)) for i in a]
    widest, bound = 0, 0.0
    for number, step in enumerate(steps):
        try:
            at, remove, insert = step["at"], step["remove"], step["insert"]
        except (KeyError, TypeError) as e:
            raise VerificationError(f"step {number} is damaged") from e
        if type(at) is not int or type(remove) is not int or not 1 <= remove <= 8 or not 0 <= at <= len(items) - remove or not isinstance(insert, list) or len(insert) > 8:
            raise VerificationError(f"step {number} does not fit to the circuit")
        old = [g for _, g in items[at:at + remove]]
        if None in old:
            raise VerificationError(f"step {number} rewrites a measurement, reset, condition, barrier or custom matrix")
        new = [_read_insert(entry, a.n_qubits) for entry in insert]
        wires: dict[int, int] = {}
        for gate in (*old, *new):
            for q in gate[1]:
                wires.setdefault(q, len(wires))
        if len(wires) > 6:
            raise VerificationError(f"step {number} works on {len(wires)} qubits, 6 are allowed")
        off = float(np.linalg.norm(_window_matrix(old, wires) - _window_matrix(new, wires), 2))
        if not off <= tolerance:
            raise VerificationError(f"step {number} changes the operator by {off:.3g}")
        widest, bound = max(widest, len(wires)), bound + off
        items[at:at + remove] = [(CircuitIR(a.n_qubits, a.n_clbits).append(n, q, p).instructions[0].to_dict(), (n, q, p)) for n, q, p in new]
    if [d for d, _ in items] != [i.to_dict() for i in b]:
        raise VerificationError("the steps do not lead from the source to the result")
    return {"valid": True, "steps": len(steps), "largest_window_qubits": widest, "error_bound": bound, "seconds": time.perf_counter() - started}
