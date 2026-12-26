"""Base and adaptive execution profiles.

A ``base`` target measures once, at the end. An ``adaptive`` target may also measure and reset during the program and make gates
wait for a measured bit; it declares which of these it supports. ``lower_to_profile`` checks a circuit against a profile and, if
asked, rewrites an adaptive circuit for a base target by postponing its measurements, which costs additional qubits.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from .errors import FeatureNotAvailableError, ResourceLimitExceeded, ValidationError
from .quantum.circuit_ir import CircuitIR


@dataclass(frozen=True)
class Profile:
    name: str
    measure_midway: bool = False
    reset: bool = False
    conditions: bool = False
    max_qubits: int | None = None


BASE = Profile("base")
ADAPTIVE = Profile("adaptive", True, True, True)


def profile_problems(circuit: CircuitIR, profile: Profile = BASE) -> list[str]:
    """Every operation that the profile does not allow; empty if the circuit fits."""
    out, measured, written = [], set(), set()
    for k, i in enumerate(circuit):
        if i.name == "barrier":
            continue
        if i.condition is not None and not profile.conditions:
            out.append(f"operation {k}: {i.name} waits for bit {i.condition[0]}, but {profile.name} targets have no conditions")
        if i.name == "reset" and not profile.reset:
            out.append(f"operation {k}: {profile.name} targets have no reset")
        again = [q for q in i.qubits if q in measured]
        if again and not profile.measure_midway and i.name != "reset":
            out.append(f"operation {k}: {i.name} uses qubit {again[0]} after its measurement, but {profile.name} targets measure at the end only")
        if i.name == "measure":
            if set(i.clbits) & written and not profile.measure_midway:
                out.append(f"operation {k}: bit {sorted(set(i.clbits) & written)[0]} is recorded twice")
            measured |= set(i.qubits)
            written |= set(i.clbits)
        elif i.name == "reset":
            measured -= set(i.qubits)
    if profile.max_qubits is not None and circuit.n_qubits > profile.max_qubits:
        out.append(f"the circuit needs {circuit.n_qubits} qubits, the target has {profile.max_qubits}")
    return out


def lower_to_profile(circuit: CircuitIR, profile: Profile = BASE, *, postpone: bool = False, verify: bool | None = None) -> tuple[CircuitIR, dict[str, Any]]:
    """The circuit itself if it fits the profile, an error that lists the obstacles if not, or with ``postpone=True`` an equivalent without them."""
    start = time.perf_counter()
    problems = profile_problems(circuit, profile)
    if problems and not postpone:
        raise ValidationError(f"the circuit does not fit the {profile.name} profile: " + "; ".join(problems[:5]) + (f"; and {len(problems) - 5} more" if len(problems) > 5 else ""), details={"problems": problems})
    out = _postpone(circuit) if problems else circuit.copy()
    left = profile_problems(out, profile)
    if left:
        raise ResourceLimitExceeded(left[0]) if "qubits, the target" in left[0] else ValidationError(left[0])
    checked = None
    if problems and (verify or verify is None and out.n_qubits <= 14):
        from .frames_a24 import _close, _distribution
        try:
            checked = _close(_distribution(circuit), _distribution(out))
        except ResourceLimitExceeded:
            if verify:
                raise
        if checked is False:
            raise ValidationError("the rewritten circuit has other outcome probabilities")
    return out, {"profile": profile.name, "obstacles_removed": len(problems), "qubits": [circuit.n_qubits, out.n_qubits], "gates": [sum(i.is_gate for i in circuit), sum(i.is_gate for i in out)], "depth": [circuit.depth(), out.depth()],
                 "verified": checked, "seconds": time.perf_counter() - start}


def _postpone(circuit: CircuitIR) -> CircuitIR:
    from .quantum.simulator import instruction_matrix
    place, holder, width, ops = list(range(circuit.n_qubits)), {}, circuit.n_qubits, []
    for i in circuit:
        q = [place[w] for w in i.qubits]
        if i.condition is not None and not i.is_gate:
            raise FeatureNotAvailableError(f"a conditional {i.name} cannot be postponed")
        if i.name == "measure":
            for wire, b in zip(q, i.clbits):  # copy the value to a new wire, which nothing touches afterwards except as a control
                ops.append(("CNOT", [wire, width], (), None))
                holder[b] = width
                width += 1
        elif i.name == "reset":
            for w in i.qubits:  # carry on with a fresh qubit
                place[w] = width
                width += 1
        elif i.name != "barrier":
            if i.condition is None:
                ops.append((i.name, q, i.params, i.matrix))
            elif i.condition[0] not in holder:  # the bit is still 0
                if i.condition[1] == 0:
                    ops.append((i.name, q, i.params, i.matrix))
            else:
                u = instruction_matrix(i)
                m = np.eye(2 * len(u), dtype=complex)
                k = len(u) if i.condition[1] else 0
                m[k:k + len(u), k:k + len(u)] = u
                ops.append((None, [holder[i.condition[0]], *q], (), m))
    out = CircuitIR(width, circuit.n_clbits, name=circuit.name, global_phase=circuit.global_phase)
    for name, q, params, matrix in ops:
        if name is None:
            out.unitary(matrix, q)
        else:
            out.append(name, q, params, matrix=matrix)
    for b, w in sorted(holder.items()):
        out.measure(w, b)
    return out


__all__ = ["Profile", "BASE", "ADAPTIVE", "profile_problems", "lower_to_profile"]
