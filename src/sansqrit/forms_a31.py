"""Two circuits that do the same: a proof in small steps, and what can and cannot be said about where a circuit came from.

    r = explain_forms(a, b)
    print(r.text)          # the steps from a to b, each checked by itself
    r.origin["b"]          # "unavailable", unless the circuit carries a record of how it was made

A unitary does not contain its history: endless many circuits have the same one. So nothing here guesses which of two forms was
written by a person or which algorithm was meant. Only records that were kept are reported.
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from .errors import ResourceLimitExceeded, ValidationError
from .quantum.circuit_ir import CircuitIR


@dataclass(frozen=True)
class FormStep:
    """One replacement: ``before`` and ``after`` are gates on ``qubits``, and their matrices differ by at most ``difference``."""

    qubits: tuple[int, ...]
    before: tuple[str, ...]
    after: tuple[str, ...]
    reason: str
    difference: float


@dataclass(frozen=True)
class FormReport:
    equal: bool
    phase: float
    difference: float
    steps: tuple[FormStep, ...]
    counts: Mapping[str, Mapping[str, Any]]
    origin: Mapping[str, Any]

    @property
    def text(self) -> str:
        out = []
        if not self.equal:
            return f"The circuits differ: the largest difference of an entry is {self.difference:.3g}, whatever the common phase."
        phase = "" if abs(self.phase) < 1e-9 else f", up to the common phase {self.phase:.6g}"
        out.append(f"Both circuits have the same unitary (largest difference {self.difference:.1e}{phase}).")
        for name, c in self.counts.items():
            out.append(f"  {name}: {c['gates']} gates, {c['two_qubit_gates']} on two or more qubits, depth {c['depth']}")
        for k, s in enumerate(self.steps, 1):
            out.append(f"  {k}. on {', '.join(f'q{q}' for q in s.qubits)}: {' '.join(s.before) or 'nothing'}  =  {' '.join(s.after) or 'nothing'}   ({s.reason})")
        for name, o in self.origin.items():
            out.append(f"  origin of {name}: " + (o if isinstance(o, str) else ", ".join(f"{k} {v}" for k, v in o.items())))
        return "\n".join(out)


def _word(i: Any) -> str:
    p = "(" + ", ".join(f"{float(x):.4g}" for x in i.params) + ")" if i.params else ""
    return f"{i.name}{p}[{','.join(map(str, i.qubits))}]"


def _matrix(gates: list, qubits: tuple[int, ...], phase: float = 0.0) -> np.ndarray:
    at = {q: k for k, q in enumerate(qubits)}
    c = CircuitIR(max(1, len(qubits)), global_phase=phase)
    for i in gates:
        c.append(i.name, [at[q] for q in i.qubits], [float(p) for p in i.params], matrix=i.matrix)
    return np.asarray(c.unitary_matrix())


def _gap(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Common phase of a relative to b, and the largest difference without it."""
    overlap = np.vdot(b, a)
    phase = float(np.angle(overlap)) if abs(overlap) > 1e-12 else 0.0
    return phase, float(np.abs(a - np.exp(1j * phase) * b).max())


def _reason(before: list, after: list) -> str:
    x, y = Counter(map(_word, before)), Counter(map(_word, after))
    if x == y:
        return "the same gates in another order; they commute here"
    if not after or not before:
        return "these gates cancel"
    if len(after) < len(before) and len({q for i in before for q in i.qubits}) == 1:
        return "turns of one qubit in a row are one turn"
    if {i.name for i in before} == {i.name for i in after}:
        return "the same kinds of gates with other angles or places"
    return "one is the other written with other gates"


def _blocks(a: list, b: list, limit: int) -> list[tuple[list, list, tuple[int, ...]]]:
    """Split both lists into matching pieces. Equal gates at the front of all their qubits are taken off; the rest is cut into parts without common qubits."""
    a, b = list(a), list(b)
    changed = True
    while changed:
        changed = False
        for order in (1, -1):  # from the front and from the end
            busy: set[int] = set()
            for i in a[::order]:
                if not busy & set(i.qubits):
                    seen: set[int] = set()
                    for j in b[::order]:
                        if not seen & set(i.qubits) and _word(i) == _word(j) and i.matrix is j.matrix:
                            a = [x for x in a if x is not i]
                            b = [x for x in b if x is not j]
                            changed = True
                            break
                        seen |= set(j.qubits)
                busy |= set(i.qubits)
                if changed:
                    break
            if changed:
                break
    out, left = [], a + b
    while left:
        part = set(left[0].qubits)
        while True:
            more = {q for i in left if part & set(i.qubits) for q in i.qubits}
            if more <= part:
                break
            part |= more
        out.append(([i for i in a if set(i.qubits) <= part], [i for i in b if set(i.qubits) <= part], tuple(sorted(part))))
        left = [i for i in left if not set(i.qubits) <= part]
    return out


def _cut(a: list, b: list, qubits: tuple[int, ...]) -> list[tuple[list, list]]:
    """Cut two equal lists at points where the products so far agree, so that each step is short."""
    out = []
    while a or b:
        best = None
        left = [np.eye(1 << len(qubits), dtype=complex)]
        for i in a:
            left.append(_matrix([i], qubits) @ left[-1])
        right = [np.eye(1 << len(qubits), dtype=complex)]
        for i in b:
            right.append(_matrix([i], qubits) @ right[-1])
        for total in range(1, len(a) + len(b) + 1):
            for x in range(max(0, total - len(b)), min(len(a), total) + 1):
                if _gap(left[x], right[total - x])[1] < 1e-9:
                    best = (x, total - x)
                    break
            if best:
                break
        if best is None:  # cannot happen for equal lists, the whole is always a cut
            best = (len(a), len(b))
        out.append((a[:best[0]], b[:best[1]]))
        a, b = a[best[0]:], b[best[1]:]
    return out


def circuit_origin(circuit: Any) -> Any:
    """The record a compiler result, a compile service job or a circuit with labels carries, or the word "unavailable"."""
    for name in ("trace", "passes", "history"):
        kept = getattr(circuit, name, None)
        if kept:
            digest = getattr(circuit, "source_digest", None) or getattr(circuit, "digest", None)
            return {"steps": len(kept), "record": name, **({"source": digest} if isinstance(digest, str) else {})}
    c = getattr(circuit, "circuit", circuit)
    labels = sorted({i.label for i in getattr(c, "instructions", ()) if getattr(i, "label", None)})
    return {"labels": ", ".join(labels[:8]), "labelled_gates": sum(bool(i.label) for i in c.instructions)} if labels else "unavailable"


def explain_forms(a: Any, b: Any, *, max_qubits: int = 8, max_gates: int = 400, tolerance: float = 1e-9) -> FormReport:
    """Compare two circuits and, if they are equal, list the replacements that turn the first into the second."""
    from .interop import as_ir
    names, given = ("a", "b"), (a, b)
    ca, cb = (as_ir(getattr(x, "circuit", x)) for x in given)
    for c in (ca, cb):
        if not c.is_bound() or any(not i.is_gate and i.name != "barrier" or i.condition is not None for i in c):
            raise ValidationError("two circuits of gates with numbers for all angles are needed")
        if len(c) > max_gates:
            raise ResourceLimitExceeded(f"at most {max_gates} gates")
    if ca.n_qubits != cb.n_qubits:
        raise ValidationError("the circuits have different numbers of qubits")
    if ca.n_qubits > max_qubits:
        raise ResourceLimitExceeded(f"at most {max_qubits} qubits, because whole matrices are compared")
    phase, gap = _gap(np.asarray(ca.unitary_matrix()), np.asarray(cb.unitary_matrix()))
    counts = {k: {"gates": sum(i.is_gate for i in c), "two_qubit_gates": sum(i.is_gate and len(i.qubits) > 1 for i in c), "depth": c.depth()} for k, c in zip(names, (ca, cb))}
    origin = {k: circuit_origin(x) for k, x in zip(names, given)}
    steps: list[FormStep] = []
    if gap <= tolerance:
        for x, y, qubits in _blocks([i for i in ca if i.is_gate], [i for i in cb if i.is_gate], max_qubits):
            for before, after in _cut(x, y, qubits):
                used = tuple(sorted({q for i in before + after for q in i.qubits}))
                d = _gap(_matrix(before, used), _matrix(after, used))[1]
                if d > 100 * tolerance:
                    raise ValidationError("a step could not be confirmed")  # pragma: no cover - a defect, never expected
                steps.append(FormStep(used, tuple(map(_word, before)), tuple(map(_word, after)), _reason(before, after), d))
    return FormReport(gap <= tolerance, phase if math.pi - abs(phase) > 1e-12 else math.pi, gap, tuple(steps), counts, origin)


__all__ = ["FormStep", "FormReport", "circuit_origin", "explain_forms"]
