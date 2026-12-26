"""The calculation behind every statevector: kernels that use the structure of a gate, and a switch back to the plain loop.

    with core_mode("reference"):       # the plain loop of Alpha 1 to 30
        circuit.statevector()
    with core_mode("check"):           # both, and an error if they differ
        ...

``SANSQRIT_CORE=reference`` sets the mode for a whole program. All functions of this package that simulate a circuit as a vector go
through ``StatevectorSimulator`` and with it through this module, so the switch reaches all algorithms at once.

A gate is taken apart into the parts of its matrix that do something. T touches half of the vector, CNOT moves a quarter to another
quarter, a controlled rotation works on the half where the control is 1. Nothing is approximated. Below 12 qubits the plain loop is
faster and is used for gates on one or two qubits; the mode "check" uses the kernels for every size.
"""
from __future__ import annotations

import contextvars
import os
from contextlib import contextmanager
from functools import lru_cache
from typing import Any, Iterator, Sequence

import numpy as np

from .errors import ValidationError, VerificationError

MODES = ("structured", "reference", "check")
SMALL = 12  # qubits; measured with tools/core_report.py


def _default() -> str:
    mode = os.environ.get("SANSQRIT_CORE", "structured")
    if mode not in MODES:
        raise ValidationError(f"SANSQRIT_CORE must be one of {', '.join(MODES)}")
    return mode


_mode: contextvars.ContextVar[str] = contextvars.ContextVar("sansqrit_core", default="")
stats = {"structured": 0, "reference": 0, "checked": 0}


def current_mode() -> str:
    return _mode.get() or _default()


@contextmanager
def core_mode(mode: str) -> Iterator[None]:
    """Use another way of calculating inside a ``with`` block; other threads are not affected."""
    if mode not in MODES:
        raise ValidationError(f"mode must be one of {', '.join(MODES)}")
    token = _mode.set(mode)
    try:
        yield
    finally:
        _mode.reset(token)


# ------------------------------------------------------------------ structure of a matrix
Part = tuple[str, tuple[int, ...], tuple[int, ...], Any]


def gate_parts(m: np.ndarray) -> tuple[Part, ...]:
    """Independent parts: ("scale", rows, rows, factor), ("move", targets, sources, factors) or ("mix", rows, rows, block)."""
    d = len(m)
    on = m != 0
    seen, out = np.zeros(d, bool), []
    scale: dict[complex, list[int]] = {}
    for r in range(d):
        if seen[r]:
            continue
        rows, cols = {r}, set(np.flatnonzero(on[r]).tolist())
        while True:  # rows and columns that are connected through entries
            more_rows = set(np.flatnonzero(on[:, sorted(cols)].any(1)).tolist()) if cols else set()
            more_cols = set(np.flatnonzero(on[sorted(rows | more_rows)].any(0)).tolist())
            if more_rows <= rows and more_cols <= cols and cols <= rows and rows <= cols:
                break
            rows |= more_rows | cols | more_cols
            cols |= more_cols | rows
        k = sorted(rows)
        seen[k] = True
        b = m[np.ix_(k, k)]
        if len(k) == 1:
            scale.setdefault(complex(b[0, 0]), []).append(k[0])
        elif (np.count_nonzero(b, axis=0) == 1).all() and (np.count_nonzero(b, axis=1) == 1).all():
            source = np.argmax(b != 0, 1)
            out.append(("move", tuple(k), tuple(k[j] for j in source), tuple(complex(b[i, j]) for i, j in enumerate(source))))
        else:
            out.append(("mix", tuple(k), tuple(k), b.copy()))
    return tuple([("scale", tuple(v), tuple(v), f) for f, v in scale.items() if f != 1] + out)


@lru_cache(maxsize=4096)
def _parts(raw: bytes, d: int) -> tuple[Part, ...]:
    return gate_parts(np.frombuffer(raw, complex).reshape(d, d))


def apply_structured(psi: np.ndarray, n: int, m: np.ndarray, qubits: Sequence[int]) -> np.ndarray:
    """Apply a gate to a writable vector in place. The first qubit is the highest bit of the matrix. Returns the vector."""
    k = len(qubits)
    m = np.ascontiguousarray(m, dtype=complex)
    order = sorted(range(k), key=lambda j: -qubits[j])  # axes of the view run from the highest qubit down
    shape, at = [], n
    for j in order:
        shape += [1 << (at - qubits[j] - 1), 2]
        at = qubits[j]
    shape[0] = -1  # several vectors one after the other are fine
    t = psi.reshape(*shape, 1 << at)

    def view(row: int) -> np.ndarray:
        index: list[Any] = [slice(None)] * (2 * k + 1)
        for axis, j in enumerate(order):
            index[2 * axis + 1] = row >> (k - 1 - j) & 1
        return t[tuple(index)]
    for kind, rows, sources, x in _parts(m.tobytes(), len(m)):
        if kind == "scale":
            for r in rows:
                view(r)[...] *= x
        elif kind == "move":
            done = set()
            for start in range(len(rows)):  # follow each cycle; one copy per cycle is enough
                if rows[start] in done:
                    continue
                first, r = view(rows[start]).copy(), rows[start]
                while True:
                    j = rows.index(r)
                    source, f = sources[j], x[j]
                    done.add(r)
                    out = view(r)
                    if source == rows[start]:
                        np.multiply(first, f, out=out)
                        break
                    np.multiply(view(source), f, out=out)
                    r = source
        elif len(rows) == 2:
            a, b = view(rows[0]), view(rows[1])
            old = a.copy()
            np.multiply(a, x[0, 0], out=a)
            a += x[0, 1] * b
            np.multiply(b, x[1, 1], out=b)
            old *= x[1, 0]
            b += old
        else:
            old = np.stack([view(r) for r in rows])
            new = (x @ old.reshape(len(rows), -1)).reshape(old.shape)
            for j, r in enumerate(rows):
                view(r)[...] = new[j]
    return psi


def _controls_only(name: str, count: int) -> bool:
    return name in {"MCX", "MCZ", "C3X", "C4X"} and count > 10


def evolve_structured(circuit: Any, psi: np.ndarray, *, always: bool = True) -> np.ndarray:
    """Gates of a static circuit on a copy of a vector. ``always=False`` leaves small cases to the plain loop."""
    from .quantum.simulator import instruction_matrix, plain_apply
    n = circuit.n_qubits
    plain = not always and n < SMALL
    psi = np.array(psi, dtype=complex)
    for i in circuit.instructions:
        if i.name in {"barrier", "measure"}:
            continue
        if _controls_only(i.name, len(i.qubits)):  # any number of controls, without a matrix
            index = [slice(None)] * n
            for q in i.qubits[:-1]:
                index[n - 1 - q] = 1
            part = psi.reshape((2,) * n)[tuple(index)]
            axis = sum(1 for q in range(i.qubits[-1] + 1, n) if q not in i.qubits)
            if i.name == "MCZ":
                part[(slice(None),) * axis + (1,)] *= -1
            else:
                part[...] = np.flip(part, axis).copy()
            continue
        if plain and len(i.qubits) <= 2:
            psi = plain_apply(psi, n, instruction_matrix(i), i.qubits)
        else:
            apply_structured(psi, n, instruction_matrix(i), i.qubits)
    if circuit.global_phase:
        psi *= np.exp(1j * circuit.global_phase)
    return psi


def step(psi: np.ndarray, n: int, m: np.ndarray, qubits: Sequence[int]) -> np.ndarray:
    """One gate on a vector that stays as it is; the result is a new one. ``apply_matrix`` calls this."""
    from .quantum.simulator import plain_apply
    mode = current_mode()
    if mode == "reference" or mode == "structured" and n < SMALL and len(qubits) <= 2:
        return plain_apply(psi, n, m, tuple(qubits))
    out = apply_structured(np.array(psi, dtype=complex), n, m, qubits)
    if mode == "check":
        want = plain_apply(psi, n, m, tuple(qubits))
        stats["checked"] += 1
        if out.shape != want.shape or not np.abs(out - want).max() <= 1e-11 * (1 + np.abs(want).max()):
            raise VerificationError("the two ways of calculating one gate differ")
    return out


def evolve(circuit: Any, psi: np.ndarray, reference: Any) -> np.ndarray:
    """Called by ``StatevectorSimulator`` after its own checks. ``reference`` runs the plain loop."""
    mode = current_mode()
    if mode == "reference":
        stats["reference"] += 1
        return reference(circuit, psi)
    out = evolve_structured(circuit, psi, always=mode == "check")
    stats["structured"] += 1
    if mode == "check" and not any(_controls_only(i.name, len(i.qubits)) for i in circuit.instructions):
        want = reference(circuit, psi)
        gap = float(np.abs(out - want).max()) if len(want) else 0.0
        stats["checked"] += 1
        if not gap <= 1e-11 * (1 + len(circuit.instructions) ** 0.5):
            raise VerificationError(f"the two ways of calculating differ by {gap}", details={"difference": gap, "circuit": circuit.name})
    return out


__all__ = ["MODES", "current_mode", "core_mode", "gate_parts", "apply_structured", "evolve_structured", "step", "evolve", "stats"]
