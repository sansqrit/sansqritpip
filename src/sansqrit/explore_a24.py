"""Protected regions that no pass may touch, and a search over several compilers that keeps every useful trade-off."""
from __future__ import annotations

import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .errors import ResourceLimitExceeded, SansqritError, ValidationError
from .quantum.circuit_ir import CircuitIR


def _same(a: CircuitIR, b: CircuitIR) -> bool:
    """Exact comparison up to a global phase: as unitaries, or as outcome probabilities if there are measurements."""
    if a.n_qubits > 8:
        raise ResourceLimitExceeded("exact comparison is limited to 8 qubits")
    if any(not i.is_gate and i.name != "barrier" or i.condition for c in (a, b) for i in c):
        from .frames_a24 import _close, _distribution
        return a.n_clbits == b.n_clbits and _close(_distribution(a), _distribution(b))
    n = max(a.n_qubits, b.n_qubits)
    wide = [c if c.n_qubits == n else CircuitIR(n).compose(c) for c in (a, b)]
    u, v = (c.unitary_matrix() for c in wide)
    return bool(abs(abs(np.vdot(u, v)) / len(u) - 1) < 1e-9)


def _copy(out: CircuitIR, i) -> None:
    out.append(i.name, i.qubits, i.params, clbits=i.clbits, condition=i.condition, matrix=i.matrix, label=i.label)


def compile_protected(circuit: CircuitIR, regions: Sequence[tuple[int, int]], *, target=None, native: Mapping[str, Any] | None = None, verify: bool | None = None) -> tuple[CircuitIR, dict[str, Any]]:
    """Compile everything outside ``regions``; operations ``start`` to ``stop - 1`` of each region stay as they are, in order and on their qubits.

    A region must already be legal for the target: a gate outside its basis, or on qubits that are not coupled, is an error and never
    rewritten. ``native`` names gates of the device that are not in the standard set, each with its matrix; in the circuit
    they are explicit matrices with that name as label. They are allowed inside regions only.
    """
    from .compiler import CompilerTarget, compile_circuit
    from .compiler_passes import validate_target
    from .quantum.simulator import instruction_matrix
    target, start, native = target or CompilerTarget(), time.perf_counter(), {k: np.asarray(v, dtype=complex) for k, v in (native or {}).items()}
    regions = [tuple(r) for r in regions]
    if any(len(r) != 2 or type(r[0]) is not int or type(r[1]) is not int or not 0 <= r[0] < r[1] <= len(circuit) for r in regions) or any(a[1] > b[0] for a, b in zip(regions, regions[1:])):
        raise ValidationError("regions are (start, stop) pairs within the circuit, in order and without overlap")
    pairs = None if target.coupling is None else {tuple(e) for e in target.coupling} | (set() if target.directed else {tuple(e)[::-1] for e in target.coupling})
    out, places, last = CircuitIR(circuit.n_qubits, circuit.n_clbits, name=circuit.name, global_phase=circuit.global_phase), [], 0

    def section(a, b):
        part = CircuitIR(circuit.n_qubits, circuit.n_clbits)
        for i in circuit.instructions[a:b]:
            if i.label in native:
                raise ValidationError(f"the native gate {i.label!r} stands outside a protected region")
            _copy(part, i)
        if len(part):
            done = compile_circuit(part, target=target).circuit
            out.global_phase += done.global_phase
            for i in done:
                _copy(out, i)
    for a, b in [*regions, (len(circuit), len(circuit))]:
        section(last, a)
        first = len(out)
        for k in range(a, b):
            i = circuit.instructions[k]
            if i.matrix is not None and i.label in native:
                if instruction_matrix(i).shape != native[i.label].shape or not np.allclose(instruction_matrix(i), native[i.label], atol=1e-10):
                    raise ValidationError(f"operation {k}: the matrix of {i.label!r} is not the declared one")
                if len(i.qubits) > 1 and pairs is not None and (len(i.qubits) > 2 or i.qubits not in pairs):
                    raise ValidationError(f"operation {k}: {i.label!r} acts on qubits {i.qubits}, which are not coupled")
            else:
                one = CircuitIR(circuit.n_qubits, circuit.n_clbits)
                _copy(one, i)
                try:
                    validate_target(one, target)
                except SansqritError as exc:
                    raise ValidationError(f"operation {k} of a protected region is not legal for {target.name}: {exc}") from None
            _copy(out, i)
        if b > a:
            places.append((first, len(out)))
        last = b
    checked = None
    if verify or verify is None and circuit.n_qubits <= 6:
        checked = _same(circuit, out)
        if not checked:
            raise ValidationError("the compiled circuit differs from its source")
    for (a, b), (c, d) in zip(regions, places):
        if [x.to_dict() for x in circuit.instructions[a:b]] != [x.to_dict() for x in out.instructions[c:d]]:
            raise ValidationError("a protected region was changed")
    return out, {"regions": places, "operations": [len(circuit), len(out)], "depth": [circuit.depth(), out.depth()], "verified": checked, "seconds": time.perf_counter() - start}


# ------------------------------------------------------------------ search over compilers
def _t_count(c: CircuitIR) -> int:
    ops = c.count_ops()
    return ops.get("T", 0) + ops.get("Tdg", 0) + 7 * (ops.get("Toffoli", 0) + ops.get("CCZ", 0))


METRICS: dict[str, Callable[[CircuitIR], float]] = {
    "gates": lambda c: sum(i.is_gate for i in c), "two_qubit_gates": lambda c: sum(i.is_gate and len(i.qubits) > 1 for i in c),
    "depth": lambda c: c.depth(), "t_count": _t_count, "qubits": lambda c: c.n_qubits}


class CompilerRegistry:
    """Named ways to compile. Each takes a circuit and returns a circuit."""

    def __init__(self, entries: Mapping[str, Callable[[CircuitIR], CircuitIR]] | None = None):
        self.entries = dict(entries or {})

    def add(self, name: str, compiler: Callable[[CircuitIR], CircuitIR]) -> None:
        if not name or name in self.entries or not callable(compiler):
            raise ValidationError("a compiler needs a new name and must be callable")
        self.entries[name] = compiler


def standard_compilers() -> CompilerRegistry:
    from .compiler import CompilerTarget, compile_circuit
    from .egraph_a24 import saturate
    from .frames_a24 import simplify_for_measurement
    from .typed_a24 import reuse_qubits
    return CompilerRegistry({
        "unchanged": lambda c: c.copy(), "peephole": lambda c: compile_circuit(c).circuit, "cnot and u3": lambda c: compile_circuit(c, target=CompilerTarget(basis=frozenset({"CNOT", "U3"}))).circuit,
        "saturation, few T gates": lambda c: saturate(c)[0], "saturation, few two-qubit gates": lambda c: saturate(c, cost={"CNOT": 50.0, "CZ": 50.0, "SWAP": 150.0})[0],
        "unmeasured parts removed": lambda c: simplify_for_measurement(c, outputs="bits", verify=False)[0], "qubits reused": lambda c: reuse_qubits(c, verify=False)[0]})


def pareto_search(circuit: CircuitIR, *, metrics: Sequence[str] = ("two_qubit_gates", "t_count", "depth"), registry: CompilerRegistry | None = None, seconds: float = 60.0) -> dict[str, Any]:
    """Run every compiler, check each result against the source, and keep those that no other valid result beats in all metrics.

    A result that is not equivalent is reported as ``wrong`` and never kept; one that a compiler refuses is ``not applicable``.
    """
    if not metrics or set(metrics) - set(METRICS) or not seconds > 0:
        raise ValidationError(f"metrics must be from {sorted(METRICS)}")
    registry = registry or standard_compilers()
    if not registry.entries:
        raise ValidationError("the registry has no compiler")
    if circuit.n_qubits > 8:
        raise ResourceLimitExceeded("results are checked exactly, which is limited to 8 qubits")
    start, rows = time.perf_counter(), []
    for name, compiler in registry.entries.items():
        row: dict[str, Any] = {"compiler": name}
        rows.append(row)
        if time.perf_counter() - start > seconds:
            row["status"] = "not run: time limit"
            continue
        before = time.perf_counter()
        try:
            c = compiler(circuit.copy())
            row["seconds"] = time.perf_counter() - before
            row["status"] = "valid" if _same(circuit, c) else "wrong"
        except SansqritError as exc:
            row["status"], row["reason"] = "not applicable", str(exc)
            continue
        except Exception as exc:  # a faulty compiler must not end the search
            row["status"], row["reason"] = "failed", f"{type(exc).__name__}: {exc}"
            continue
        row["metrics"], row["circuit"] = {m: METRICS[m](c) for m in metrics}, c
    valid = [r for r in rows if r["status"] == "valid"]
    point = lambda r: tuple(r["metrics"][m] for m in metrics)
    frontier, seen = [], set()
    for r in sorted(valid, key=lambda r: (point(r), rows.index(r))):
        p = point(r)
        if p not in seen and not any(all(a <= b for a, b in zip(point(o), p)) and point(o) != p for o in valid):
            seen.add(p)
            frontier.append(r)
    return {"frontier": frontier, "candidates": rows, "metrics": list(metrics), "seconds": time.perf_counter() - start}


__all__ = ["compile_protected", "METRICS", "CompilerRegistry", "standard_compilers", "pareto_search"]
