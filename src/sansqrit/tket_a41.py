"""Compile for a device with TKET and check what comes back (roadmap V2-154). Needs ``pip install sansqrit[pytket]``.

    result = tket_compile(circuit, [(0, 1), (1, 2), (2, 3)])
    result["circuit"], result["initial"], result["final"], result["before"], result["after"], result["equivalent"]

TKET's passes (Sivarajah et al., arXiv 2003.10611) optimise, place and route the circuit; the gates are then rewritten to CNOT,
Rz, SX and X. Sansqrit checks the result itself: every gate on two qubits must lie on an edge, and the result must equal the
source, with its qubits at the positions that TKET reports — as a matrix up to one global phase for circuits of gates, as exact
outcome probabilities for circuits with measurements. When the circuit is too wide for that, ``equivalent`` is ``None``.
"""
from __future__ import annotations

import time
from typing import Any, Iterable

import numpy as np

from .egraph_a41 import circuit_metrics
from .errors import FeatureNotAvailableError, ResourceLimitExceeded, ValidationError, VerificationError
from .interop import as_ir
from .quantum.circuit_ir import CircuitIR

__all__ = ["tket_compile"]


def _compact(circuit: CircuitIR, keep: Iterable[int]) -> tuple[CircuitIR, dict[int, int]]:
    """Only the qubits that carry a gate or are named in ``keep``."""
    used = sorted({q for i in circuit for q in i.qubits} | set(keep))
    at = {q: k for k, q in enumerate(used)}
    out = CircuitIR(len(used), circuit.n_clbits, global_phase=circuit.global_phase)
    for i in circuit:
        out.append(i.name, [at[q] for q in i.qubits], i.params, clbits=i.clbits, condition=i.condition, matrix=i.matrix,
                   label=i.label if i.is_gate else None)
    return out, at


def _equivalent(source: CircuitIR, out: CircuitIR, initial: list[int], final: list[int], tolerance: float) -> tuple[bool | None, str]:
    from .qir_a41 import _distribution
    small, at = _compact(out, [*initial, *final])
    n, width = source.n_qubits, small.n_qubits
    if any(i.name in ("measure", "reset") or i.condition is not None for i in source):
        if not any(i.name == "measure" for i in source):
            return None, "not compared: resets or conditions without a measurement"
        if width > 8:
            return None, "not compared: probabilities are exact on at most 8 qubits"
        a, b = _distribution(source, 8), _distribution(small, 8)
        off = 0.5 * sum(abs(a.get(k, 0.0) - b.get(k, 0.0)) for k in a.keys() | b.keys())
        return off <= tolerance, f"total variation distance {off:.3g}"
    if width > 10:
        return None, "not compared: matrices are built on at most 10 qubits"
    u, v = source.unitary_matrix(), small.unitary_matrix()

    def placed(value: int, where: list[int]) -> int:
        return sum(1 << at[where[k]] for k in range(n) if value >> k & 1)

    want = np.zeros((1 << width, 1 << n), dtype=complex)
    for x in range(1 << n):
        for y in range(1 << n):
            want[placed(y, final), x] = u[y, x]
    got = v[:, [placed(x, initial) for x in range(1 << n)]]
    k = np.unravel_index(np.argmax(np.abs(want)), want.shape)
    phase = got[k] / want[k]
    off = float(max(np.abs(got - want * phase).max(), abs(abs(phase) - 1)))
    return off <= tolerance, f"largest difference of matrix entries {off:.3g}"


def tket_compile(source, edges, *, width: int | None = None, level: int = 2, tolerance: float = 1e-8) -> dict[str, Any]:
    """``level`` 0 only places and routes, 1 also removes redundant gates, 2 runs TKET's full peephole optimisation."""
    from .bridges_a29 import _load, from_pytket, to_pytket
    c = as_ir(source)
    edges = [tuple(e) for e in edges]
    if not edges or any(len(e) != 2 or e[0] == e[1] or not all(type(q) is int and q >= 0 for q in e) for e in edges):
        raise ValidationError("give the connections as pairs of two different qubit numbers")
    if level not in (0, 1, 2):
        raise ValidationError("level is 0, 1 or 2")
    top = max(max(e) for e in edges) + 1
    width = top if width is None else width
    if type(width) is not int or width < top:
        raise ValidationError("width must hold every qubit of the connections")
    if c.n_qubits > width:
        raise ResourceLimitExceeded(f"the circuit has {c.n_qubits} qubits, the device {width}")
    tk = _load("pytket", "pytket", "pytket")
    from pytket.architecture import Architecture
    from pytket.circuit import OpType
    from pytket.passes import AutoRebase, DecomposeBoxes, DecomposeMultiQubitsCX, DefaultMappingPass, FullPeepholeOptimise, RemoveRedundancies, SequencePass
    from pytket.predicates import CompilationUnit
    started = time.perf_counter()
    passes = [DecomposeBoxes(), DecomposeMultiQubitsCX()]  # routing takes gates on at most two qubits
    if level == 2:
        passes.append(FullPeepholeOptimise(allow_swaps=False))
    passes += [DefaultMappingPass(Architecture(edges), delay_measures=False), AutoRebase({OpType.CX, OpType.Rz, OpType.SX, OpType.X, OpType.Measure, OpType.Reset})]
    if level:
        passes.append(RemoveRedundancies())
    unit = CompilationUnit(to_pytket(c))
    try:
        SequencePass(passes).apply(unit)
    except RuntimeError as e:
        raise FeatureNotAvailableError(f"TKET cannot compile this circuit: {e}") from e
    out_tk = unit.circuit.copy()
    # physical number of every wire; wires that TKET left unplaced take free numbers
    number = {q: q.index[0] for q in out_tk.qubits if q.reg_name == "node"}
    free = iter(sorted(set(range(width)) - set(number.values())))
    for q in out_tk.qubits:
        if q not in number:
            number[q] = next(free)
    initial = [number[unit.initial_map[tk.Qubit(k)]] for k in range(c.n_qubits)]
    final = [number[unit.final_map[tk.Qubit(k)]] for k in range(c.n_qubits)]
    out_tk.rename_units({q: tk.Qubit("p", n) for q, n in number.items()})
    present = set(number.values())
    for n in range(width):
        if n not in present:
            out_tk.add_qubit(tk.Qubit("p", n))
    out = from_pytket(out_tk)
    seconds = time.perf_counter() - started
    linked = {frozenset(e) for e in edges}
    off_edge = sorted({tuple(i.qubits) for i in out if i.is_gate and len(i.qubits) > 1 and frozenset(i.qubits) not in linked})
    if off_edge:
        raise VerificationError(f"TKET returned gates on qubits that are not connected: {off_edge}")
    equal, how = _equivalent(c, out, initial, final, tolerance)
    if equal is False:
        raise VerificationError(f"the compiled circuit differs from the source ({how})")
    return {"circuit": out, "initial": initial, "final": final, "width": width, "level": level, "connected": True,
            "before": circuit_metrics(c), "after": circuit_metrics(out), "equivalent": equal, "comparison": how, "seconds": seconds}
