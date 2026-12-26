"""Derivatives through a simulation with tensor trains, so circuits with more qubits than a full state allows can be trained.

The circuit runs forward once as a chain of small tensors. Then the state and the state after the observable run backwards together;
every gate with an angle gives one inner product. This costs about three runs for all derivatives, where shifted circuits need two
runs for each. What is cut off is added up, and every derivative comes with a proven limit of its error. Only circuits with little
entanglement stay small; others reach ``max_bond`` and the limit grows, or an error is raised with ``exact=True``.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from .errors import FeatureNotAvailableError, ResourceLimitExceeded, ValidationError
from .quantum.circuit_ir import CircuitIR, Instruction
from .quantum.gradients import _values_map
from .quantum.parameters import ParameterExpression
from .quantum.simulator import instruction_matrix
from .structures_a29 import _PAULI, MovingTrain, Train, _gate_cores

__all__ = ["TrainGradient", "gradient_study", "ising_energy", "ising_model", "minimise_energy", "train_gradient"]

# Every angle enters a gate through waves exp(i m angle / 2) with m from -2 to 2. Five shifted gates give the derivative of such a function exactly.
_SHIFTS = 4 * math.pi * np.arange(5) / 5
_SLOPES = np.array([sum(0.5j * m * np.exp(-0.5j * m * t) for m in range(-2, 3)) / 5 for t in _SHIFTS]).real
_known_waves: dict[str, bool] = {}


@dataclass(frozen=True)
class TrainGradient:
    """Value and derivatives with a limit of the error for each, and what the calculation needed."""

    value: float
    gradient: np.ndarray
    value_error: float
    gradient_error: np.ndarray
    parameters: tuple
    report: dict[str, Any] = field(default_factory=dict)


def _slope(gate: Instruction, k: int) -> np.ndarray:
    """Derivative of a gate's matrix by its angle number k."""
    def at(shift):
        angles = [float(a) for a in gate.params]
        angles[k] += shift
        return instruction_matrix(Instruction(gate.name, gate.qubits, tuple(angles)))
    key = f"{gate.name} {len(gate.qubits)} {k}"
    if key not in _known_waves:
        value = sum(sum(np.exp(0.5j * m * (0.7 - t)) for m in range(-2, 3)) / 5 * at(t) for t in _SHIFTS)
        _known_waves[key] = bool(np.allclose(value, at(0.7), atol=1e-10))
    if not _known_waves[key]:
        raise FeatureNotAvailableError(f"the derivative of {gate.name} by angle {k} is not known here; write the gate with rotations")
    return sum(c * at(t) for c, t in zip(_SLOPES, _SHIFTS))


def _after(observable, cores, error: float, max_bond: int, tolerance: float) -> tuple[Train, float]:
    """The observable applied to a state as one chain, and a limit for its distance to the exact one."""
    n, parts, total = len(cores), [], 0.0
    for label, factor in observable.terms.items():
        if abs(complex(factor).imag) > 1e-12:
            raise ValidationError("the observable needs real factors")
        out = list(cores)
        for place, p in enumerate(label):  # the first letter belongs to the highest qubit, as the first tensor does
            if p != "I":
                out[place] = np.einsum("xy,ayb->axb", _PAULI[p], out[place])
        out[0] = out[0] * float(np.real(factor))
        total += abs(factor)
        parts.append(Train(tuple(out)))
    if not parts:
        raise ValidationError("the observable is empty")
    while len(parts) > 1:
        parts = [parts[k].add(parts[k + 1]).compress(max_bond=max_bond, tolerance=tolerance) if k + 1 < len(parts) else parts[k] for k in range(0, len(parts), 2)]
    return parts[0], float(parts[0].error + total * error)


def _between(bra, ket, tensors, lo: int) -> complex:
    """<bra| gate |ket> where the gate covers the places from lo on."""
    e = np.ones((1, 1), complex)
    hi = lo + len(tensors)
    for k in range(lo):
        e = np.tensordot(bra[k].conj(), np.tensordot(e, ket[k], axes=1), axes=((0, 1), (0, 1)))
    e = e[:, None, :]
    for k in range(lo, hi):
        t = np.tensordot(e, ket[k], axes=(2, 0))                          # bra, op, y, ket'
        t = np.tensordot(t, tensors[k - lo], axes=((1, 2), (0, 2)))       # bra, ket', x, op'
        e = np.tensordot(bra[k].conj(), t, axes=((0, 1), (0, 2))).transpose(0, 2, 1)
    e = e[:, 0, :]
    for k in range(hi, len(bra)):
        e = np.tensordot(bra[k].conj(), np.tensordot(e, ket[k], axes=1), axes=((0, 1), (0, 1)))
    return complex(e[0, 0])


def train_gradient(circuit: CircuitIR, observable, values, *, max_bond: int = 64, tolerance: float = 1e-10, exact: bool = False, keep: bool = False) -> TrainGradient:
    """Mean value of a sum of Pauli words and its derivative by every parameter of the circuit.

    ``keep=True`` keeps the state after every gate in place of calculating it backwards: more memory, a smaller error. Angles may be
    expressions of parameters. ``exact=True`` raises an error when ``max_bond`` would cut more than ``tolerance``.
    """
    n = circuit.n_qubits
    if observable.n_qubits != n or any(not i.is_gate and i.name != "barrier" or i.condition is not None for i in circuit):
        raise ValidationError("need a circuit of gates and an observable with as many qubits")
    if n > 200 or len(circuit.instructions) > 100_000:
        raise ResourceLimitExceeded("at most 200 qubits and 100000 gates")
    given = _values_map(circuit, values)
    names = tuple(circuit.parameters)
    if set(given) != set(names) or not np.isfinite(list(given.values())).all():
        raise ValidationError("give one finite value for each parameter")
    start = time.perf_counter()
    bound = circuit.bind(given, strict=True)
    gates = [(s, g) for s, g in zip(circuit.instructions, bound.instructions) if g.name != "barrier"]
    psi = MovingTrain(n, max_bond=max_bond, tolerance=tolerance, exact=exact)
    tape = []
    for _, g in gates:
        if keep:
            tape.append((tuple(psi.cores), psi.error))
        psi.apply(instruction_matrix(g), g.qubits)
    forward = time.perf_counter() - start
    after, wrong = _after(observable, psi.cores, psi.error, max_bond, tolerance)
    size = sum(abs(v) for v in observable.terms.values())
    value = Train(tuple(psi.cores)).overlap(after).real
    value_error = wrong * (1 + psi.error) + size * psi.error
    back = MovingTrain(n, after.cores, max_bond=max_bond, tolerance=tolerance, exact=exact, error=wrong)
    length = after.norm() + wrong
    grad, limit, position, peak = np.zeros(len(names)), np.zeros(len(names)), {p: k for k, p in enumerate(names)}, 0
    for index in range(len(gates) - 1, -1, -1):
        symbolic, gate = gates[index]
        u = instruction_matrix(gate)
        inner = []
        for k, angle in enumerate(symbolic.params):
            if not isinstance(angle, ParameterExpression) or not angle.parameters:
                continue
            m = _slope(gate, k) @ u.conj().T
            (lo, _), tensors = _gate_cores(n, m, gate.qubits)
            slope = 2 * _between(back.cores, psi.cores, tensors, lo).real
            bad = 2 * float(np.linalg.norm(m, 2)) * (back.error * (1 + psi.error) + length * psi.error)
            inner.append((angle, slope, bad))
        for angle, slope, bad in inner:
            for p in angle.parameters:
                f = float(angle.diff(p).evaluate(given))
                grad[position[p]] += f * slope
                limit[position[p]] += abs(f) * bad
        peak = max(peak, sum(c.nbytes for c in psi.cores) + sum(c.nbytes for c in back.cores))
        if keep:
            cores, error = tape[index]
            psi = MovingTrain(n, max_bond=max_bond, tolerance=tolerance)
            psi.cores, psi.error = list(cores), error
        else:
            psi.apply(u.conj().T, gate.qubits)
        back.apply(u.conj().T, gate.qubits)
    kept = {id(c): c.nbytes for cores, _ in tape for c in cores}
    return TrainGradient(float(value), grad, float(value_error), limit, names, {"seconds": time.perf_counter() - start, "forward_seconds": forward, "peak_bond": max(psi.peak, back.peak), "bytes": peak + sum(kept.values()), "kept_states": len(tape),
                                                                              "full_state_bytes": 16 * 2 ** n if n < 1000 else None, "gates": len(gates), "shots": 0})


# ------------------------------------------------------------------ training, with an exact answer to compare
def ising_model(n: int, field: float):
    """Open chain -sum Z Z - field sum X."""
    from .quantum.observables import PauliSum
    if not 2 <= n <= 200:
        raise ValidationError("2 to 200 spins")
    terms = {"I" * k + "ZZ" + "I" * (n - k - 2): -1.0 for k in range(n - 1)}
    terms.update({"I" * k + "X" + "I" * (n - k - 1): -float(field) for k in range(n)})
    return PauliSum(n, terms)


def ising_energy(n: int, field: float) -> float:
    """Exact lowest energy of that chain from free fermions: minus the sum of the singular values of an n x n matrix."""
    return -float(np.linalg.svd(np.diag(np.full(n, float(field))) + np.diag(np.ones(n - 1), 1), compute_uv=False).sum())


def _layers(n: int, layers: int) -> CircuitIR:
    from .quantum.parameters import Parameter
    c = CircuitIR(n, name="alternating layers")
    for q in range(n):
        c.h(q)
    for k in range(layers):
        a, b = Parameter(f"a{k}"), Parameter(f"b{k}")
        for first in (0, 1):
            for q in range(first, n - 1, 2):
                c.append("RZZ", [q, q + 1], [a])
        for q in range(n):
            c.append("Rx", [q], [b])
    return c


def minimise_energy(circuit: CircuitIR, observable, start: Sequence[float], *, steps: int = 100, rate: float = 0.05, **options: Any) -> dict[str, Any]:
    """Adam with ``train_gradient``. ``energies`` has one value for every step and the last one."""
    from .learn_a24 import adam
    if type(steps) is not int or not 1 <= steps <= 10_000 or not rate > 0:
        raise ValidationError("1 to 10000 steps and a positive rate")
    begin, worst = time.perf_counter(), 0.0

    def slope(w):
        nonlocal worst
        r = train_gradient(circuit, observable, list(w), **options)
        worst = max(worst, r.value_error)
        return r.value, r.gradient
    w, energies = adam(slope, start, steps=steps, rate=rate)
    last = train_gradient(circuit, observable, list(w), **options)
    return {"values": w, "energies": [*energies, last.value], "energy_error": max(worst, last.value_error), "steps": steps, "seconds": time.perf_counter() - begin, "report": last.report}


def gradient_study(widths: Sequence[int] = (6, 10, 14, 30), *, layers: int = 3, field: float = 1.0, steps: int = 60, seeds: Sequence[int] = (0, 1), max_bond: int = 32) -> list[dict[str, Any]]:
    """Time, bytes and result of training an Ising chain, next to a full state (up to 12 qubits), the exact energy and the best state without entanglement."""
    from .quantum.advanced import adjoint_gradient
    out = []
    for n in widths:
        c, h = _layers(n, layers), ising_model(n, field)
        w = list(np.random.default_rng(0).normal(0.3, 0.1, 2 * layers))
        r = train_gradient(c, h, w, max_bond=max_bond)
        kept = train_gradient(c, h, w, max_bond=max_bond, keep=True)
        row = {"qubits": n, "seconds": r.report["seconds"], "bytes": r.report["bytes"], "bytes_with_kept_states": kept.report["bytes"], "limit_of_error": float(r.gradient_error.max()), "peak_bond": r.report["peak_bond"]}
        if n <= 12:
            begin = time.perf_counter()
            full = adjoint_gradient(c, h, w)
            row.update(full_state_seconds=time.perf_counter() - begin, full_state_bytes=2 * 16 * 2 ** n, difference=float(np.abs(np.asarray(full.gradient) - r.gradient).max()))
        runs = [minimise_energy(c, h, np.random.default_rng(s).normal(0.3, 0.1, 2 * layers), steps=steps, max_bond=max_bond) for s in seeds]
        product = min(-(n - 1) * math.cos(t) ** 2 - field * n * math.sin(t) for t in np.linspace(0, math.pi / 2, 2001))
        row.update(energy=float(np.mean([v["energies"][-1] for v in runs])), spread=float(np.std([v["energies"][-1] for v in runs])), exact=ising_energy(n, field), without_entanglement=product, training_seconds=float(np.sum([v["seconds"] for v in runs])), seeds=list(seeds), steps=steps, shots=0)
        out.append(row)
    return out

