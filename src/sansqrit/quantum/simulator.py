"""Dense statevector reference backend (register V2-072, V2-046, ME-038, ME-062, FP-06).

An independent NumPy implementation used as the correctness oracle for the
sparse, MPS, stabilizer and density engines. It refuses, before allocating,
any state that would exceed the memory budget (``ResourceLimitExceeded``).
Mid-circuit measurement, reset and classically conditioned gates are supported
by per-shot trajectory simulation.
"""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from ..errors import ResourceLimitExceeded, ValidationError
from .circuit_ir import CircuitIR, Instruction
from .matrices import gate_matrix

DEFAULT_MAX_QUBITS = 26
BYTES_PER_AMPLITUDE = 16


def statevector_bytes(n_qubits: int) -> int:
    return BYTES_PER_AMPLITUDE * (1 << n_qubits)


def _guard(n_qubits: int, max_qubits: int, what: str = "dense statevector") -> None:
    if n_qubits > max_qubits:
        raise ResourceLimitExceeded(
            f"{what} for {n_qubits} qubits needs {statevector_bytes(n_qubits):,} bytes (limit {max_qubits} qubits)",
            details={"qubits": n_qubits, "bytes": statevector_bytes(n_qubits),
                     "alternatives": ["stabilizer (Clifford only)", "mps (low entanglement)", "sparse (few nonzero amplitudes)",
                                      "hierarchical (independent blocks)"]})


def apply_matrix(psi: np.ndarray, n: int, u: np.ndarray, qubits: tuple[int, ...]) -> np.ndarray:
    """Apply a k-qubit matrix (first listed qubit = most significant matrix bit) to a flat state. The input stays as it is."""
    from ..core_a31 import step
    return step(psi, n, u, qubits)


def plain_apply(psi: np.ndarray, n: int, u: np.ndarray, qubits: tuple[int, ...]) -> np.ndarray:
    """The same without looking at the structure of the matrix: the reference for the core."""
    k = len(qubits)
    if k == 1:  # the two common cases avoid tensordot's axis bookkeeping
        t = psi.reshape(-1, 2, 1 << qubits[0])
        out = np.empty(t.shape, dtype=complex)
        out[:, 0] = u[0, 0] * t[:, 0] + u[0, 1] * t[:, 1]
        out[:, 1] = u[1, 0] * t[:, 0] + u[1, 1] * t[:, 1]
        return out.reshape(-1)
    if k == 2:
        a, b = qubits
        high, low = max(a, b), min(a, b)
        t = psi.reshape(-1, 2, 1 << (high - low - 1), 2, 1 << low).transpose((1, 3, 0, 2, 4) if a > b else (3, 1, 0, 2, 4))
        shape = t.shape
        out = (u @ t.reshape(4, -1)).reshape(shape)
        return out.transpose((2, 0, 3, 1, 4) if a > b else (2, 1, 3, 0, 4)).reshape(-1)
    t = psi.reshape((2,) * n)
    axes = [n - 1 - q for q in qubits]
    ut = u.reshape((2,) * (2 * k))
    out = np.tensordot(ut, t, axes=(list(range(k, 2 * k)), axes))
    out = np.moveaxis(out, list(range(k)), axes)
    return out.reshape(-1)


def instruction_matrix(ins: Instruction) -> np.ndarray:
    if ins.name == "unitary":
        return np.asarray(ins.matrix, dtype=complex)
    if len(ins.qubits) > 10:
        raise ResourceLimitExceeded("explicit local gate matrix exceeds 10-wire reference limit; decompose controlled gates")
    return gate_matrix(ins.name, ins.numeric_params(), len(ins.qubits))


def plain_evolution(circuit: CircuitIR, psi: np.ndarray) -> np.ndarray:
    """Gate after gate without looking at their structure: the reference for every other way of calculating."""
    for ins in circuit.instructions:
        if ins.name not in {"barrier", "measure"}:
            psi = plain_apply(psi, circuit.n_qubits, instruction_matrix(ins), ins.qubits)
    return psi * np.exp(1j * circuit.global_phase) if circuit.global_phase else psi


class StatevectorSimulator:
    """Exact dense simulator. ``max_qubits`` bounds memory (26 qubits = 1 GiB of complex128)."""

    name = "statevector-reference"
    exact = True

    def __init__(self, *, max_qubits: int = DEFAULT_MAX_QUBITS, seed: int | None = None) -> None:
        self.max_qubits = max_qubits
        self.rng = np.random.default_rng(seed)

    def initial_state(self, n: int, initial: Any = None) -> np.ndarray:
        _guard(n, self.max_qubits)
        from ..planner_a31 import enter
        enter("dense", n)
        if initial is None:
            psi = np.zeros(1 << n, dtype=complex)
            psi[0] = 1.0
            return psi
        psi = np.asarray(initial, dtype=complex).reshape(-1)
        if psi.size != 1 << n:
            raise ValidationError(f"initial state has {psi.size} amplitudes, expected {1 << n}")
        norm = np.linalg.norm(psi)
        if not np.isfinite(norm) or norm == 0:
            raise ValidationError("initial state must be finite and non-zero")
        return psi / norm

    def statevector(self, circuit: CircuitIR, initial: Any = None) -> np.ndarray:
        """Final state of a circuit without mid-circuit measurement (final measurements are ignored)."""
        if circuit.has_mid_circuit_measurement():
            raise ValidationError("statevector() cannot represent dynamic circuits; use run(shots=...)")
        n = circuit.n_qubits
        psi = self.initial_state(n, initial)
        for ins in circuit.instructions:
            if ins.name in {"barrier", "measure"}:
                continue
            if ins.name == "reset" or ins.condition is not None:
                raise ValidationError("statevector() cannot represent reset or conditioned gates; use run(shots=...)")
        from ..core_a31 import evolve
        return evolve(circuit, psi, plain_evolution)

    def probabilities(self, circuit: CircuitIR) -> np.ndarray:
        return np.abs(self.statevector(circuit)) ** 2

    def run(self, circuit: CircuitIR, shots: int = 1024, *, seed: int | None = None) -> dict[str, int]:
        """Sample classical-bit outcomes. Without measurements, all qubits are measured."""
        if shots <= 0:
            raise ValidationError("shots must be positive")
        rng = np.random.default_rng(seed) if seed is not None else self.rng
        measures = [i for i in circuit.instructions if i.name == "measure"]
        dynamic=circuit.has_mid_circuit_measurement() or any(i.name=="reset" or i.condition is not None for i in circuit)
        if not measures and not dynamic:
            p = self.probabilities(circuit)
            p = p / p.sum()
            idx = rng.choice(len(p), size=shots, p=p)
            vals, cnt = np.unique(idx, return_counts=True)
            return {format(int(v), f"0{circuit.n_qubits}b"): int(c) for v, c in zip(vals, cnt)}
        if not dynamic:
            # one exact simulation, then sample the measured qubits
            p = self.probabilities(circuit)
            p = p / p.sum()
            idx = rng.choice(len(p), size=shots, p=p)
            counts: dict[str, int] = {}
            ncl = circuit.n_clbits
            for basis in idx:
                bits = [0] * ncl
                for m in measures:
                    for q, c in zip(m.qubits, m.clbits):
                        bits[c] = (int(basis) >> q) & 1
                key = "".join(str(b) for b in reversed(bits))
                counts[key] = counts.get(key, 0) + 1
            return counts
        counts = {}
        for _ in range(shots):
            key = self._trajectory(circuit, rng)
            counts[key] = counts.get(key, 0) + 1
        return counts

    def _trajectory(self, circuit: CircuitIR, rng: np.random.Generator) -> str:
        n = circuit.n_qubits
        psi = self.initial_state(n)
        bits = [0] * circuit.n_clbits
        idx = np.arange(1 << n)
        for ins in circuit.instructions:
            if ins.name == "barrier":
                continue
            if ins.condition is not None and bits[ins.condition[0]] != ins.condition[1]:
                continue
            if ins.name in {"measure", "reset"}:
                for j, q in enumerate(ins.qubits):
                    mask = ((idx >> q) & 1).astype(bool)
                    p1 = float(np.sum(np.abs(psi[mask]) ** 2))
                    outcome = int(rng.random() < p1)
                    keep = mask if outcome else ~mask
                    psi = np.where(keep, psi, 0)
                    psi = psi / np.linalg.norm(psi)
                    if ins.name == "measure":
                        bits[ins.clbits[j]] = outcome
                    elif outcome:
                        psi = apply_matrix(psi, n, gate_matrix("X"), (q,))
                continue
            psi = apply_matrix(psi, n, instruction_matrix(ins), ins.qubits)
        if not any(i.name == "measure" for i in circuit.instructions):
            p = np.abs(psi)**2
            return format(int(rng.choice(len(p), p=p/p.sum())), f"0{n}b")
        return "".join(str(b) for b in reversed(bits))


def circuit_unitary(circuit: CircuitIR, *, max_qubits: int = 12) -> np.ndarray:
    """Full unitary of a gate-only circuit (bounded to avoid memory explosion, CMP-135/ME-038)."""
    n = circuit.n_qubits
    if n > max_qubits:
        raise ResourceLimitExceeded(f"full unitary for {n} qubits refused (limit {max_qubits})",
                                    details={"qubits": n, "alternatives": ["statevector on chosen inputs", "equivalence by random states"]})
    dim = 1 << n
    cols = np.eye(dim, dtype=complex)
    sim = StatevectorSimulator(max_qubits=max_qubits)
    gates = CircuitIR(n, 0, [i for i in circuit.instructions if i.name not in {"barrier"}], circuit.name,
                      global_phase=circuit.global_phase)
    for ins in gates.instructions:
        if not ins.is_gate or ins.condition is not None:
            raise ValidationError("circuit_unitary needs a gate-only circuit")
    return np.column_stack([sim.statevector(gates, cols[:, k]) for k in range(dim)])


def equivalent(a: CircuitIR, b: CircuitIR, *, up_to_global_phase: bool = True, tol: float = 1e-8,
               max_qubits: int = 10, random_states: int = 8, seed: int = 7) -> bool:
    """Circuit equivalence check (V2-165). Exact unitary for small circuits, random-state test otherwise."""
    if a.n_qubits != b.n_qubits:
        return False
    if a.n_qubits <= max_qubits:
        ua, ub = circuit_unitary(a, max_qubits=max_qubits), circuit_unitary(b, max_qubits=max_qubits)
        if up_to_global_phase:
            k = np.argmax(np.abs(ua.reshape(-1)))
            if abs(ub.reshape(-1)[k]) < tol:
                return False
            ph = ub.reshape(-1)[k] / ua.reshape(-1)[k]
            ua = ua * ph
        return bool(np.allclose(ua, ub, atol=tol))
    _guard(a.n_qubits, DEFAULT_MAX_QUBITS, "equivalence random-state test")
    rng = np.random.default_rng(seed)
    sim = StatevectorSimulator()
    for _ in range(random_states):
        v = rng.normal(size=1 << a.n_qubits) + 1j * rng.normal(size=1 << a.n_qubits)
        sa, sb = sim.statevector(a, v), sim.statevector(b, v)
        ov = abs(np.vdot(sa, sb))
        if (up_to_global_phase and abs(ov - 1) > 1e-6) or (not up_to_global_phase and not np.allclose(sa, sb, atol=1e-6)):
            return False
    return True


def statevector_from_legacy_engine(engine: Any) -> np.ndarray:
    """Dense vector from any 0.3.x engine exposing ``amplitudes()`` (for differential tests)."""
    n = engine.n_qubits
    psi = np.zeros(1 << n, dtype=complex)
    for k, a in engine.amplitudes().items():
        psi[int(k)] = a
    return psi


def run_counts(circuit: CircuitIR, shots: int = 1024, seed: int | None = None, **kw: Mapping) -> dict[str, int]:
    return StatevectorSimulator(seed=seed).run(circuit, shots)
