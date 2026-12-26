"""Rewrites that use what is known about measurements: Pauli frames, and removal of operations that no measurement can notice."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .errors import FeatureNotAvailableError, ResourceLimitExceeded, ValidationError
from .quantum.circuit_ir import CircuitIR

_X, _Z = np.array([[0, 1], [1, 0]], dtype=complex), np.diag([1, -1]).astype(complex)


def _distribution(c: CircuitIR) -> dict[str, float]:
    """Exact probabilities of the recorded bits. Circuits that only measure at the end are read from the state, others branch by branch."""
    from .profiles_a24 import profile_problems
    if 6 < c.n_qubits <= 16 and not profile_problems(c):
        from .quantum.simulator import StatevectorSimulator
        gates = CircuitIR(c.n_qubits)
        gates.instructions = [i for i in c if i.is_gate]
        p = np.abs(np.asarray(StatevectorSimulator().statevector(gates))) ** 2
        index, bits = np.arange(len(p)), np.zeros(len(p), dtype=np.int64)
        for i in c:
            if i.name == "measure":
                for q, b in zip(i.qubits, i.clbits):
                    bits |= (index >> q & 1) << b
        total = np.bincount(bits, weights=p, minlength=1)
        return {format(k, f"0{c.n_clbits}b"): float(v) for k, v in enumerate(total) if v > 0}
    from .noise_a11 import NoiseModel, exact_noisy
    return exact_noisy(c, NoiseModel(calibration_id="noise-free"), max_branches=1 << 12, max_work=40_000_000)["probabilities"]


def _close(a: dict[str, float], b: dict[str, float]) -> bool:
    return all(abs(a.get(k, 0) - b.get(k, 0)) < 1e-9 for k in {*a, *b})


def _matrix(i) -> np.ndarray:
    from .quantum.simulator import instruction_matrix
    return instruction_matrix(i)


def _place(m: np.ndarray, k: int, n: int) -> np.ndarray:
    """One-qubit matrix on the k-th listed wire of an n-wire gate; the first listed wire is the most significant bit."""
    return np.kron(np.kron(np.eye(1 << k), m), np.eye(1 << (n - 1 - k)))


# ------------------------------------------------------------------ Pauli frames
@dataclass(frozen=True)
class FrameResult:
    """A circuit without the tracked Pauli gates, and how to compute the original bits from the recorded ones.

    ``outputs[b]`` is ``(constant, recorded bits)``: bit ``b`` of the source is the constant XOR those bits.
    ``final_frame[q]`` lists the same for the X and Z correction still due on qubit ``q``.
    """

    source: CircuitIR
    circuit: CircuitIR
    outputs: tuple[tuple[int, tuple[int, ...]], ...]
    final_frame: tuple[tuple[tuple[int, tuple[int, ...]], tuple[int, tuple[int, ...]]], ...]
    report: dict[str, Any] = field(default_factory=dict)

    def decode(self, bits: str) -> str:
        """Source bits, bit 0 on the right, for one recorded result."""
        if len(bits) != self.circuit.n_clbits or set(bits) - {"0", "1"}:
            raise ValidationError(f"expected {self.circuit.n_clbits} bits")
        r = [int(x) for x in reversed(bits)]
        return "".join(str((c + sum(r[k] for k in ks)) % 2) for c, ks in reversed(self.outputs))

    def verify(self) -> bool:
        """Exact comparison of the outcome probabilities, up to 6 qubits."""
        decoded: dict[str, float] = {}
        for bits, p in _distribution(self.circuit).items():
            decoded[self.decode(bits)] = decoded.get(self.decode(bits), 0.0) + p
        return _close(_distribution(self.source), decoded)


def track_pauli_frame(circuit: CircuitIR) -> FrameResult:
    """Remove X, Y and Z gates, also those that wait for a measured bit, by tracking them in software.

    The frame passes through every Clifford gate. In front of another gate that it does not commute with, it is applied as
    gates again. Every measurement gets its own recorded bit.
    """
    start = time.perf_counter()
    if any(i.name == "measure" and not i.clbits for i in circuit) or not circuit.n_clbits:
        raise ValidationError("frame tracking needs a circuit with recorded measurements")
    if not circuit.is_bound():
        raise ValidationError("bind every parameter first")
    n = circuit.n_qubits
    total = sum(len(i.qubits) for i in circuit if i.name == "measure")
    out = CircuitIR(n, max(total, 1), global_phase=circuit.global_phase)
    # A sum over GF(2) is an integer: bit 0 is the constant, bit k + 1 is recorded bit k.
    frame = [[0, 0] for _ in range(n)]
    value = [0] * circuit.n_clbits
    recorded = removed = applied = 0
    cache: dict[Any, Any] = {}

    def table(i):
        """For each X and Z on each wire of a Clifford gate, the Pauli it becomes; None if the gate is not Clifford."""
        key = (i.name, i.params) if i.matrix is None else None
        if key is not None and key in cache:
            return cache[key]
        u, k, rows = _matrix(i), len(i.qubits), []
        if k <= 3:
            for w in range(k):
                for p in (_X, _Z):
                    image = u @ _place(p, w, k) @ u.conj().T
                    row = _pauli(image, k)
                    if row is None:
                        rows = None
                        break
                    rows.append(row)
                if rows is None:
                    break
        result = rows or None
        if key is not None:
            cache[key] = result
        return result

    def flush(q: int) -> None:
        nonlocal applied
        for part, gate in ((1, "Z"), (0, "X")):
            f = frame[q][part]
            if f & 1:
                out.append(gate, [q]); applied += 1
            for k in range(recorded):
                if f >> (k + 1) & 1:
                    out.append(gate, [q], condition=(k, 1)); applied += 1
            frame[q][part] = 0
    for i in circuit:
        if i.name == "barrier":
            out.append("barrier", i.qubits)
        elif i.is_gate and i.name in {"X", "Y", "Z"}:
            on = 1
            if i.condition is not None:
                on = value[i.condition[0]] ^ (0 if i.condition[1] else 1)
            q = i.qubits[0]
            if i.name != "Z":
                frame[q][0] ^= on
            if i.name != "X":
                frame[q][1] ^= on
            removed += 1
        elif i.name == "measure" and i.condition is None:
            for q, b in zip(i.qubits, i.clbits):
                out.measure(q, recorded)
                value[b] = 1 << (recorded + 1) ^ frame[q][0]
                recorded += 1
        elif i.name == "reset" and i.condition is None:
            out.reset(i.qubits[0]) if len(i.qubits) == 1 else out.append("reset", i.qubits)
            for q in i.qubits:
                frame[q] = [0, 0]
        elif i.is_gate:
            condition = None
            if i.condition is not None:
                f = value[i.condition[0]]
                bits = [k for k in range(recorded) if f >> (k + 1) & 1]
                if len(bits) > 1:
                    raise FeatureNotAvailableError(f"a conditional {i.name} depends on a corrected bit made of {len(bits)} recorded bits; the circuit format holds conditions on one bit")
                if not bits:
                    if (f & 1) != i.condition[1]:
                        continue  # the condition is never met
                else:
                    condition = (bits[0], i.condition[1] ^ (f & 1))
            busy = [q for q in i.qubits if frame[q] != [0, 0]]
            rows = table(i) if busy and condition is None else None
            if busy and rows is None:
                u, k = _matrix(i), len(i.qubits)
                for w, q in enumerate(i.qubits):
                    if any(f and not np.allclose(u @ _place(p, w, k), _place(p, w, k) @ u, atol=1e-10) for f, p in zip(frame[q], (_X, _Z))):
                        flush(q)
            elif busy:
                new = [[0, 0] for _ in i.qubits]
                for w, q in enumerate(i.qubits):
                    for part in (0, 1):
                        if frame[q][part]:
                            for v, (x, z) in enumerate(rows[2 * w + part]):
                                new[v][0] ^= frame[q][part] * x
                                new[v][1] ^= frame[q][part] * z
                for q, f in zip(i.qubits, new):
                    frame[q] = f
            out.append(i.name, i.qubits, i.params, condition=condition, matrix=i.matrix, label=i.label)
        else:
            raise FeatureNotAvailableError(f"conditional {i.name} is not supported by frame tracking")

    def read(f: int):
        return f & 1, tuple(k for k in range(recorded) if f >> (k + 1) & 1)
    waits = lambda c: sum(i.condition is not None for i in c)
    report = {"pauli_gates_removed": removed, "pauli_gates_applied": applied, "gates": [sum(i.is_gate for i in circuit), sum(i.is_gate for i in out)], "depth": [circuit.depth(), out.depth()],
              "operations_waiting_for_a_measurement": [waits(circuit), waits(out)], "seconds": time.perf_counter() - start}
    return FrameResult(circuit, out, tuple(read(v) for v in value), tuple((read(x), read(z)) for x, z in frame), report)


def _pauli(m: np.ndarray, k: int):
    """(x, z) for each wire if ``m`` is a Pauli product up to sign or phase, else None."""
    row = int(np.argmax(np.abs(m[:, 0])))
    support = np.array([m[c ^ row, c] for c in range(1 << k)])
    if not np.allclose(np.abs(support), 1, atol=1e-9):
        return None
    signs = support / support[0]
    out = []
    for w in range(k):
        bit = 1 << (k - 1 - w)
        out.append((int(bool(row & bit)), int(signs[bit].real < 0)))
    want = np.array([(-1) ** sum(z for w, (_, z) in enumerate(out) if c >> (k - 1 - w) & 1) for c in range(1 << k)])
    return out if np.allclose(signs, want, atol=1e-9) else None


# ------------------------------------------------------------------ operations that no measurement notices
def _diagonal_on(u: np.ndarray, wires, k: int) -> bool:
    """True if ``u`` never changes the computational-basis value of the given listed wires."""
    mask = sum(1 << (k - 1 - w) for w in wires)
    index = np.arange(1 << k)
    return bool(np.all(np.abs(u[(index[:, None] & mask) != (index[None, :] & mask)]) < 1e-12))


def simplify_for_measurement(circuit: CircuitIR, *, outputs: str, verify: bool | None = None) -> tuple[CircuitIR, dict[str, Any]]:
    """Remove operations that cannot change any recorded bit.

    ``outputs`` must say what the caller will use: ``"bits"`` allows the rewrite; with ``"state"`` the quantum state is a result
    too, so the circuit is returned as it is. ``verify`` compares the exact outcome probabilities (default: up to 6 qubits).
    """
    start = time.perf_counter()
    if outputs not in {"bits", "state"}:
        raise ValidationError("outputs must be 'bits' or 'state'")
    if outputs == "state":
        return circuit.copy(), {"removed": [], "reason": "the final quantum state is an output, so nothing may be removed", "verified": None}
    if not any(i.name == "measure" for i in circuit):
        raise ValidationError("the circuit records no bits, so with outputs='bits' nothing would be left")
    if not circuit.is_bound():
        raise ValidationError("bind every parameter first")
    # Going backwards, each qubit is unused later, used only for its computational-basis value, or fully used.
    UNUSED, VALUE, FULL = 0, 1, 2
    use, keep, removed = [UNUSED] * circuit.n_qubits, [], []
    for k in range(len(circuit) - 1, -1, -1):
        i = circuit.instructions[k]
        if i.name == "measure":
            for q in i.qubits:
                use[q] = max(use[q], VALUE)
        elif i.name == "reset":
            if all(use[q] == UNUSED for q in i.qubits):
                removed.append(k)
                continue
            for q in i.qubits:
                use[q] = UNUSED if i.condition is None else FULL
        elif i.is_gate:
            u, n = _matrix(i), len(i.qubits)
            if all(use[q] != FULL for q in i.qubits) and _diagonal_on(u, [w for w, q in enumerate(i.qubits) if use[q] == VALUE], n):
                removed.append(k)
                continue
            for w, q in enumerate(i.qubits):
                use[q] = VALUE if use[q] != FULL and _diagonal_on(u, [w], n) else FULL
        keep.append(k)
    out = CircuitIR(circuit.n_qubits, circuit.n_clbits, name=circuit.name, global_phase=circuit.global_phase)
    for k in reversed(keep):
        i = circuit.instructions[k]
        out.append(i.name, i.qubits, i.params, clbits=i.clbits, condition=i.condition, matrix=i.matrix, label=i.label)
    checked = None
    if verify or verify is None and circuit.n_qubits <= 6:
        try:
            checked = _close(_distribution(circuit), _distribution(out))
        except ResourceLimitExceeded:
            if verify:
                raise
        if checked is False:
            raise ValidationError("the simplified circuit has other outcome probabilities")
    return out, {"removed": sorted(removed), "gates": [sum(i.is_gate for i in circuit), sum(i.is_gate for i in out)], "depth": [circuit.depth(), out.depth()], "verified": checked, "seconds": time.perf_counter() - start}


__all__ = ["FrameResult", "track_pauli_frame", "simplify_for_measurement"]
