"""Clifford circuits at scale: stored tableaus with expectation values, and bulk sampling with noise from one reference run.

Both take Clifford gates only, also written as rotations by multiples of a quarter turn. Any other gate raises an error that names it;
use ``Emulator`` for those circuits.
"""
from __future__ import annotations

import hashlib
import math
import zlib
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np

from .errors import FeatureNotAvailableError, ResourceLimitExceeded, ValidationError
from .quantum.circuit_ir import CircuitIR
from .stabilizer import _CLIFFORD_WORDS, StabilizerEngine

__all__ = ["PauliNoise", "SampleTable", "StabilizerState", "frame_sample", "stim_text"]

_QUARTER = {"Rz": [(), ("S",), ("Z",), ("Sdg",)], "Phase": [(), ("S",), ("Z",), ("Sdg",)], "U1": [(), ("S",), ("Z",), ("Sdg",)],
            "Rx": [(), ("H", "S", "H"), ("X",), ("H", "Sdg", "H")], "Ry": [(), ("Z", "H"), ("Y",), ("H", "Z")]}
_NATIVE = {"I", "X", "Y", "Z", "H", "S", "Sdg", "CNOT", "CZ", "SWAP"}


def _words(k: int, i) -> list[tuple]:
    """The gate as words over H, S, Sdg, Paulis, CNOT, CZ and SWAP on circuit wires, first to last, up to a global phase."""
    if i.name in _NATIVE:
        return [(i.name, *i.qubits)]
    if i.name in _CLIFFORD_WORDS:
        return [(w, *(i.qubits[a] for a in wires)) for w, *wires in _CLIFFORD_WORDS[i.name]]
    if i.name in _QUARTER:
        turns = i.numeric_params()[0] / (math.pi / 2)
        if abs(turns - round(turns)) < 1e-12 * max(1.0, abs(turns)):
            return [(w, i.qubits[0]) for w in _QUARTER[i.name][round(turns) % 4]]
    raise FeatureNotAvailableError(f"instruction {k} ({i.name}) is not a Clifford gate; use Emulator for this circuit")


def _circuit(circuit) -> CircuitIR:
    from .interop import as_ir
    c = as_ir(circuit)
    if not c.is_bound():
        raise ValidationError("give every parameter a value first")
    return c


# ------------------------------------------------------------------------- stored tableau
@dataclass(frozen=True)
class StabilizerState:
    """The state after a Clifford circuit, as 2n Pauli operators. n qubits take n(4n+2)/8 bytes before compression."""

    n_qubits: int
    x: tuple[int, ...]
    z: tuple[int, ...]
    sign: tuple[int, ...]

    @classmethod
    def from_circuit(cls, circuit, *, max_qubits: int = 5000) -> "StabilizerState":
        c = _circuit(circuit)
        if c.n_qubits > max_qubits:
            raise ResourceLimitExceeded(f"the tableau is limited to {max_qubits} qubits")
        from .planner_a31 import enter
        enter("stabilizer", c.n_qubits)
        e = StabilizerEngine(c.n_qubits)
        for k, i in enumerate(c):
            if i.name == "barrier":
                continue
            if not i.is_gate or i.condition is not None:
                raise FeatureNotAvailableError(f"instruction {k} ({i.name}) is not a plain gate; sample circuits with measurements with frame_sample")
            for w in _words(k, i):
                e.apply(*w)
        e.history.clear()
        return cls(c.n_qubits, tuple(e.x), tuple(e.z), tuple(p // 2 for p in e.phase))

    def _engine(self, seed=None) -> StabilizerEngine:
        e = StabilizerEngine(self.n_qubits, seed)
        e.x, e.z, e.phase = list(self.x), list(self.z), [2 * s for s in self.sign]
        return e

    def expectation(self, pauli: Mapping[int, str]) -> int:
        """Expectation value of a product of Pauli operators, for example ``{0: "Z", 3: "X"}``. It is always -1, 0 or 1."""
        tx = tz = 0
        for q, p in pauli.items():
            if type(q) is not int or not 0 <= q < self.n_qubits or p not in {"I", "X", "Y", "Z"}:
                raise ValidationError("expected qubit numbers with I, X, Y or Z")
            tx |= (p in "XY") << q
            tz |= (p in "YZ") << q
        n = self.n_qubits
        anti = lambda k: ((self.x[k] & tz).bit_count() + (self.z[k] & tx).bit_count()) & 1  # noqa: E731
        if any(anti(k) for k in range(n, 2 * n)):
            return 0
        e = self._engine()
        acc = (0, 0, 0)
        for k in range(n):
            if anti(k):
                acc = e._multiply_rows(acc, e._row(n + k))
        if acc[:2] != (tx, tz):
            raise ValidationError("the stored tableau is inconsistent")
        return 1 - acc[2]

    def sample(self, shots: int, *, seed: int | None = None) -> "SampleTable":
        """Measure all qubits ``shots`` times. Bit k of the table is qubit k."""
        rng, words = _shots(shots, self.n_qubits, seed)
        e = self._engine(int(rng.integers(1 << 62)))
        first = [e.measure(q) for q in range(self.n_qubits)]
        basis: dict[int, int] = {}
        for v in self.x[self.n_qubits:]:
            while v:
                top = v.bit_length() - 1
                if top not in basis:
                    basis[top] = v
                    break
                v ^= basis[top]
        out = np.zeros((self.n_qubits, words), np.uint64)
        for q, b in enumerate(first):
            if b:
                out[q] = ~np.uint64(0)
        for v in basis.values():
            r = _random(rng, words)
            rows = [q for q in range(v.bit_length()) if v >> q & 1]
            out[rows] ^= r
        return SampleTable(out, shots)

    def to_bytes(self) -> bytes:
        size = (self.n_qubits + 7) // 8
        raw = b"".join(v.to_bytes(size, "little") for v in (*self.x, *self.z)) + sum(s << k for k, s in enumerate(self.sign)).to_bytes((2 * self.n_qubits + 7) // 8, "little")
        body = b"SQTB\x01" + self.n_qubits.to_bytes(4, "little") + zlib.compress(raw, 6)
        return body + hashlib.sha256(body).digest()

    @classmethod
    def from_bytes(cls, data: bytes, *, max_qubits: int = 5000) -> "StabilizerState":
        """Read a stored tableau; damage and tableaus that describe no state are refused."""
        data = bytes(data)
        if len(data) < 41 or data[:5] != b"SQTB\x01" or hashlib.sha256(data[:-32]).digest() != data[-32:]:
            raise ValidationError("not a stored tableau, or damaged")
        n = int.from_bytes(data[5:9], "little")
        if not 1 <= n <= max_qubits:
            raise ResourceLimitExceeded(f"the tableau is limited to {max_qubits} qubits")
        size, signs = (n + 7) // 8, (2 * n + 7) // 8
        want = 4 * n * size + signs
        z = zlib.decompressobj()
        try:
            raw = z.decompress(data[9:-32], want + 1)
        except zlib.error as e:
            raise ValidationError("the stored tableau is damaged") from e
        if len(raw) != want or not z.eof:
            raise ValidationError("the stored tableau has a wrong length")
        rows = [int.from_bytes(raw[k * size:(k + 1) * size], "little") for k in range(4 * n)]
        s = int.from_bytes(raw[-signs:], "little")
        if any(v >> n for v in rows) or s >> 2 * n:
            raise ValidationError("the stored tableau has bits outside its size")
        state = cls(n, tuple(rows[:2 * n]), tuple(rows[2 * n:]), tuple(s >> k & 1 for k in range(2 * n)))
        # generators commute, and each partner anticommutes with its own generator only
        xm, zm = (np.array([[v >> q & 1 for q in range(n)] for v in part], np.float64) for part in (state.x, state.z))
        product = (xm @ zm.T + zm @ xm.T).astype(np.int64) & 1
        good = np.zeros((2 * n, 2 * n), np.int64)
        good[np.arange(n), n + np.arange(n)] = good[n + np.arange(n), np.arange(n)] = 1
        if not np.array_equal(product, good):
            raise ValidationError("the stored tableau describes no state")
        return state


def _shots(shots, rows, seed):
    if type(shots) is not int or not 1 <= shots <= 1 << 30:
        raise ValidationError("shots must be between 1 and 2^30")
    words = (shots + 63) // 64
    if words * max(rows, 1) * 8 > 1 << 31:
        raise ResourceLimitExceeded("the table of samples would exceed 2 GiB; take fewer shots per call")
    return np.random.default_rng(seed), words


def _random(rng, words) -> np.ndarray:
    return rng.integers(0, 1 << 64, words, dtype=np.uint64)


# ------------------------------------------------------------------------- samples
@dataclass(frozen=True)
class SampleTable:
    """Measured bits, 64 shots per number: ``words[b]`` holds bit b of all shots."""

    words: np.ndarray
    shots: int
    report: dict[str, Any] = field(default_factory=dict)

    @property
    def n_bits(self) -> int:
        return len(self.words)

    def bits(self) -> np.ndarray:
        """Array of 0 and 1 with one row per shot and one column per bit."""
        return np.unpackbits(self.words.astype("<u8").view(np.uint8).reshape(self.n_bits, -1), axis=1, bitorder="little")[:, :self.shots].T

    def counts(self) -> dict[str, int]:
        """Counts of bit strings with bit 0 on the right."""
        packed = np.packbits(self.bits()[:, ::-1], axis=1) if self.n_bits else np.zeros((self.shots, 0), np.uint8)
        pad = -self.n_bits % 8
        out: Counter = Counter(row.tobytes() for row in packed)
        return {"".join(format(b, "08b") for b in k)[:8 * packed.shape[1] - pad]: v for k, v in sorted(out.items())}

    def parity(self, bits) -> np.ndarray:
        """XOR of the listed bits for every shot, as an array of 0 and 1. This is how a detector or a logical value is read."""
        bits = list(bits)
        if any(type(b) is not int or not 0 <= b < self.n_bits for b in bits):
            raise ValidationError("unknown bit")
        row = np.bitwise_xor.reduce(self.words[bits], axis=0) if bits else np.zeros(self.words.shape[1], np.uint64)
        return np.unpackbits(row.astype("<u8").view(np.uint8), bitorder="little")[:self.shots]


@dataclass(frozen=True)
class PauliNoise:
    """Errors for Clifford sampling: a random Pauli after a one-qubit gate, after a two-qubit gate, and a wrong recorded bit.

    ``one`` and ``two`` are the chances that any of the 3 or 15 non-trivial Pauli errors happens; each is equally likely.
    """

    one: float = 0.0
    two: float = 0.0
    readout: float = 0.0

    def __post_init__(self):
        for v in (self.one, self.two, self.readout):
            if not isinstance(v, (int, float)) or not 0 <= v <= 1:
                raise ValidationError("error rates must be between 0 and 1")

    def to_model(self, circuit):
        """The same errors as a ``noise_a11.NoiseModel`` for the exact simulator of small circuits."""
        from .noise_a11 import NoiseModel
        c = _circuit(circuit)
        paulis = [np.eye(2), np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])]
        channels = {}
        for i in c:
            if i.is_gate:
                p, n = (self.one, 1) if len(i.qubits) == 1 else (self.two, 2)
                if len(i.qubits) > 2:
                    raise FeatureNotAvailableError("gates on more than two qubits are not Clifford gates")
                ops = paulis if n == 1 else [np.kron(a, b) for a in paulis for b in paulis]
                channels[i.name] = [math.sqrt(1 - p) * ops[0]] + [math.sqrt(p / (len(ops) - 1)) * o for o in ops[1:]]
        flip = [[1 - self.readout, self.readout], [self.readout, 1 - self.readout]]
        return NoiseModel(calibration_id="pauli", gate_channels=channels, readout={q: flip for q in range(c.n_qubits)})


def _hits(rng, shots: int, p: float) -> np.ndarray:
    """The shots in which an event of probability p happens."""
    if p <= 0:
        return np.zeros(0, np.int64)
    if p > 0.05:
        return np.flatnonzero(rng.random(shots) < p)
    # gaps between events are geometric, which needs random numbers for the events only
    out, at = [], -1
    while at < shots:
        gaps = rng.geometric(p, max(16, int(1.2 * shots * p) + 16))
        places = at + np.cumsum(gaps)
        out.append(places)
        at = int(places[-1])
    all_ = np.concatenate(out)
    return all_[all_ < shots]


def _flip(row: np.ndarray, places: np.ndarray) -> None:
    np.bitwise_xor.at(row, places >> 6, np.uint64(1) << (places & 63).astype(np.uint64))


def frame_sample(circuit, shots: int, *, noise: PauliNoise | None = None, seed: int | None = None) -> SampleTable:
    """Sample a Clifford circuit with measurements, resets and Pauli gates that wait for a bit.

    The circuit is simulated once without noise. All shots then only follow which Pauli operator separates them from that run, 64
    shots at a time, so the cost per shot does not contain the tableau. Bits that are never measured are 0.
    """
    c, noise = _circuit(circuit), noise or PauliNoise()
    if not isinstance(noise, PauliNoise):
        raise ValidationError("noise must be a PauliNoise")
    if not c.n_clbits or not any(i.name == "measure" for i in c):
        raise ValidationError("the circuit measures nothing")
    rng, words = _shots(shots, 2 * c.n_qubits + c.n_clbits, seed)
    steps = [(k, i, _words(k, i) if i.is_gate else None) for k, i in enumerate(c) if i.name != "barrier"]
    for k, i, _ in steps:
        if i.condition is not None and i.name not in {"X", "Y", "Z", "I"}:
            raise FeatureNotAvailableError(f"instruction {k} ({i.name}) waits for a bit; only X, Y and Z may do that here")
    engine = StabilizerEngine(c.n_qubits, int(rng.integers(1 << 62)))
    x = np.zeros((c.n_qubits, words), np.uint64)
    z = np.stack([_random(rng, words) for _ in range(c.n_qubits)])  # Z has no effect on |0>, and random Z makes later outcomes random
    kept = np.zeros((c.n_clbits, words), np.uint64)  # recorded bit XOR reference bit
    reference = [0] * c.n_clbits
    ones = ~np.uint64(0)
    errors = 0
    for _k, i, ops in steps:
        if i.name == "measure":
            for q, b in zip(i.qubits, i.clbits):
                reference[b] = engine.measure(q)
                kept[b] = x[q]
                wrong = _hits(rng, shots, noise.readout)
                errors += len(wrong)
                _flip(kept[b], wrong)
                z[q] ^= _random(rng, words)
            continue
        if i.name == "reset":
            for q in i.qubits:
                if engine.measure(q):
                    engine.apply("X", q)
                x[q] = 0
                z[q] = _random(rng, words)
            continue
        ran = None
        if i.condition is None:
            for name, *q in ops:
                engine.apply(name, *q)
                if name == "H":
                    x[q[0]], z[q[0]] = z[q[0]].copy(), x[q[0]].copy()
                elif name in {"S", "Sdg"}:
                    z[q[0]] ^= x[q[0]]
                elif name == "CNOT":
                    x[q[1]] ^= x[q[0]]
                    z[q[0]] ^= z[q[1]]
                elif name == "CZ":
                    z[q[0]] ^= x[q[1]]
                    z[q[1]] ^= x[q[0]]
                elif name == "SWAP":
                    x[q], z[q] = x[q[::-1]], z[q[::-1]]
        else:
            b, value = i.condition
            q = i.qubits[0]
            if reference[b] == value:
                engine.apply(i.name, q)
            if i.name in {"X", "Y"}:
                x[q] ^= kept[b]
            if i.name in {"Z", "Y"}:
                z[q] ^= kept[b]
            ran = kept[b] if reference[b] != value else kept[b] ^ ones
        n = len(i.qubits)
        places = _hits(rng, shots, noise.one if n == 1 else noise.two)
        if ran is not None and len(places):
            places = places[(ran[places >> 6] >> (places & 63).astype(np.uint64) & np.uint64(1)).astype(bool)]
        if len(places):
            errors += len(places)
            which = rng.integers(1, 4 ** n, len(places))
            for j, q in enumerate(i.qubits):
                p = which >> 2 * j & 3
                _flip(x[q], places[(p == 1) | (p == 2)])
                _flip(z[q], places[p >= 2])
    out = kept ^ np.array([ones if r else np.uint64(0) for r in reference], np.uint64)[:, None]
    return SampleTable(out, shots, {"errors": errors, "reference": "".join(map(str, reversed(reference)))})


def stim_text(circuit, *, noise: PauliNoise | None = None) -> str:
    """The same circuit and noise in the text format of Stim, for a comparison or a decoder. Measured bits appear in the order of measurement."""
    c, noise = _circuit(circuit), noise or PauliNoise()
    lines, last, count = [], {}, 0
    names = {"Sdg": "S_DAG", "CNOT": "CX"}
    for k, i in enumerate(c):
        if i.name == "barrier":
            lines.append("TICK")
        elif i.name == "measure":
            for q, b in zip(i.qubits, i.clbits):
                lines.append(f"M{f'({noise.readout!r})' if noise.readout else ''} {q}")
                last[b] = count
                count += 1
        elif i.name == "reset":
            lines.append("R " + " ".join(map(str, i.qubits)))
        elif i.condition is not None:
            b, value = i.condition
            if i.name not in {"X", "Y", "Z"} or b not in last or (noise.one and i.name != "I"):
                raise FeatureNotAvailableError(f"instruction {k} ({i.name}) with this condition or noise has no counterpart in Stim")
            if not value:
                lines.append(f"{i.name} {i.qubits[0]}")
            lines.append(f"C{i.name} rec[{last[b] - count}] {i.qubits[0]}")
        else:
            lines.extend(f"{names.get(w, w)} {' '.join(map(str, q))}" for w, *q in _words(k, i))
            p = noise.one if len(i.qubits) == 1 else noise.two
            if p:
                lines.append(f"DEPOLARIZE{len(i.qubits)}({p!r}) {' '.join(map(str, i.qubits))}")
    return "\n".join(lines) + "\n"
