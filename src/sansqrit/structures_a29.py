"""Compressed states and matrices: tensor trains (MPS and MPO), and decision diagrams whose qubit order changes while a circuit runs.

Both represent every amplitude, but only structured problems stay small. Sizes are limited, and a limit that is reached raises an
error; nothing is cut off silently. A tensor train that was shortened says by how much it can differ.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
import tracemalloc
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .errors import FeatureNotAvailableError, ResourceLimitExceeded, UnboundParameterError, ValidationError, VerificationError
from .quantum.circuit_ir import CircuitIR
from .quantum.simulator import instruction_matrix
from .weighted_dd import ZERO, DDManager, DDMatrix

__all__ = ["FormReport", "NearManager", "OrderedDiagram", "Train", "apply_diagram", "circuit_diagram", "compare_forms", "sift"]

_TRAIN = b"SQTT\x01"
_PAULI = {"I": np.eye(2, dtype=complex), "X": np.array([[0, 1], [1, 0]], complex), "Y": np.array([[0, -1j], [1j, 0]]), "Z": np.diag([1.0 + 0j, -1])}


def _svd(m):
    try:
        return np.linalg.svd(m, full_matrices=False)
    except np.linalg.LinAlgError:  # rare; the slower method converges
        from scipy.linalg import svd
        return svd(m, full_matrices=False, lapack_driver="gesvd")


def _keep(s, budget2: float, max_bond: int) -> tuple[int, float]:
    """How many singular values to keep so that the squares of the others stay within the budget, and what they add up to."""
    tail = np.r_[np.cumsum(s[::-1] ** 2)[::-1], 0.0]
    k = min(max(1, int(np.flatnonzero(tail <= budget2)[0])), max_bond)
    return k, float(tail[k])


@dataclass(frozen=True)
class Train:
    """A state (MPS) or a square matrix (MPO) on n qubits as a chain of tensors, the highest qubit first.

    A tensor has the shape (left bond, 2, right bond) for a state and (left bond, 2, 2, right bond) with row before column for a
    matrix. ``error`` bounds the distance (Frobenius norm) to the exact object that the chain stands for, apart from rounding errors.
    """

    cores: tuple[np.ndarray, ...]
    error: float = 0.0
    history: dict[str, Any] = field(default_factory=dict)

    # ----------------------------------------------------------------- building
    @classmethod
    def from_dense(cls, array, *, max_bond: int = 1024, tolerance: float = 0.0) -> "Train":
        """Decompose a vector or square matrix. ``tolerance`` is the allowed relative distance."""
        a = np.asarray(array, complex)
        n = a.shape[0].bit_length() - 1 if a.ndim in (1, 2) and a.shape[0] else 0
        if a.ndim not in (1, 2) or any(d != 1 << n for d in a.shape) or n < 1 or not np.isfinite(a).all():
            raise ValidationError("expected a finite vector or square matrix for at least one qubit")
        if a.size > 1 << 26:
            raise ResourceLimitExceeded("the array has more than 2^26 entries")
        _settings(max_bond, tolerance)
        if a.ndim == 2:
            t = a.reshape((2,) * (2 * n)).transpose([x for k in range(n) for x in (k, n + k)])
        else:
            t = a.reshape((2,) * n)
        shape = (2, 2) if a.ndim == 2 else (2,)
        d = 2 ** a.ndim
        norm = float(np.linalg.norm(a))
        budget = (tolerance * norm) ** 2 / max(1, n - 1)
        rest, r, cores, lost = t.reshape(1, -1), 1, [], 0.0
        for _ in range(n - 1):
            u, s, v = _svd(rest.reshape(r * d, -1))
            k, cut = _keep(s, budget, max_bond)
            lost += cut
            cores.append(u[:, :k].reshape(r, *shape, k))
            rest, r = s[:k, None] * v[:k], k
        cores.append(rest.reshape(r, *shape, 1))
        return cls(tuple(cores), math.sqrt(lost))

    @classmethod
    def from_terms(cls, n_qubits: int, terms: Iterable[tuple[complex, Mapping[int, str]]], *, max_bond: int = 1024, tolerance: float = 1e-12) -> "Train":
        """A sum of Pauli products, for example ``[(0.5, {0: "Z", 1: "Z"}), (1.0, {0: "X"})]``. It is never written out as a matrix."""
        _width(n_qubits)
        if n_qubits > 1000:
            raise ResourceLimitExceeded("the norm of a matrix on more than 1000 qubits does not fit in a double")
        _settings(max_bond, tolerance)
        parts = []
        for factor, pauli in terms:
            if any(type(q) is not int or not 0 <= q < n_qubits or p not in _PAULI for q, p in pauli.items()) or not np.isfinite(complex(factor)):
                raise ValidationError("a term is a finite number with qubit numbers and I, X, Y or Z")
            cores = [_PAULI[pauli.get(q, "I")].reshape(1, 2, 2, 1) for q in reversed(range(n_qubits))]
            cores[0] = complex(factor) * cores[0]
            parts.append(cls(tuple(cores)))
        if not parts:
            raise ValidationError("a sum needs at least one term")
        while len(parts) > 1:  # pairwise, so that no bond grows with the number of terms
            parts = [parts[k].add(parts[k + 1]).compress(max_bond=max_bond, tolerance=tolerance) if k + 1 < len(parts) else parts[k] for k in range(0, len(parts), 2)]
        return parts[0]

    @classmethod
    def from_circuit(cls, circuit, *, max_bond: int = 256, tolerance: float = 1e-12, exact: bool = False) -> "Train":
        """The state after a circuit of gates. ``tolerance`` is the allowed loss per cut; ``exact=True`` raises an error when ``max_bond`` would cut more."""
        c = _gates(circuit, 10_000)
        _settings(max_bond, tolerance)
        n = c.n_qubits
        from .planner_a31 import enter
        enter("train", n)
        chain, start = MovingTrain(n, max_bond=max_bond, tolerance=tolerance, exact=exact), time.perf_counter()
        chain.cores[0] = chain.cores[0] * np.exp(1j * c.global_phase)
        for i in c:
            if i.name != "barrier":
                chain.apply(instruction_matrix(i), i.qubits)
        return cls(tuple(chain.cores), chain.error, {"seconds": time.perf_counter() - start, "peak_bond": chain.peak, "gates": len(c)})

    # --------------------------------------------------------------- properties
    @property
    def n_qubits(self) -> int:
        return len(self.cores)

    @property
    def is_matrix(self) -> bool:
        return self.cores[0].ndim == 4

    def report(self) -> dict[str, Any]:
        """Number of tensors, bonds, bytes and the bound on the error."""
        bonds = [c.shape[-1] for c in self.cores[:-1]]
        return {"tensors": len(self.cores), "max_bond": max(bonds, default=1), "bonds": bonds, "bytes": sum(c.nbytes for c in self.cores), "error": self.error,
                "relative_error": self.error / size if (size := self.norm()) else 0.0, **self.history}

    def entry(self, row: int, column: int | None = None) -> complex:
        n = self.n_qubits
        if (column is not None) != self.is_matrix or any(type(x) is not int or not 0 <= x < 1 << n for x in (row, column if self.is_matrix else 0)):
            raise ValidationError("a state takes one index and a matrix two, within its size")
        v = np.ones((1, 1), complex)
        for k, c in enumerate(self.cores):
            s = n - 1 - k
            v = v @ (c[:, row >> s & 1, column >> s & 1] if self.is_matrix else c[:, row >> s & 1])
        return complex(v[0, 0])

    def to_dense(self, *, max_entries: int = 1 << 24) -> np.ndarray:
        n = self.n_qubits
        if (1 << n * (2 if self.is_matrix else 1)) > max_entries:
            raise ResourceLimitExceeded("the dense array would exceed the limit")
        v = self.cores[0][0]
        for c in self.cores[1:]:
            v = np.tensordot(v, c, axes=1)
        v = v[..., 0]
        return v.transpose([*range(0, 2 * n, 2), *range(1, 2 * n, 2)]).reshape(1 << n, 1 << n) if self.is_matrix else v.reshape(-1)

    def to_bytes(self) -> bytes:
        """All numbers without loss, with a checksum."""
        head = json.dumps({"shapes": [c.shape for c in self.cores], "error": self.error}).encode()
        raw = _TRAIN + len(head).to_bytes(4, "little") + head + b"".join(np.ascontiguousarray(c, "<c16").tobytes() for c in self.cores)
        return raw + hashlib.sha256(raw).digest()

    @classmethod
    def from_bytes(cls, data: bytes, *, max_bytes: int = 1 << 30) -> "Train":
        """Read a stored train; damaged data and chains that do not fit together are refused."""
        if not isinstance(data, bytes) or len(data) < len(_TRAIN) + 36 or not data.startswith(_TRAIN):
            raise ValidationError("not a stored tensor train")
        if len(data) > max_bytes:
            raise ResourceLimitExceeded("the stored train is larger than the limit")
        if hashlib.sha256(memoryview(data)[:-32]).digest() != data[-32:]:
            raise ValidationError("the stored train is damaged")
        at = len(_TRAIN) + 4
        size = int.from_bytes(data[at - 4:at], "little")
        try:
            head = json.loads(data[at:at + size])
            shapes, error = [tuple(s) for s in head["shapes"]], float(head["error"])
        except (ValueError, KeyError, TypeError) as e:
            raise ValidationError("the stored train has a damaged head") from e
        good = 1 <= len(shapes) <= 10_000 and all(len(s) == len(shapes[0]) in (3, 4) and all(type(d) is int and d > 0 for d in s) and set(s[1:-1]) == {2} for s in shapes)
        if not good or shapes[0][0] != 1 or shapes[-1][-1] != 1 or any(a[-1] != c[0] for a, c in zip(shapes, shapes[1:])) or not 0 <= error < math.inf:
            raise ValidationError("the tensors of the stored train do not fit together")
        at += size
        if at + 16 * sum(math.prod(s) for s in shapes) + 32 != len(data):
            raise ValidationError("the stored train has a wrong length")
        cores = []
        for s in shapes:
            c = np.frombuffer(data, "<c16", math.prod(s), at).reshape(s).astype(complex)
            if not np.isfinite(c).all():
                raise ValidationError("the stored train has numbers that are not finite")
            cores.append(c)
            at += 16 * c.size
        return cls(tuple(cores), error)

    def apply(self, vector) -> np.ndarray:
        """This matrix times an ordinary vector with all its entries."""
        v = np.asarray(vector, complex)
        if not self.is_matrix or v.shape != (1 << self.n_qubits,):
            raise ValidationError("expected a matrix and a vector of its size")
        t = v.reshape(1, 1, -1)  # (rows done, bond, columns to do)
        for c in self.cores:
            left, bond, rest = t.shape
            t = np.tensordot(t.reshape(left, bond, 2, rest // 2), c, axes=((1, 2), (0, 2)))  # rows done, to do, row, bond
            t = t.transpose(0, 2, 3, 1).reshape(2 * left, c.shape[-1], rest // 2)
        return t.reshape(-1)

    # --------------------------------------------------------------- arithmetic
    def _like(self, other):
        if not isinstance(other, Train) or other.n_qubits != self.n_qubits:
            raise ValidationError("the trains have different sizes")

    def scale(self, factor: complex) -> "Train":
        if not np.isfinite(complex(factor)):
            raise ValidationError("the factor must be finite")
        return Train((self.cores[0] * complex(factor), *self.cores[1:]), self.error * abs(factor))

    def add(self, other: "Train") -> "Train":
        self._like(other)
        if self.is_matrix != other.is_matrix:
            raise ValidationError("a state and a matrix cannot be added")
        n, out = self.n_qubits, []
        for k, (a, b) in enumerate(zip(self.cores, other.cores)):
            if n == 1:
                out.append(a + b)
                break
            la, ra, lb, rb = a.shape[0], a.shape[-1], b.shape[0], b.shape[-1]
            t = np.zeros((1 if k == 0 else la + lb, *a.shape[1:-1], 1 if k == n - 1 else ra + rb), complex)
            t[:la, ..., :ra] = a
            t[0 if k == 0 else la:, ..., 0 if k == n - 1 else ra:] += b
            out.append(t)
        return Train(tuple(out), self.error + other.error)

    def __matmul__(self, other: "Train") -> "Train":
        """Matrix times matrix or state. The bonds multiply; ``compress`` afterwards."""
        self._like(other)
        if not self.is_matrix:
            raise ValidationError("the left factor must be a matrix")
        size = sum(a.shape[0] * b.shape[0] * a.shape[-1] * b.shape[-1] * (4 if other.is_matrix else 2) for a, b in zip(self.cores, other.cores))
        if size > 1 << 27:
            raise ResourceLimitExceeded("the product would exceed 2 GiB; compress the factors first")
        rule = "axyb,cyzd->acxzbd" if other.is_matrix else "axyb,cyd->acxbd"
        out = []
        for a, b in zip(self.cores, other.cores):
            t = np.einsum(rule, a, b)
            out.append(t.reshape(a.shape[0] * b.shape[0], *t.shape[2:-2], a.shape[-1] * b.shape[-1]))
        # |AB - A'B'| <= |A - A'| |B| + |A'| |B - B'|, with the Frobenius norm of the stored factors
        error = self.error * (other.norm() + other.error) + self.norm() * other.error if self.error or other.error else 0.0
        return Train(tuple(out), error)

    def compress(self, *, max_bond: int = 1024, tolerance: float = 0.0) -> "Train":
        """The best shorter chain, cut by cut. The relative loss stays within ``tolerance`` unless ``max_bond`` forces more; ``error`` has the truth."""
        _settings(max_bond, tolerance)
        cores = list(self.cores)
        n = len(cores)
        for k in range(n - 1):
            shape = cores[k].shape
            q, m = np.linalg.qr(cores[k].reshape(-1, shape[-1]))
            cores[k] = q.reshape(*shape[:-1], -1)
            cores[k + 1] = np.tensordot(m, cores[k + 1], axes=1)
        budget = (tolerance * float(np.linalg.norm(cores[-1]))) ** 2 / max(1, n - 1)
        lost = 0.0
        for k in range(n - 1, 0, -1):
            shape = cores[k].shape
            u, s, v = _svd(cores[k].reshape(shape[0], -1))
            r, cut = _keep(s, budget, max_bond)
            lost += cut
            cores[k] = v[:r].reshape(r, *shape[1:])
            cores[k - 1] = np.tensordot(cores[k - 1], u[:, :r] * s[:r], axes=1)
        return Train(tuple(cores), self.error + math.sqrt(lost), dict(self.history))

    def overlap(self, other: "Train") -> complex:
        """Inner product, the first factor conjugated. For matrices this is the trace of A† B."""
        self._like(other)
        if self.is_matrix != other.is_matrix:
            raise ValidationError("a state and a matrix have no inner product")
        e = np.ones((1, 1), complex)
        for a, b in zip(self.cores, other.cores):
            t = np.tensordot(e, b, axes=1)
            axes = list(range(t.ndim - 1))
            e = np.tensordot(a.conj(), t, axes=(axes, axes))
        return complex(e[0, 0])

    def norm(self) -> float:
        return math.sqrt(max(self.overlap(self).real, 0.0))

    def fidelity(self, other: "Train") -> float:
        """Squared overlap divided by both norms; for matrices this compares them up to a factor."""
        a, b = self.norm(), other.norm()
        if not a or not b:
            raise ValidationError("a zero object has no fidelity")
        return min(1.0, abs(self.overlap(other)) ** 2 / (a * b) ** 2)

    def sample(self, shots: int, *, seed: int | None = None) -> dict[str, int]:
        """Counts of measuring all qubits of a state, qubit 0 on the right. Each shot is drawn independently and costs n small products."""
        if self.is_matrix or type(shots) is not int or not 1 <= shots <= 10_000_000:
            raise ValidationError("a state and a positive number of shots are needed")
        cores = list(self.cores)
        for k in range(len(cores) - 1, 0, -1):  # everything to the right of a cut becomes orthogonal
            l, d, r = cores[k].shape
            q, m = np.linalg.qr(cores[k].reshape(l, d * r).conj().T)
            cores[k] = q.conj().T.reshape(-1, d, r)
            cores[k - 1] = np.tensordot(cores[k - 1], m.conj().T, axes=1)
        rng, counts = np.random.default_rng(seed), {}
        for start in range(0, shots, 4096):
            size = min(4096, shots - start)
            v, bits = np.ones((size, 1), complex), np.empty((size, len(cores)), np.uint8)
            for k, c in enumerate(cores):
                w = np.einsum("sa,adb->sdb", v, c)
                p = (np.abs(w) ** 2).sum(2)
                total = p.sum(1)
                if not (total > 0).all() or not np.isfinite(total).all():
                    raise ValidationError("a state that is zero cannot be measured")
                bits[:, k] = rng.random(size) * total >= p[:, 0]
                v = w[np.arange(size), bits[:, k]]
                v /= np.linalg.norm(v, axis=1, keepdims=True)
            for row in bits:
                key = "".join(map(str, row))
                counts[key] = counts.get(key, 0) + 1
        return dict(sorted(counts.items()))

    def expectation(self, state: "Train") -> complex:
        """<state| self |state> without forming the product."""
        self._like(state)
        if not self.is_matrix or state.is_matrix:
            raise ValidationError("expected a matrix and a state")
        e = np.ones((1, 1, 1), complex)
        for o, s in zip(self.cores, state.cores):
            t = np.tensordot(e, s, axes=(2, 0))            # bra, op, y, ket'
            t = np.tensordot(t, o, axes=((1, 2), (0, 2)))  # bra, ket', x, op'
            e = np.tensordot(s.conj(), t, axes=((0, 1), (0, 2))).transpose(0, 2, 1)
        return complex(e[0, 0, 0])


class MovingTrain:
    """A state as a chain that gates change one after the other. ``error`` bounds the distance to the state without cuts."""

    def __init__(self, n: int, cores: Sequence[np.ndarray] | None = None, *, max_bond: int = 256, tolerance: float = 1e-12, exact: bool = False, error: float = 0.0):
        _settings(max_bond, tolerance)
        self.n, self.max_bond, self.tolerance, self.exact, self.error, self.peak = n, max_bond, tolerance, exact, error, 1
        self.cores = [np.array([1, 0], complex).reshape(1, 2, 1) for _ in range(n)] if cores is None else list(cores)
        self.center = 0
        if cores is not None:  # everything right of the centre must be orthogonal
            for k in range(n - 1, 0, -1):
                self._left(k)

    def _right(self, k):  # move the centre from k to k+1
        l, d, r = self.cores[k].shape
        q, m = np.linalg.qr(self.cores[k].reshape(l * d, r))
        self.cores[k] = q.reshape(l, d, -1)
        self.cores[k + 1] = np.tensordot(m, self.cores[k + 1], axes=1)

    def _left(self, k):
        l, d, r = self.cores[k].shape
        q, m = np.linalg.qr(self.cores[k].reshape(l, d * r).conj().T)
        self.cores[k] = q.conj().T.reshape(-1, d, r)
        self.cores[k - 1] = np.tensordot(self.cores[k - 1], m.conj().T, axes=1)

    def move_to(self, site: int) -> None:
        while self.center < site:
            self._right(self.center)
            self.center += 1
        while self.center > site:
            self._left(self.center)
            self.center -= 1

    def apply(self, matrix, qubits: Sequence[int]) -> None:
        (lo, hi), tensors = _gate_cores(self.n, matrix, qubits)
        self.apply_cores(lo, hi, tensors)

    def apply_cores(self, lo: int, hi: int, tensors: Sequence[np.ndarray]) -> None:
        """Multiply the sites lo..hi by a chain of matrices with the shape (left bond, 2, 2, right bond)."""
        cores = self.cores
        self.move_to(min(max(self.center, lo), hi))
        for k in range(lo, hi + 1):
            g, m = tensors[k - lo], cores[k]
            t = np.einsum("axyb,cyd->acxbd", g, m)
            cores[k] = t.reshape(g.shape[0] * m.shape[0], 2, g.shape[3] * m.shape[2])
        if lo == hi:
            return
        # everything outside lo..hi is orthogonal, so cutting here changes the whole state by exactly what is cut
        for k in range(lo, hi):
            self._right(k)
        for k in range(hi, lo, -1):
            l, d, r = cores[k].shape
            u, s, v = _svd(cores[k].reshape(l, d * r))
            weight = float(s @ s)
            keep, cut = _keep(s, self.tolerance ** 2 * weight, self.max_bond)
            if self.exact and cut > self.tolerance ** 2 * weight:
                raise ResourceLimitExceeded(f"the state needs more than {self.max_bond} numbers per bond")
            self.error += math.sqrt(cut)
            self.peak = max(self.peak, keep)
            cores[k] = v[:keep].reshape(keep, d, r)
            cores[k - 1] = np.tensordot(cores[k - 1], u[:, :keep] * s[:keep], axes=1)
        self.center = lo


def _settings(max_bond, tolerance):
    if type(max_bond) is not int or not 1 <= max_bond <= 8192 or not isinstance(tolerance, (int, float)) or not 0 <= tolerance < 1:
        raise ValidationError("max_bond must be between 1 and 8192 and tolerance between 0 and 1")


def _width(n):
    if type(n) is not int or not 1 <= n <= 10_000:
        raise ValidationError("the number of qubits must be between 1 and 10,000")


def _gates(circuit, limit) -> CircuitIR:
    from .interop import as_ir
    c = as_ir(circuit)
    if not c.is_bound():
        raise UnboundParameterError("give every parameter a value first")
    if any((not i.is_gate and i.name != "barrier") or i.condition is not None for i in c):
        raise FeatureNotAvailableError("only gates are supported here; leave out measurements and resets")
    if c.n_qubits > limit:
        raise ResourceLimitExceeded(f"this is limited to {limit} qubits")
    if any(len(i.qubits) > 6 for i in c if i.is_gate):
        raise FeatureNotAvailableError("gates on more than 6 qubits must be decomposed first")
    return c


def _gate_cores(n: int, matrix, qubits: Sequence[int]):
    """The gate as a chain on the sites that it spans. Sites between its qubits only pass the bond on."""
    k = len(qubits)
    order = sorted(range(k), key=lambda j: -qubits[j])  # highest qubit first, as in the chain
    t = np.asarray(matrix, complex).reshape((2,) * (2 * k)).transpose([*order, *(k + j for j in order)])
    small = Train.from_dense(t.reshape(1 << k, 1 << k), tolerance=1e-15).cores
    sites = [n - 1 - qubits[j] for j in order]
    out = []
    for j, s in enumerate(sites):
        if j:
            b = small[j].shape[0]
            out += [np.einsum("ab,xy->axyb", np.eye(b), np.eye(2)).astype(complex)] * (s - sites[j - 1] - 1)
        out.append(small[j])
    return (sites[0], sites[-1]), out


# ------------------------------------------------------------------------- decision diagrams
class NearManager(DDManager):
    """Merges nodes whose weights differ only by rounding.

    Weights inside a node are at most 1 and are kept in steps of 2^-42 (2.3e-13). Without this, equal parts of a diagram differ in
    their last digits after a reordering, are stored twice, and the diagram grows instead of shrinking.
    """

    STEP = 2.0 ** -42

    def _make(self, level, children):
        self._tick()
        sizes = [abs(w) for _, w in children]
        top = max(sizes)
        if not top:
            return ZERO
        p = next(j for j in range(4) if sizes[j] >= top * (1 - 5e-13))  # the first of equally large ones, whatever their last digits
        weight, step = children[p][1], self.STEP
        edges = []
        for j, (i, w) in enumerate(children):
            if j == p:
                edges.append((i, 1 + 0j))
                continue
            w = w / weight
            w = complex(round(w.real / step) * step, round(w.imag / step) * step)
            edges.append((i, w) if w else ZERO)
        key = (level, tuple(edges))
        node = self.unique.get(key)
        if node is None:
            if len(self.nodes) - 1 >= self.max_nodes:
                raise ResourceLimitExceeded("DD node budget")
            node = len(self.nodes)
            self.nodes.append(key)
            self.unique[key] = node
            self.stats["node_misses"] += 1
        else:
            self.stats["node_hits"] += 1
        return self._edge(node, weight)

    def _add(self, a, b, level):
        self._tick()
        if not a[1]:
            return b
        if not b[1]:
            return a
        if a[0] == b[0]:
            w = a[1] + b[1]
            # what is left of a cancellation is rounding noise; kept, it would be stored with all its structure
            return ZERO if abs(w) <= 1e-12 * max(abs(a[1]), abs(b[1])) else self._edge(a[0], w)
        if abs(b[1]) > abs(a[1]):
            a, b = b, a
        # remember the sum without the common factor, so that equal sums below different factors are found again
        ratio, step = b[1] / a[1], self.STEP
        ratio = complex(round(ratio.real / step) * step, round(ratio.imag / step) * step)
        if not ratio:
            return a
        key = (level, a[0], b[0], ratio)
        if key in self._sum:
            self.stats["add_hits"] += 1
        else:
            parts = [self._add(x, y, level - 1) for x, y in zip(self._split((a[0], 1 + 0j), level), self._split((b[0], ratio), level))]
            self._sum[key] = self._make(level, parts)
        return self._scale(self._sum[key], a[1])

    @classmethod
    def copy_of(cls, a: DDMatrix) -> DDMatrix:
        """The same matrix in a new manager of this kind."""
        old = a.manager
        new = cls(max_nodes=old.max_nodes, max_work=old.max_work)
        place: dict[int, Any] = {0: (0, 1 + 0j)}
        seen, todo = set(), [a.edge[0]]
        while todo:
            i = todo.pop()
            if i and i not in seen:
                seen.add(i)
                todo.extend(j for j, _ in old.nodes[i][1])
        for i in sorted(seen):  # children were created before their parents
            level, edges = old.nodes[i]
            place[i] = new._make(level, [new._scale(place[j], w) if w else ZERO for j, w in edges])
        return DDMatrix(new, a.width, new._scale(place[a.edge[0]], a.edge[1]) if a.edge[1] else ZERO)


@dataclass(frozen=True)
class OrderedDiagram:
    """A decision diagram and the qubit that each of its levels stands for; ``order[0]`` is the lowest level."""

    diagram: DDMatrix
    order: tuple[int, ...]
    report: dict[str, Any] = field(default_factory=dict)

    @property
    def node_count(self) -> int:
        return self.diagram.node_count

    def _place(self, index: int) -> int:
        return sum((index >> q & 1) << level for level, q in enumerate(self.order))

    def entry(self, row: int, column: int = 0) -> complex:
        """Matrix entry, or amplitude ``row`` of a state, with the usual meaning of the index bits."""
        if any(type(x) is not int or not 0 <= x < 1 << self.diagram.width for x in (row, column)):
            raise ValidationError("the index is out of range")
        return self.diagram.entry(self._place(row), self._place(column))

    def sample(self, shots: int, *, seed: int | None = None) -> dict[str, int]:
        """Counts of measuring all qubits of a state, qubit 0 on the right."""
        out = {}
        for key, v in self.diagram.manager.sample_column(self.diagram, shots, seed=seed).items():
            bits = key[::-1]
            out["".join(bits[self.order.index(q)] for q in reversed(range(len(bits))))] = v
        return dict(sorted(out.items()))


def _swap(a: DDMatrix, k: int) -> DDMatrix:
    """Exchange levels k and k+1 (counted from 1). Levels below k are shared, those above are normalised again."""
    m = a.manager
    m._begin()
    memo: dict[int, Any] = {}

    def walk(node, level):
        if node in memo:
            return memo[node]
        if level == k + 1:
            rows = [m._split(e, k) for e in m.nodes[node][1]]
            out = m._make(level, [m._make(k, [rows[p][s] for p in range(4)]) for s in range(4)])
        else:
            out = m._make(level, [m._scale(walk(j, level - 1), w) if w else ZERO for j, w in m.nodes[node][1]])
        memo[node] = out
        return out
    if a.edge == ZERO:
        return a
    return DDMatrix(m, a.width, m._scale(walk(a.edge[0], a.width), a.edge[1]))


def _levels(a: DDMatrix) -> list[int]:
    """Nodes per level, lowest first."""
    seen, todo, out = set(), [a.edge[0]], [0] * a.width
    while todo:
        i = todo.pop()
        if not i or i in seen:
            continue
        seen.add(i)
        level, edges = a.manager.nodes[i]
        out[level - 1] += 1
        todo.extend(j for j, _ in edges)
    return out


def sift(diagram: DDMatrix | OrderedDiagram, *, passes: int = 1, max_growth: float = 2.0) -> OrderedDiagram:
    """Reorder the qubits of an existing diagram to make it smaller, without calculating it again.

    Each qubit in turn, the one with the most nodes first, moves through all levels and stays where the diagram was smallest. A
    direction is given up when the diagram has grown by ``max_growth``. The result is never larger than the start. Weights are
    rounded to steps of 2.3e-13 (see ``NearManager``).
    """
    if not isinstance(passes, int) or not 1 <= passes <= 20 or not 1 < max_growth <= 100:
        raise ValidationError("passes must be between 1 and 20 and max_growth between 1 and 100")
    d = diagram if isinstance(diagram, OrderedDiagram) else OrderedDiagram(diagram, tuple(range(diagram.width)))
    a, order = d.diagram, list(d.order)
    if a.manager.exact or a.logical:
        raise ValidationError("reordering needs a rounded full square")
    if not isinstance(a.manager, NearManager):
        a = NearManager.copy_of(a)
    n, start, swaps, before = a.width, time.perf_counter(), 0, a.node_count
    peak = before

    def swap(k):  # levels counted from 0
        nonlocal a, swaps, peak
        a = _swap(a, k + 1)
        order[k], order[k + 1] = order[k + 1], order[k]
        swaps += 1
        size = a.node_count
        peak = max(peak, size)
        return size
    for _ in range(passes):
        size_before = a.node_count
        sizes = _levels(a)
        for q in [order[k] for k in sorted(range(n), key=lambda k: -sizes[k])]:
            a = a.manager.compact(a)
            at = order.index(q)
            best, place, limit = a.node_count, at, max_growth * a.node_count
            for step in ((-1, 1) if at < n - 1 - at else (1, -1)):  # the near end first
                while 0 <= at + step < n:
                    size = swap(min(at, at + step))
                    at += step
                    if size < best:
                        best, place = size, at
                    if size > limit:
                        break
            while at != place:
                step = 1 if place > at else -1
                swap(min(at, at + step))
                at += step
        if a.node_count >= size_before:
            break
    a = a.manager.compact(a)
    return OrderedDiagram(a, tuple(order), {"nodes_before": before, "nodes_after": a.node_count, "peak_nodes": peak, "swaps": swaps, "seconds": time.perf_counter() - start})


def circuit_diagram(circuit, *, reorder: bool = True, order: Sequence[int] | None = None, first_at: int = 64, max_nodes: int = 250_000, max_work: int = 5_000_000) -> OrderedDiagram:
    """The state after a circuit of gates as a decision diagram. With ``reorder`` the qubit order is improved while the circuit runs.

    Reordering starts when the diagram has ``first_at`` nodes, and again each time it has doubled since the last time.
    """
    c = _gates(circuit, 500)
    n = c.n_qubits
    levels = list(range(n)) if order is None else list(order)
    if sorted(levels) != list(range(n)):
        raise ValidationError("the order must name every qubit once")
    m = NearManager(max_nodes=max_nodes, max_work=max_work)
    a, start, peak, limit, sifts, spent = m.zero_state(n), time.perf_counter(), n, first_at, 0, 0.0
    for i in c:
        if i.name == "barrier":
            continue
        gate = a.manager.embed(n, instruction_matrix(i), [levels.index(q) for q in i.qubits])
        a = a.manager.multiply(gate, a)
        size = a.node_count
        peak = max(peak, size)
        if len(a.manager.nodes) > max_nodes // 2:
            a = a.manager.compact(a)
        if reorder and size > limit:
            t = time.perf_counter()
            d = sift(OrderedDiagram(a, tuple(levels)))
            a, levels = d.diagram, list(d.order)
            limit, sifts, spent = max(first_at, 2 * d.node_count), sifts + 1, spent + time.perf_counter() - t
    a = a.scale(np.exp(1j * c.global_phase))
    return OrderedDiagram(a, tuple(levels), {"nodes": a.node_count, "peak_nodes": peak, "reorderings": sifts, "reordering_seconds": spent, "seconds": time.perf_counter() - start})


# ------------------------------------------------------------------------- is a compressed form worth it?
def apply_diagram(a: DDMatrix, vector, *, max_bytes: int = 1 << 30) -> np.ndarray:
    """A decision diagram times an ordinary vector. The work grows with nodes times length instead of length squared."""
    if a.manager.exact or a.logical:
        raise ValidationError("a rounded full square is needed")
    v = np.asarray(vector, complex)
    if v.shape != (1 << a.width,):
        raise ValidationError("the vector does not have the size of the matrix")
    if not a.edge[1]:
        return np.zeros_like(v)
    levels: list[list[int]] = [[] for _ in range(a.width + 1)]
    seen, todo = {0}, [a.edge[0]]
    while todo:
        i = todo.pop()
        if i not in seen:
            seen.add(i)
            level, edges = a.manager.nodes[i]
            levels[level].append(i)
            todo.extend(j for j, _ in edges)
    if 16 * v.size * 2 * max(map(len, levels[1:]), default=1) > max_bytes:
        raise ResourceLimitExceeded("too many different blocks per level for this product")
    below = {0: v}  # node -> the block that it stands for, applied to every aligned piece of the vector
    for k in range(1, a.width + 1):
        here = {}
        for i in levels[k]:
            out = np.zeros((v.size >> k, 2, 1 << k - 1), complex)
            for j, (child, w) in enumerate(a.manager.nodes[i][1]):
                if w:
                    out[:, j >> 1] += w * below[child].reshape(-1, 2, 1 << k - 1)[:, j & 1]
            here[i] = out.reshape(-1)
        below = here
    return a.edge[1] * below[a.edge[0]]


@dataclass(frozen=True)
class FormReport:
    """Measured costs of the forms of one matrix. ``rows[form]`` holds seconds to build and to read back, seconds and extra bytes per
    use, bytes in memory and on disk, and the peak of traced memory while building; or the reason why a form was not possible."""

    size: int
    entries: int
    rows: dict[str, dict[str, Any]]

    def total(self, form: str, uses: int, *, warm: bool = False) -> float:
        """Seconds for getting the form (built when cold, read when warm) and using it."""
        r = self._row(form)
        return r["read_seconds" if warm else "build_seconds"] + uses * r["use_seconds"]

    def _row(self, form):
        r = self.rows.get(form)
        if r is None or "failed" in r:
            raise ValidationError(f"the form {form!r} was not measured")
        return r

    def break_even(self, form: str, against: str = "dense", *, warm: bool = False) -> tuple[int, int | None] | None:
        """From how many uses to how many uses ``form`` takes less time in total. (12, None) means from 12 uses on; None means never.

        A form that is quick to get but slow to use pays for few uses only, for example (0, 40).
        """
        a, b = self._row(form), self._row(against)
        key = "read_seconds" if warm else "build_seconds"
        gain, extra = b["use_seconds"] - a["use_seconds"], a[key] - b[key]
        if extra < 0:
            return 0, None if gain >= 0 else math.ceil(extra / gain) - 1
        return (math.floor(extra / gain) + 1, None) if gain > 0 else None

    def choose(self, uses: int, *, warm: bool = False, max_peak_bytes: int | None = None) -> dict[str, Any]:
        """The form with the least total time whose peak memory fits, with the totals of all others."""
        if type(uses) is not int or uses < 0:
            raise ValidationError("uses must be a whole number")
        peak = lambda r: max(r["build_peak_bytes"] if not warm else 0, r["bytes"] + r["use_peak_bytes"])  # noqa: E731
        totals = {f: {"seconds": self.total(f, uses, warm=warm), "peak_bytes": peak(r)} for f, r in self.rows.items() if "failed" not in r}
        fit = [f for f in totals if max_peak_bytes is None or totals[f]["peak_bytes"] <= max_peak_bytes]
        if not fit:
            raise ResourceLimitExceeded("no measured form stays within the memory limit")
        return {"form": min(fit, key=lambda f: totals[f]["seconds"]), "uses": uses, "warm": warm, "totals": totals, "excluded": sorted(set(totals) - set(fit))}


def compare_forms(matrix, *, tolerance: float = 1e-12, repeats: int = 5, folder=None, max_dense_bytes: int = 1 << 28, max_nodes: int = 100_000, seed: int = 0) -> FormReport:
    """Measure dense, compressed-row, decision-diagram and tensor-train storage of a square ``SparseMatrix`` on this computer.

    A use is the product with a vector that has all its entries. Every form must give the same product within 1e-9 times the length of the vector, otherwise a
    ``VerificationError`` is raised. With ``folder`` the forms are also written to files and read back, which is the cost with a
    filled cache; without it, reading happens from memory. Traced memory counts what Python and NumPy allocate.
    """
    import io
    from pathlib import Path

    import scipy.sparse as sp

    from .matrix_engine import SparseMatrix
    from .weighted_dd import decode_dd, encode_dd
    if not isinstance(matrix, SparseMatrix) or matrix.shape[0] != matrix.shape[1] or matrix.shape[0] & matrix.shape[0] - 1 or matrix.shape[0] < 2:
        raise ValidationError("expected a square SparseMatrix whose size is a power of two")
    if type(repeats) is not int or not 1 <= repeats <= 1000 or not matrix.nnz:
        raise ValidationError("repeats must be between 1 and 1000 and the matrix must not be zero")
    size = matrix.shape[0]
    rng = np.random.default_rng(seed)
    v = rng.normal(size=size) + 1j * rng.normal(size=size)
    v /= np.linalg.norm(v)

    def npy(a):
        f = io.BytesIO()
        np.save(f, a, allow_pickle=False)
        return f.getvalue()

    def dense():
        if 16 * size * size > max_dense_bytes:
            raise ResourceLimitExceeded("the dense matrix exceeds the limit")
        return matrix.to_dense(max_bytes=max_dense_bytes)

    def write_csr(a):
        f = io.BytesIO()
        sp.save_npz(f, a, compressed=False)
        return f.getvalue()
    forms = {
        "dense": (dense, lambda a: a @ v, lambda a: a.nbytes, npy, lambda d: np.load(io.BytesIO(d), allow_pickle=False)),
        "csr": (lambda: matrix.to_scipy("csr"), lambda a: a @ v, lambda a: a.data.nbytes + a.indices.nbytes + a.indptr.nbytes, write_csr, lambda d: sp.load_npz(io.BytesIO(d))),
        "diagram": (lambda: NearManager.copy_of(DDManager(max_nodes=max_nodes, max_work=min(50 * max_nodes, 10_000_000)).from_sparse(matrix)), lambda a: apply_diagram(a, v),
                    lambda a: 98 * a.node_count, encode_dd, lambda d: decode_dd(d, max_nodes=max_nodes)),
        "train": (lambda: Train.from_dense(dense(), tolerance=tolerance), lambda a: a.apply(v), lambda a: sum(c.nbytes for c in a.cores), Train.to_bytes, Train.from_bytes)}
    rows: dict[str, dict[str, Any]] = {}
    reference = None

    def timed(f):
        t = time.perf_counter()
        out = f()
        return time.perf_counter() - t, out

    def traced(f):
        running = tracemalloc.is_tracing()
        if not running:
            tracemalloc.start()
        try:
            tracemalloc.reset_peak()
            before = tracemalloc.get_traced_memory()[0]
            out = f()
            return tracemalloc.get_traced_memory()[1] - before, out
        finally:
            if not running:
                tracemalloc.stop()
    def least(f):
        """The shortest of several runs; a slow one is not repeated for more than a second."""
        best, start = math.inf, time.perf_counter()
        for _ in range(repeats):
            best = min(best, timed(f)[0])
            if time.perf_counter() - start > 1:
                break
        return best
    for name in ("csr", "dense", "diagram", "train"):
        build, use, size_of, write, read = forms[name]
        try:
            # time and memory are measured in separate runs, because tracing slows Python down
            a = build()
            y = use(a)
            seconds = least(build)
        except (ResourceLimitExceeded, MemoryError) as e:
            rows[name] = {"failed": str(e) or type(e).__name__}
            continue
        reference = y if reference is None else reference
        off = float(np.linalg.norm(y - reference))
        if off > 1e-9 * max(1.0, float(np.linalg.norm(reference))):
            raise VerificationError(f"the form {name} gives another product; the distance is {off:.3g}")
        data = write(a)
        if folder is not None:
            path = Path(folder) / f"{name}.bin"
            path.write_bytes(data)
            get = lambda path=path: read(path.read_bytes())  # noqa: E731
        else:
            get = lambda data=data: read(data)  # noqa: E731
        rows[name] = {"build_seconds": seconds, "read_seconds": least(get), "use_seconds": least(lambda: use(a)),
                      "bytes": size_of(a), "stored_bytes": len(data), "build_peak_bytes": traced(build)[0], "use_peak_bytes": traced(lambda: use(a))[0], "distance": off}
        if name == "diagram":
            rows[name]["nodes"] = a.node_count
        if name == "train":
            rows[name]["max_bond"] = a.report()["max_bond"]
    return FormReport(size, matrix.nnz, rows)
