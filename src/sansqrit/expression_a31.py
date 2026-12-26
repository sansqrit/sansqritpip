"""Matrix expressions in which equal parts exist once, evaluated by rows so that 500 qubits are possible when the rows are short.

    g = ExpressionGraph()
    a, b = g.matrix(x), g.matrix(y)
    e = a @ b + 2 * (a @ b)                 # one product, factor 3
    g.dense(e)                              # each part is calculated once
    u = g.circuit(c)                        # 500 qubits
    g.row(u, 0)                             # {column: value}, only what is not zero

A node is found again by its content: matrices by their bytes, other nodes by their operation and their parts. Before that, sums are
sorted and equal terms joined, factors are moved to the front, adjoints to the matrices, and nested products are written as one list.
"""
from __future__ import annotations

import hashlib
import time
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .cache_a31 import WorkCache, process_bytes
from .errors import ResourceLimitExceeded, ValidationError


class Expression:
    """A node of a graph. Equal expressions of one graph are the same object."""

    __slots__ = ("graph", "key", "op", "parts", "value", "shape")

    def __init__(self, graph: "ExpressionGraph", key: bytes, op: str, parts: tuple, value: Any, shape: tuple[int, int]):
        self.graph, self.key, self.op, self.parts, self.value, self.shape = graph, key, op, parts, value, shape

    def __matmul__(self, other: "Expression") -> "Expression":
        return self.graph.product(self, other)

    def __add__(self, other: "Expression") -> "Expression":
        return self.graph.sum((1, self), (1, other))

    def __sub__(self, other: "Expression") -> "Expression":
        return self.graph.sum((1, self), (-1, other))

    def __mul__(self, factor: complex) -> "Expression":
        return self.graph.sum((factor, self))

    __rmul__ = __mul__

    def __neg__(self) -> "Expression":
        return self * -1

    @property
    def H(self) -> "Expression":
        return self.graph.adjoint(self)


class ExpressionGraph:
    """``max_nodes`` limits the graph, ``max_terms`` the additions of one call, ``max_bytes`` the kept rows and results."""

    def __init__(self, *, max_nodes: int = 200_000, max_terms: int = 5_000_000, max_bytes: int = 64 << 20, max_process_bytes: int | None = None, cache: WorkCache | None = None):
        if any(type(x) is not int or x < 1 for x in (max_nodes, max_terms, max_bytes)):
            raise ValidationError("limits are positive integers")
        self.max_nodes, self.max_terms, self.max_process_bytes = max_nodes, max_terms, max_process_bytes
        self.cache = cache or WorkCache(max_bytes=max_bytes, max_process_bytes=max_process_bytes)
        self._nodes: dict[bytes, Expression] = {}
        self.stats = {"asked": 0, "new": 0, "terms": 0, "largest_row": 0}
        self._left = 0

    def __len__(self) -> int:
        return len(self._nodes)

    def _node(self, op: str, parts: tuple, value: Any, shape: tuple[int, int], raw: bytes) -> Expression:
        h = hashlib.sha256(op.encode() + b"\0" + repr(shape).encode() + b"\0" + raw)
        for p in parts:
            h.update(p.key)
        key = h.digest()
        self.stats["asked"] += 1
        if key not in self._nodes:
            if len(self._nodes) >= self.max_nodes:
                raise ResourceLimitExceeded(f"the graph is limited to {self.max_nodes} nodes")
            self._nodes[key] = Expression(self, key, op, parts, value, shape)
            self.stats["new"] += 1
        return self._nodes[key]

    def _own(self, *nodes: Any) -> None:
        if any(not isinstance(x, Expression) or x.graph is not self for x in nodes):
            raise ValidationError("expressions of this graph are needed")

    # -------------------------------------------------------------- leaves
    def matrix(self, a: Any) -> Expression:
        a = np.array(a, dtype=complex) + 0  # + 0 turns -0 into 0
        if a.ndim != 2 or not a.size or a.size > 1 << 24 or not np.isfinite(a).all():
            raise ValidationError("a finite matrix with up to 2^24 entries is needed")
        a.setflags(write=False)
        return self._node("matrix", (), a, a.shape, a.tobytes())

    def identity(self, size: int) -> Expression:
        if type(size) is not int or not 1 <= size <= 1 << 500:
            raise ValidationError("a size between 1 and 2^500 is needed")
        return self._node("identity", (), None, (size, size), b"")

    def gate(self, n_qubits: int, matrix: Any, qubits: Sequence[int]) -> Expression:
        """A small matrix on some of up to 500 qubits; the first one is the highest bit of the matrix."""
        m, qubits = np.array(matrix, dtype=complex) + 0, tuple(qubits)
        k = len(qubits)
        if type(n_qubits) is not int or not 1 <= n_qubits <= 500 or not 1 <= k <= 8 or len(set(qubits)) != k or any(type(q) is not int or not 0 <= q < n_qubits for q in qubits) or m.shape != (1 << k,) * 2 or not np.isfinite(m).all():
            raise ValidationError("a finite matrix for one to eight different qubits is needed")
        if np.array_equal(m, np.eye(1 << k)):
            return self.identity(1 << n_qubits)
        m.setflags(write=False)
        return self._node("gate", (), (qubits, m), (1 << n_qubits,) * 2, repr(qubits).encode() + m.tobytes())

    def circuit(self, circuit: Any) -> Expression:
        """The matrix of a circuit of gates."""
        from .interop import as_ir
        from .quantum.simulator import instruction_matrix
        c = as_ir(circuit)
        if not c.is_bound() or any(not i.is_gate and i.name != "barrier" or i.condition is not None for i in c):
            raise ValidationError("a circuit of gates with numbers for all angles is needed")
        out = [self.gate(c.n_qubits, instruction_matrix(i), i.qubits) for i in c if i.name != "barrier"]
        e = self.product(*reversed(out)) if out else self.identity(1 << c.n_qubits)
        return e * complex(np.exp(1j * c.global_phase)) if c.global_phase else e

    # -------------------------------------------------------------- operations
    def _split(self, e: Expression) -> tuple[complex, Expression]:
        return (e.value[0], e.parts[0]) if e.op == "sum" and len(e.parts) == 1 else (1, e)

    def sum(self, *terms: tuple[complex, Expression]) -> Expression:
        """Sum of (factor, expression)."""
        self._own(*(e for _, e in terms))
        if not terms or len({e.shape for _, e in terms}) != 1:
            raise ValidationError("at least one term is needed, all of the same shape")
        joined: dict[bytes, list] = {}
        for f, e in terms:
            f = complex(f)
            if not np.isfinite(f):
                raise ValidationError("factors must be finite")
            for g, x in zip(e.value, e.parts) if e.op == "sum" else [(1, e)]:
                joined.setdefault(x.key, [0, x])[0] += f * g
        kept = sorted(((f, x) for f, x in joined.values() if f), key=lambda p: p[1].key)
        shape = terms[0][1].shape
        if len(kept) == 1 and kept[0][0] == 1:
            return kept[0][1]
        factors = tuple(complex(f) for f, _ in kept)
        return self._node("sum", tuple(x for _, x in kept), factors, shape, np.array(factors, complex).tobytes())

    def product(self, *parts: Expression) -> Expression:
        self._own(*parts)
        if not parts or any(a.shape[1] != b.shape[0] for a, b in zip(parts, parts[1:])):
            raise ValidationError("the shapes of the factors do not fit")
        factor, flat = 1 + 0j, []
        for e in parts:
            f, e = self._split(e)
            factor *= f
            flat += [x for x in (e.parts if e.op == "product" else (e,)) if x.op != "identity"]
        shape = (parts[0].shape[0], parts[-1].shape[1])
        e = self.identity(shape[0]) if not flat else flat[0] if len(flat) == 1 else self._node("product", tuple(flat), None, shape, b"")
        return e if factor == 1 else self.sum((factor, e))

    def kron(self, *parts: Expression) -> Expression:
        """Kronecker product; the first part belongs to the high bits."""
        self._own(*parts)
        if not parts:
            raise ValidationError("at least one factor is needed")
        factor, flat = 1 + 0j, []
        for e in parts:
            f, e = self._split(e)
            factor *= f
            flat += list(e.parts) if e.op == "kron" else [e]
        r = c = 1
        for e in flat:
            r, c = r * e.shape[0], c * e.shape[1]
        if max(r, c) > 1 << 500:
            raise ResourceLimitExceeded("sizes above 2^500 are not supported")
        e = self.identity(r) if all(x.op == "identity" for x in flat) else flat[0] if len(flat) == 1 else self._node("kron", tuple(flat), None, (r, c), b"")
        return e if factor == 1 else self.sum((factor, e))

    def adjoint(self, e: Expression) -> Expression:
        self._own(e)
        if e.op == "identity":
            return e
        if e.op == "matrix":
            return self.matrix(e.value.conj().T)
        if e.op == "gate":
            return self.gate(e.shape[0].bit_length() - 1, e.value[1].conj().T, e.value[0])
        parts = [self.adjoint(x) for x in e.parts]
        if e.op == "sum":
            return self.sum(*zip([f.conjugate() for f in e.value], parts)) if parts else self._node("sum", (), (), e.shape[::-1], b"")
        return self.product(*reversed(parts)) if e.op == "product" else self.kron(*parts)

    # -------------------------------------------------------------- rows
    def _spend(self, terms: int) -> None:
        self.stats["terms"] += terms
        self._left -= terms
        if self._left < 0:
            raise ResourceLimitExceeded(f"more than {self.max_terms} terms are needed")
        if self.max_process_bytes is not None and self.stats["terms"] % 64 == 0 and process_bytes() > self.max_process_bytes:
            raise ResourceLimitExceeded(f"the process uses more than {self.max_process_bytes:,} bytes")

    def _row(self, e: Expression, r: int) -> Mapping[int, complex]:
        if e.op == "identity":
            return {r: 1 + 0j}
        if e.op == "matrix":
            row = e.value[r]
            k = np.flatnonzero(row)
            self._spend(len(k))
            return dict(zip(k.tolist(), row[k].tolist()))
        if e.op == "gate":
            qubits, m = e.value
            here, base = 0, r
            for q in qubits:
                here = here << 1 | r >> q & 1
                base &= ~(1 << q)
            out = {}
            for c in np.flatnonzero(m[here]).tolist():
                at = base
                for j, q in enumerate(reversed(qubits)):
                    at |= (c >> j & 1) << q
                out[at] = complex(m[here, c])
            self._spend(len(out))
            return out
        return self.cache.get((e.key, r), lambda: self._make_row(e, r))

    def _make_row(self, e: Expression, r: int) -> dict[int, complex]:
        out: dict[int, complex]
        if e.op == "sum":
            out = {}
            for f, x in zip(e.value, e.parts):
                row = self._row(x, r)
                self._spend(len(row))
                for c, v in row.items():
                    out[c] = out.get(c, 0) + f * v
        elif e.op == "kron":
            digits = []
            for x in reversed(e.parts):
                r, d = divmod(r, x.shape[0])
                digits.append(d)
            out = {0: 1 + 0j}
            for x, d in zip(e.parts, reversed(digits)):
                row = self._row(x, d)
                self._spend(len(out) * len(row))
                out = {c * x.shape[1] + k: v * w for c, v in out.items() for k, w in row.items()}
        else:
            out = {r: 1 + 0j}
            for x in e.parts:
                new: dict[int, complex] = {}
                for k, v in out.items():
                    row = self._row(x, k)
                    self._spend(len(row))
                    for c, w in row.items():
                        new[c] = new.get(c, 0) + v * w
                out = {c: v for c, v in new.items() if v}
                self.stats["largest_row"] = max(self.stats["largest_row"], len(out))
        return {c: v for c, v in out.items() if v}

    def row(self, e: Expression, r: int) -> dict[int, complex]:
        """The entries of one row that are not zero."""
        self._own(e)
        if type(r) is not int or not 0 <= r < e.shape[0]:
            raise ValidationError("the row is outside the matrix")
        self._left = self.max_terms
        return dict(self._row(e, r))

    def entry(self, e: Expression, r: int, c: int) -> complex:
        if type(c) is not int or not 0 <= c < e.shape[1]:
            raise ValidationError("the column is outside the matrix")
        return self.row(e, r).get(c, 0j)

    def dense(self, e: Expression, *, max_entries: int = 1 << 22) -> np.ndarray:
        """The whole matrix. Every node is calculated once; products are multiplied in the cheapest order."""
        self._own(e)
        done: dict[bytes, np.ndarray] = {}

        def value(x: Expression) -> np.ndarray:
            if x.key not in done:
                if x.shape[0] * x.shape[1] > max_entries:
                    raise ResourceLimitExceeded(f"a part has {x.shape[0]} times {x.shape[1]} entries, {max_entries} are allowed")
                if x.op == "matrix":
                    out = x.value
                elif x.op == "identity":
                    out = np.eye(x.shape[0], dtype=complex)
                elif x.op == "gate":
                    out = np.zeros(x.shape, complex)
                    self._left = max(self.max_terms, x.shape[0] * len(x.value[1]))
                    for r in range(x.shape[0]):
                        for c, v in self._row(x, r).items():
                            out[r, c] = v
                elif x.op == "sum":
                    out = np.zeros(x.shape, complex)
                    for f, y in zip(x.value, x.parts):
                        out = out + f * value(y)
                elif x.op == "kron":
                    out = np.ones((1, 1), complex)
                    for y in x.parts:
                        out = np.kron(out, value(y))
                else:
                    out = np.linalg.multi_dot([value(y) for y in x.parts]) if len(x.parts) > 2 else value(x.parts[0]) @ value(x.parts[1])
                done[x.key] = out
            return done[x.key]
        return np.array(value(e))


def sharing_study(circuits: Iterable[Any] | None = None) -> list[dict[str, Any]]:
    """Rows of circuits with repeated parts: the first question, the same question again, and a second circuit that shares its end.

    Values are compared with the vector simulator where the circuit has at most 12 qubits, otherwise ``largest_difference`` is None.
    """
    from .quantum.circuit_ir import CircuitIR
    if circuits is None:
        def ladder(n, layers, angle):
            c = CircuitIR(n)
            for k in range(layers):
                c.append("Ry", [k % n], [angle + k / 10])
                for q in range(n - 1):
                    c.append("CNOT", [q, q + 1])
            return c
        circuits = [ladder(10, 6, .3), ladder(100, 8, .3), ladder(500, 8, .3)]
    out = []
    for c in circuits:
        g = ExpressionGraph()
        u = g.circuit(c).H  # its rows are the conjugated columns of the circuit
        times, terms = [], []
        for _ in range(2):
            start, before = time.perf_counter(), g.stats["terms"]
            row = g.row(u, 0)
            times.append(time.perf_counter() - start)
            terms.append(g.stats["terms"] - before)
        gap = None
        if c.n_qubits <= 12:
            v = np.zeros(1 << c.n_qubits, complex)
            v[list(row)] = np.conj(list(row.values()))
            gap = float(np.abs(v - c.statevector()).max())
        out.append({"qubits": c.n_qubits, "gates": len(c), "nodes": len(g), "asked_for": g.stats["asked"], "entries": len(row), "norm": float(sum(abs(x) ** 2 for x in row.values())), "cold_seconds": times[0], "warm_seconds": times[1],
                    "cold_terms": terms[0], "warm_terms": terms[1], "largest_difference": gap})
    return out


__all__ = ["Expression", "ExpressionGraph", "sharing_study"]
