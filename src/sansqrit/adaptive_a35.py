"""A state in independent parts, each in the form that suits it at the moment.

    s = AdaptiveState(40).run(circuit)
    s.sample(1000); s.forms()

A part holds the qubits that have met in a gate. Its form is a list of amplitudes that are not zero, a full vector, or a decision diagram. The form changes
while the circuit runs; joining parts keeps all correlations. A change that does not fit into the memory limit is refused with an error, never cut.
"""
from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np

from .diagrams_a35 import StateDiagram
from .errors import ResourceLimitExceeded, ValidationError
from .quantum.circuit_ir import CircuitIR


class _Part:
    """``qubits[k]`` is bit k of the numbers of the part."""

    def __init__(self, qubits: list[int], form: str, data: Any):
        self.qubits, self.form, self.data = qubits, form, data

    @property
    def bytes(self) -> int:
        return sum(a.nbytes for a in self.data) if self.form == "list" else self.data.nbytes if self.form == "vector" else self.data.bytes


class AdaptiveState:
    """``max_bytes`` holds for the amplitudes of all parts together, ``max_nodes`` for each diagram."""

    def __init__(self, n: int, *, max_bytes: int = 1 << 28, max_nodes: int = 50_000):
        if n < 1 or max_bytes < 64 * n or max_nodes < 1:
            raise ValidationError("at least one qubit, 64 bytes per qubit and one node are needed")
        self.n, self.max_bytes, self.max_nodes = n, max_bytes, max_nodes
        self.parts = [_Part([q], "list", (np.zeros(1, np.uint64), np.ones(1, complex))) for q in range(n)]
        self.changes: list[tuple[int, str, str, int]] = []  # gate, old form, new form, qubits of the part
        self.gates = 0

    # -- size
    @property
    def bytes(self) -> int:
        return sum(p.bytes for p in self.parts)

    def forms(self) -> list[tuple[str, int, int]]:
        """Form, qubits and bytes of each part."""
        return [(p.form, len(p.qubits), p.bytes) for p in self.parts]

    def _room(self, needed: int, instead_of: int) -> bool:
        return self.bytes - instead_of + needed <= self.max_bytes

    # -- change of the form
    def convert(self, part: int, form: str) -> None:
        """Change the form of one part, or raise :class:`ResourceLimitExceeded` and leave everything as it was."""
        if form not in ("list", "vector", "diagram") or not 0 <= part < len(self.parts):
            raise ValidationError("the forms are list, vector and diagram")
        p = self.parts[part]
        if p.form != form:
            data = self._converted(p, form)
            self.changes.append((self.gates, p.form, form, len(p.qubits)))
            p.form, p.data = form, data

    def _converted(self, p: _Part, form: str) -> Any:
        k = len(p.qubits)
        if form == "vector":
            if k > 40 or not self._room(16 << k, p.bytes):
                raise ResourceLimitExceeded(f"a full vector of {k} qubits needs {16 << k if k < 60 else 'too many'} bytes")
            if p.form == "diagram":
                if k > 20:
                    raise ResourceLimitExceeded("diagrams of more than 20 qubits are not written out")
                return p.data.vector()
            v = np.zeros(1 << k, complex)
            v[p.data[0].astype(np.int64)] = p.data[1]
            return v
        if form == "list":
            if p.form == "vector":
                at = np.flatnonzero(abs(p.data) > 1e-15)
                keys, values = at.astype(np.uint64), p.data[at]
            else:
                limit = (self.max_bytes - self.bytes + p.bytes) // 24
                rows, stack = [], [(p.data.root, k, 0)]
                while stack:
                    e, n, index = stack.pop()
                    if not e[2]:
                        continue
                    if n == 0:
                        rows.append((index, e[2]))
                        if len(rows) > limit:
                            raise ResourceLimitExceeded("the list of amplitudes does not fit into the memory limit")
                        continue
                    a, b = p.data._children(e, n)
                    stack += [(b, n - 1, index | 1 << p.data.order[n - 1]), (a, n - 1, index)]
                rows.sort()
                keys, values = np.array([r[0] for r in rows], np.uint64), np.array([r[1] for r in rows], complex)
            if not self._room(24 * len(keys), p.bytes):
                raise ResourceLimitExceeded("the list of amplitudes does not fit into the memory limit")
            return keys, values
        keys, values = p.data if p.form == "list" else self._converted(p, "list")
        d = StateDiagram(k, max_nodes=self.max_nodes)

        def build(keys, values, n):
            if not len(keys):
                return 0, 0, 0j, 0
            if n == 0:
                return 0, 0, complex(values[0]), d._end(1 + 0j)
            cut = int(np.searchsorted(keys, np.uint64(1 << (n - 1))))
            return d._make(n, build(keys[:cut], values[:cut], n - 1), build(keys[cut:] - np.uint64(1 << (n - 1)), values[cut:], n - 1))
        d.root = build(keys, values, k)
        d._limit()
        if not self._room(d.bytes, p.bytes):
            raise ResourceLimitExceeded("the diagram does not fit into the memory limit")
        return d

    def _settle(self, p: _Part) -> None:
        """The smallest form among those that fit; a change only for a clear gain."""
        k = len(p.qubits)
        if p.form == "list" and 6 <= k < 60 and p.bytes > 1.25 * (16 << k):
            self.convert(self.parts.index(p), "vector")
        elif p.form == "list" and p.bytes > max(1 << 14, self.max_bytes // 8) and k > 10:
            try:
                d = self._converted(p, "diagram")
            except ResourceLimitExceeded:
                return
            if 4 * d.bytes < p.bytes:
                self.changes.append((self.gates, "list", "diagram", k))
                p.form, p.data = "diagram", d

    # -- gates
    def _join(self, wanted: list[_Part]) -> _Part:
        wanted = sorted(wanted, key=lambda p: -len(p.qubits))
        a = wanted[0]
        for b in wanted[1:]:
            if a.form == b.form == "vector" or (a.form, b.form) in (("vector", "list"), ("list", "vector")):
                k = len(a.qubits) + len(b.qubits)
                count = [len(p.data[0]) if p.form == "list" else int((abs(p.data) > 1e-15).sum()) for p in (a, b)]
                if 24 * count[0] * count[1] < 8 << k or not self._room(16 << k, a.bytes + b.bytes):
                    pair = [p.data if p.form == "list" else self._converted(p, "list") for p in (a, b)]
                    form, data = "list", self._lists(*pair, len(a.qubits), a.bytes + b.bytes)
                else:
                    pair = [p.data if p.form == "vector" else self._converted(p, "vector") for p in (a, b)]
                    form, data = "vector", np.kron(pair[1], pair[0])
            elif a.form == b.form == "list":
                form, data = "list", self._lists(a.data, b.data, len(a.qubits), a.bytes + b.bytes)
            else:
                form, data = "diagram", self._stack(a, b)
            if form != a.form:
                self.changes.append((self.gates, a.form, form, len(a.qubits) + len(b.qubits)))
            new = _Part(a.qubits + b.qubits, form, data)
            self.parts = [p for p in self.parts if p is not a and p is not b] + [new]
            a = new
        return a

    def _lists(self, a, b, shift, instead):
        size = len(a[0]) * len(b[0])
        if shift > 63 or not self._room(24 * size, instead):
            raise ResourceLimitExceeded(f"joining two parts needs {24 * size} bytes")
        return (np.add.outer(b[0] << np.uint64(shift), a[0]).reshape(-1), np.multiply.outer(b[1], a[1]).reshape(-1))

    def _stack(self, a: _Part, b: _Part) -> StateDiagram:
        """The diagram of b on top of the one of a: the end node of b becomes the state of a."""
        x, y = (p.data if p.form == "diagram" else self._converted(p, "diagram") for p in (a, b))
        n, m = len(a.qubits), len(b.qubits)
        d = StateDiagram(n + m, order=[*x.order, *(n + q for q in y.order)], max_nodes=self.max_nodes)

        def rebuild(source, e, level, below, shift):
            memo = {}

            def go(e, level):
                if not e[2]:
                    return 0, 0, 0j, 0
                if e[3] not in memo:
                    memo[e[3]] = below if level == 0 else d._make(level + shift, go(source._low[e[3]], level - 1), go(source._high[e[3]], level - 1))
                t = memo[e[3]]
                return 0, 0, e[2] * t[2], t[3]
            return go(e, level)
        bottom = rebuild(x, x.root, n, (0, 0, 1 + 0j, d._end(1 + 0j)), 0)
        d.root = rebuild(y, y.root, m, bottom, n)
        d._limit()
        if not self._room(d.bytes, a.bytes + b.bytes):
            raise ResourceLimitExceeded("the joined diagram does not fit into the memory limit")
        return d

    def apply(self, matrix: Any, qubits: Any) -> "AdaptiveState":
        """A gate; the first qubit is the most significant bit of the matrix. If it is refused, the state is as before the gate."""
        m, qubits = np.asarray(matrix, complex), [int(q) for q in qubits]
        if m.shape != (1 << len(qubits),) * 2 or len(set(qubits)) < len(qubits) or not set(qubits) <= set(range(self.n)) or not np.isfinite(m).all():
            raise ValidationError("the matrix does not fit to the qubits")
        before = [_Part(list(p.qubits), p.form, p.data) for p in self.parts], list(self.changes)
        try:
            touched = [p for p in self.parts if set(p.qubits) & set(qubits)]
            p = self._join(touched) if len(touched) > 1 else touched[0]
            local = [p.qubits.index(q) for q in qubits]
            if p.form == "diagram":
                d = copy.copy(p.data)  # shares the tables, which only grow, so the old root stays valid
                d.order = list(d.order)
                d.root = d._apply(*d._levels(m, local), d.root, d.n)
                if d.nodes > self.max_nodes:
                    raise ResourceLimitExceeded(f"more than {self.max_nodes} nodes")
                if len(d._level) > max(20_000, 8 * d.nodes):
                    d.compact()
                p.data = d
            elif p.form == "vector":
                from .quantum.simulator import apply_matrix
                p.data = apply_matrix(p.data.copy(), len(p.qubits), m, local)
            else:
                p.data = self._list_gate(p, m, local)
            self._settle(p)
            if self.bytes > self.max_bytes:
                raise ResourceLimitExceeded("the state does not fit into the memory limit")
        except ResourceLimitExceeded:
            self.parts, self.changes = before
            raise
        self.gates += 1
        return self

    def _list_gate(self, p: _Part, m: np.ndarray, local: list[int]) -> tuple[np.ndarray, np.ndarray]:
        keys, values = p.data
        k, one = len(local), np.uint64(1)
        column = np.zeros(len(keys), np.int64)
        for i, q in enumerate(local):
            column |= ((keys >> np.uint64(q)) & one).astype(np.int64) << (k - 1 - i)
        rest = keys & ~np.uint64(sum(1 << q for q in local))
        new_keys, new_values = [], []
        for r in range(1 << k):
            f = m[r, column]
            at = np.flatnonzero(f)
            new_keys.append(rest[at] | np.uint64(sum((r >> (k - 1 - i) & 1) << q for i, q in enumerate(local))))
            new_values.append(f[at] * values[at])
        keys, where = np.unique(np.concatenate(new_keys), return_inverse=True)
        values = np.concatenate(new_values)
        total = np.bincount(where.reshape(-1), values.real, len(keys)) + 1j * np.bincount(where.reshape(-1), values.imag, len(keys))
        keep = abs(total) > 1e-15
        if 24 * int(keep.sum()) > self.max_bytes - self.bytes + p.bytes and not (len(p.qubits) < 40 and self._room(16 << len(p.qubits), p.bytes)):
            # last chance before refusing: a diagram
            try:
                d = self._converted(p, "diagram")
            except ResourceLimitExceeded:
                raise ResourceLimitExceeded(f"the part of {len(p.qubits)} qubits fits in no form into the memory limit") from None
            d.root = d._apply(*d._levels(m, local), d.root, d.n)
            d._limit()
            self.changes.append((self.gates, "list", "diagram", len(p.qubits)))
            p.form = "diagram"
            return d  # type: ignore[return-value]
        return keys[keep], total[keep]

    def run(self, circuit: CircuitIR) -> "AdaptiveState":
        from .quantum.simulator import instruction_matrix
        if circuit.n_qubits != self.n or circuit.parameters:
            raise ValidationError("a circuit with the same qubits and with numbers as angles is needed")
        for x in circuit:
            if x.name == "barrier":
                continue
            if x.condition is not None or x.name in ("measure", "reset"):
                raise ValidationError("only gates; use sample for the results")
            self.apply(instruction_matrix(x), x.qubits)
        return self

    # -- reading
    def amplitude(self, state: int | str) -> complex:
        """Of a basis state: a number (qubit 0 is the lowest bit) or a text with qubit 0 as the last letter."""
        b = int(state, 2) if isinstance(state, str) else int(state)
        if not 0 <= b < 1 << self.n:
            raise ValidationError("there is no such basis state")
        out = 1 + 0j
        for p in self.parts:
            local = sum((b >> q & 1) << k for k, q in enumerate(p.qubits))
            if p.form == "list":
                at = int(np.searchsorted(p.data[0], np.uint64(local))) if self._sorted(p) else -1
                out *= p.data[1][at] if at < len(p.data[0]) and int(p.data[0][at]) == local else 0
            else:
                out *= p.data[local] if p.form == "vector" else p.data.amplitude(local)
        return complex(out)

    @staticmethod
    def _sorted(p: _Part) -> bool:
        if len(p.data[0]) > 1 and (p.data[0][1:] < p.data[0][:-1]).any():
            order = np.argsort(p.data[0])
            p.data = p.data[0][order], p.data[1][order]
        return True

    def vector(self) -> np.ndarray:
        if self.n > 20:
            raise ResourceLimitExceeded("more than 20 qubits are too many to write out")
        return np.array([self.amplitude(b) for b in range(1 << self.n)])

    def sample(self, shots: int, *, seed: int | None = None) -> dict[str, int]:
        """Counts of basis states, qubit 0 is the last letter."""
        rng = np.random.default_rng(seed)
        total = [0] * shots
        for p in self.parts:
            if p.form == "diagram":
                drawn = [int(k, 2) for k, c in p.data.sample(shots, seed=int(rng.integers(1 << 31))).items() for _ in range(c)]
                drawn = [drawn[i] for i in rng.permutation(shots)]
            else:
                w = abs(p.data[1] if p.form == "list" else p.data) ** 2
                at = rng.choice(len(w), shots, p=w / w.sum())
                drawn = [int(p.data[0][i]) for i in at] if p.form == "list" else at.tolist()
            for s, local in enumerate(drawn):
                for k, q in enumerate(p.qubits):
                    total[s] |= (local >> k & 1) << q
        out: dict[str, int] = {}
        for b in total:
            key = format(b, f"0{self.n}b")
            out[key] = out.get(key, 0) + 1
        return dict(sorted(out.items()))

    def norm(self) -> float:
        return math.prod(float(np.linalg.norm(p.data[1])) if p.form == "list" else float(np.linalg.norm(p.data)) if p.form == "vector" else p.data.norm() for p in self.parts)


__all__ = ["AdaptiveState"]
