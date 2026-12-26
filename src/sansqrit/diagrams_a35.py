"""States as decision diagrams with three kinds of labels, a new qubit order while a circuit runs, and tensors as diagrams.

    d = run_diagram(circuit, labels="pauli")      # one node per qubit for every stabilizer state
    d.nodes, d.amplitude(5), d.sample(1000)

``labels="numbers"``: complex factors on the edges. ``"pauli"``: a factor and a Pauli word on the edges (LIMDD). ``"none"``: no labels, all values are
in the end nodes (algebraic decision diagrams). All three give the same amplitudes; only their size differs. Python code: meant for structure, not for speed.
"""
from __future__ import annotations

import math
import time
from collections.abc import Hashable, Mapping, Sequence
from typing import Any

import numpy as np

from .errors import ResourceLimitExceeded, ValidationError
from .quantum.circuit_ir import CircuitIR

Edge = tuple[int, int, complex, int]  # x bits, z bits, factor, node; the word is i^|x&z| X^x Z^z
_ZERO: Edge = (0, 0, 0j, 0)
_I4 = (1, 1j, -1, -1j)
_SWAP = np.eye(4, dtype=complex)[[0, 2, 1, 3]]


def _times(x1: int, z1: int, x2: int, z2: int) -> tuple[int, int, complex]:
    x, z = x1 ^ x2, z1 ^ z2
    return x, z, _I4[((x1 & z1).bit_count() + (x2 & z2).bit_count() - (x & z).bit_count() + 2 * (z1 & x2).bit_count()) % 4]


class _Numbers:
    """Gives numbers that differ only by rounding one common value."""

    def __init__(self, grid: float = 1e-10):
        self.grid, self.cells = grid, {}

    def __call__(self, w: complex) -> complex:
        a, b = round(w.real / self.grid), round(w.imag / self.grid)
        for i in (a, a - 1, a + 1):
            for j in (b, b - 1, b + 1):
                v = self.cells.get((i, j))
                if v is not None and abs(v - w) < self.grid:
                    return v
        w = complex(w.real + 0.0, w.imag + 0.0)
        self.cells[a, b] = w
        return w


class StateDiagram:
    """A state of ``n`` qubits, starting with all zeros. ``order[k]`` is the qubit at level k; level 0 is at the bottom."""

    def __init__(self, n: int, *, labels: str = "numbers", order: Sequence[int] | None = None, max_nodes: int = 200_000):
        if labels not in ("numbers", "pauli", "none") or n < 1 or max_nodes < 1:
            raise ValidationError("labels are numbers, pauli or none, and at least one qubit is needed")
        self.n, self.labels, self.max_nodes = n, labels, max_nodes
        self.order = list(range(n)) if order is None else [int(q) for q in order]
        if sorted(self.order) != list(range(n)):
            raise ValidationError("the order must contain every qubit once")
        self._clear()
        end = self._end(1 + 0j)
        e: Edge = (0, 0, 1 + 0j, end)
        for k in range(n):
            e = self._make(k + 1, e, _ZERO)
        self.root = e
        self.peak, self.swaps = self.nodes, 0

    # ---------------------------------------------------------------- tables
    def _clear(self) -> None:
        self._level: list[int] = [-1]  # node 0 stands for the number zero
        self._low: list[Edge] = [_ZERO]
        self._high: list[Edge] = [_ZERO]
        self._value: list[complex] = [0j]
        self._group: list[list[tuple[int, int, int]]] = [[]]  # words that do not change a node: x, z, sign
        self._unique: dict[Hashable, int] = {}
        self._number = _Numbers()
        self._forget()

    def _forget(self) -> None:
        self._sum: dict[Hashable, Edge] = {}
        self._gate: dict[Hashable, Edge] = {}
        self._pair: dict[tuple[int, int], list] = {}
        self._scaled: dict[tuple[int, complex], int] = {}

    def _new(self, key: Hashable, level: int, low: Edge, high: Edge, value: complex = 0j) -> int:
        k = self._unique.get(key)
        if k is None:
            if len(self._level) > 4 * self.max_nodes:
                raise ResourceLimitExceeded(f"more than {self.max_nodes} nodes")
            k = self._unique[key] = len(self._level)
            self._level.append(level)
            self._low.append(low)
            self._high.append(high)
            self._value.append(value)
            self._group.append(self._stabilizer(level, low, high) if self.labels == "pauli" and level else [])
        return k

    def _end(self, value: complex) -> int:
        value = self._number(value) if self.labels == "none" else 1 + 0j
        return self._new(("end", value), 0, _ZERO, _ZERO, value)

    # ---------------------------------------------------------------- groups of Pauli words
    def _stabilizer(self, n: int, low: Edge, high: Edge) -> list[tuple[int, int, int]]:
        top, a = 1 << (n - 1), self._group[low[3]]
        if not high[2]:
            return [*a, (0, top, 1)]
        x, z, w, b = high
        m = n - 1
        moved = [(p, q, s * (-1 if ((x & q).bit_count() + (z & p).bit_count()) % 2 else 1)) for p, q, s in self._group[b]]
        out = []
        # words of both groups (method of Zassenhaus)
        lead: dict[int, int] = {}
        for v in [(p << m | q) * ((1 << 2 * m) + 1) for p, q, _ in a] + [(p << m | q) << 2 * m for p, q, _ in moved]:
            while v >> 2 * m:
                k = v.bit_length()
                if k not in lead:
                    lead[k] = v
                    break
                v ^= lead[k]
            else:
                if v:
                    p, q = v >> m, v & ((1 << m) - 1)
                    s, t = self._sign(a, p, q, m), self._sign(moved, p, q, m)
                    out.append((p, q | (0 if s == t else top), s))
        if low[3] == b and abs(abs(w) - 1) < 1e-9:
            if abs(w * w - 1) < 1e-9:
                out.append((x | top, z, 1 if w.real > 0 else -1))
            elif abs(w * w + 1) < 1e-9:
                out.append((x | top, z | top, 1 if w.imag > 0 else -1))
        return out

    @staticmethod
    def _sign(group: list[tuple[int, int, int]], p: int, q: int, m: int) -> int:
        """Sign of the word with these bits in the group (it must be in it)."""
        rows: dict[int, tuple[int, int, int, complex]] = {}

        def reduce(v, x, z, s):
            while v:
                k = v.bit_length()
                if k not in rows:
                    return v, x, z, s
                u, x2, z2, s2 = rows[k]
                x, z, f = _times(x, z, x2, z2)
                v, s = v ^ u, s * s2 * f
            return 0, x, z, s
        for x, z, s in group:
            r = reduce(x << m | z, x, z, complex(s))
            if r[0]:
                rows[r[0].bit_length()] = r
        # word * (product of members) = s * 1, so the product is s * word
        v, _, _, s = reduce(p << m | q, p, q, 1 + 0j)
        if v:
            raise AssertionError("the word is not in the group")
        return 1 if s.real > 0 else -1

    def _basis(self, a: int, b: int, m: int) -> list[tuple[int, tuple, tuple]]:
        """Reduced rows for the words of both groups: bits, member of the first group, member of the second."""
        key = (a, b)
        if key not in self._pair:
            rows: dict[int, tuple[int, tuple, tuple]] = {}
            one = (0, 0, 1 + 0j)

            def join(u, v):
                x, z, f = _times(u[0], u[1], v[0], v[1])
                return x, z, u[2] * v[2] * f
            for first, group in ((True, self._group[a]), (False, self._group[b])):
                for x, z, s in group:
                    v, g, h = x << m | z, (x, z, complex(s)) if first else one, one if first else (x, z, complex(s))
                    while v:
                        k = v.bit_length()
                        if k not in rows:
                            rows[k] = (v, g, h)
                            break
                        u, g2, h2 = rows[k]
                        v, g, h = v ^ u, join(g, g2), join(h2, h)
            self._pair[key] = [rows[k] for k in sorted(rows, reverse=True)]
        return self._pair[key]

    def _reduce(self, a: int, c: Edge, m: int) -> tuple[tuple[int, int, complex], Edge]:
        """a + c = g (a + c') with the simplest word in c' and a word g that does not change a."""
        x, z, w, b = c
        g = (0, 0, 1 + 0j)
        for v, left, right in self._basis(a, b, m):
            if (x << m | z) >> (v.bit_length() - 1) & 1:
                x, z, f = _times(left[0], left[1], x, z)
                w *= f * left[2]
                x, z, f = _times(x, z, right[0], right[1])
                w *= f * right[2]
                p, q, f = _times(g[0], g[1], left[0], left[1])
                g = (p, q, g[2] * f * left[2].conjugate())
        return g, (x, z, w, b)

    # ---------------------------------------------------------------- nodes
    def _push(self, k: int, w: complex) -> int:
        """Without labels: the node for w times this node."""
        if abs(w - 1) < 1e-15 or not k:
            return k
        key = (k, self._number(w))
        if key not in self._scaled:
            if self._level[k] == 0:
                v = self._value[k] * w
                out = self._end(v) if abs(v) > 1e-14 else 0
            else:
                out = self._make(self._level[k], *((0, 0, 1 + 0j, self._push(e[3], w)) if e[3] else _ZERO for e in (self._low[k], self._high[k])))[3]
            self._scaled[key] = out
        return self._scaled[key]

    def _make(self, n: int, low: Edge, high: Edge) -> Edge:
        """The edge to |0> low + |1> high, a state of n qubits."""
        if not low[2] and not high[2]:
            return _ZERO
        if self.labels == "none":
            a, b = (self._push(e[3], e[2]) if e[2] else 0 for e in (low, high))
            if not a and not b:
                return _ZERO
            one = lambda k: (0, 0, 1 + 0j, k) if k else _ZERO
            return 0, 0, 1 + 0j, self._new((n, a, b), n, one(a), one(b))
        if self.labels == "numbers":
            f = low[2] if abs(low[2]) >= abs(high[2]) * (1 - 1e-9) else high[2]
            u, v = self._number(low[2] / f), self._number(high[2] / f)
            low, high = (0, 0, u, low[3]) if u else _ZERO, (0, 0, v, high[3]) if v else _ZERO
            return 0, 0, f, self._new((n, low, high), n, low, high)
        m, top = n - 1, 1 << (n - 1)
        px, pz, f = 0, 0, 1 + 0j
        if not low[2] or (high[2] and high[3] < low[3]):
            low, high, px = high, low, top
        x, z, w, a = low
        px, pz, g = _times(px, pz, x, z)
        f *= w * g
        if high[2]:
            x2, z2, w2, b = high
            x2, z2, g = _times(x, z, x2, z2)
            word, (x2, z2, w2, b) = self._reduce(a, (x2, z2, w2 / w * g, b), m)
            px, pz, g = _times(px, pz, word[0], word[1])
            f *= g * word[2]
            if a == b and abs(w2) > 1 + 1e-9:
                px, pz, g = _times(px, pz, top, 0)
                f *= g
                px, pz, g = _times(px, pz, x2, z2)
                f, w2 = f * g * w2, 1 / w2
            for _ in range(2):
                if w2.real < -1e-10 * abs(w2) or (abs(w2.real) <= 1e-10 * abs(w2) and w2.imag < 0):
                    px, pz, g = _times(px, pz, 0, top)
                    f, w2 = f * g, -w2
                if a == b and abs(abs(w2) - 1) <= 1e-9 and w2.imag < -1e-10:
                    px, pz, g = _times(px, pz, top, 0)
                    f *= g
                    px, pz, g = _times(px, pz, x2, z2)
                    f, w2 = f * g * w2, 1 / w2
                else:
                    break
            w2 = self._number(w2)
            high = (x2, z2, w2, b) if w2 else _ZERO
        low = (0, 0, 1 + 0j, a)
        return px, pz, f, self._new((n, low, high), n, low, high)

    def _children(self, e: Edge, n: int) -> tuple[Edge, Edge]:
        """|0> and |1> part of an edge, seen from the top qubit."""
        x, z, w, k = e
        low, high = self._low[k], self._high[k]
        if self.labels != "pauli":
            return (0, 0, w * low[2], low[3]) if low[2] else _ZERO, (0, 0, w * high[2], high[3]) if high[2] else _ZERO
        top = 1 << (n - 1)
        a, b = bool(x & top), bool(z & top)
        x, z, w = x & ~top, z & ~top, w * (1j if a and b else 1)

        def on(c, f):
            if not c[2]:
                return _ZERO
            p, q, g = _times(x, z, c[0], c[1])
            return p, q, f * g * c[2], c[3]
        low, high = on(low, w), on(high, -w if b else w)
        return (high, low) if a else (low, high)

    def _add(self, e: Edge, f: Edge, n: int) -> Edge:
        if not e[2]:
            return f
        if not f[2]:
            return e
        if f[3] < e[3]:
            e, f = f, e
        if self.labels == "none":
            a, b = self._push(e[3], e[2]), self._push(f[3], f[2])
            if a > b:
                a, b = b, a
            if n == 0:
                v = self._value[a] + self._value[b]
                return (0, 0, 1 + 0j, self._end(v)) if abs(v) > 1e-13 * max(abs(self._value[a]), abs(self._value[b])) else _ZERO
            outer, c, a = (0, 0, 1 + 0j), (0, 0, 1 + 0j, b), a
        else:
            a = e[3]
            x, z, g = _times(e[0], e[1], f[0], f[1])
            c = (x, z, g * f[2] / e[2], f[3])
            outer = e[:3]
            if self.labels == "pauli" and n:
                word, c = self._reduce(a, c, n)
                x, z, g = _times(outer[0], outer[1], word[0], word[1])
                outer = (x, z, outer[2] * g * word[2])
            if a == c[3] and not c[0] and not c[1]:
                w = 1 + c[2]
                return (outer[0], outer[1], outer[2] * w, a) if abs(w) > 1e-13 * max(1, abs(c[2])) else _ZERO
        key = (a, c[0], c[1], self._number(c[2]), c[3])
        if abs(c[2]) < 1e-14:
            return (*outer, a)
        if key not in self._sum:
            u, v = self._children((0, 0, 1 + 0j, a), n), self._children(c, n)
            self._sum[key] = self._make(n, self._add(u[0], v[0], n - 1), self._add(u[1], v[1], n - 1))
        r = self._sum[key]
        if not r[2]:
            return _ZERO
        x, z, g = _times(outer[0], outer[1], r[0], r[1])
        return x, z, outer[2] * g * r[2], r[3]

    # ---------------------------------------------------------------- gates
    def _apply(self, m: np.ndarray, levels: tuple[int, ...], e: Edge, n: int) -> Edge:
        """A matrix on the levels (highest first, highest is the most significant bit)."""
        x, z, w, k = e
        if not w:
            return _ZERO
        if x or z:  # M P = P (P M P)
            size = len(levels)
            a = sum((x >> q & 1) << (size - 1 - i) for i, q in enumerate(levels))
            b = sum((z >> q & 1) << (size - 1 - i) for i, q in enumerate(levels))
            if a or b:
                index = np.arange(1 << size)
                sign = np.array([1 - 2 * ((int(i) & b).bit_count() & 1) for i in index])
                m = (sign[:, None] * m * sign)[np.ix_(index ^ a, index ^ a)]
        m = np.ascontiguousarray(m)
        if not m.any():
            return _ZERO
        d = m[0, 0]
        if abs(m - d * np.eye(len(m))).max() < 1e-15:
            return (x, z, w * complex(d), k) if d else _ZERO
        key = ((np.round(m, 11) + 0.0).tobytes(), levels, k)
        if key not in self._gate:
            low, high = self._children((0, 0, 1 + 0j, k), n)
            if levels[0] == n - 1:
                h = len(m) // 2
                parts = [self._add(self._apply(m[i * h:i * h + h, :h], levels[1:], low, n - 1), self._apply(m[i * h:i * h + h, h:], levels[1:], high, n - 1), n - 1) for i in (0, 1)]
            else:
                parts = [self._apply(m, levels, low, n - 1), self._apply(m, levels, high, n - 1)]
            self._gate[key] = self._make(n, *parts)
        r = self._gate[key]
        if not r[2]:
            return _ZERO
        x, z, g = _times(x, z, r[0], r[1])
        return x, z, w * g * r[2], r[3]

    def _levels(self, matrix: np.ndarray, qubits: Sequence[int]) -> tuple[np.ndarray, tuple[int, ...]]:
        place = {q: k for k, q in enumerate(self.order)}
        levels = [place[q] for q in qubits]
        want = sorted(range(len(levels)), key=lambda i: -levels[i])
        k = len(levels)
        t = np.asarray(matrix, complex).reshape((2,) * 2 * k).transpose([*want, *(k + i for i in want)]).reshape(1 << k, 1 << k)
        return t, tuple(levels[i] for i in want)

    def apply(self, matrix: Any, qubits: Sequence[int]) -> "StateDiagram":
        """A gate; the first qubit is the most significant bit of the matrix."""
        m = np.asarray(matrix, complex)
        if m.shape != (1 << len(qubits),) * 2 or len(set(qubits)) != len(qubits) or not set(qubits) <= set(range(self.n)) or not np.isfinite(m).all():
            raise ValidationError("the matrix does not fit to the qubits")
        self.root = self._apply(*self._levels(m, qubits), self.root, self.n)
        self._limit()
        return self

    def _limit(self) -> None:
        now = self.nodes
        self.peak = max(self.peak, now)
        if now > self.max_nodes:
            raise ResourceLimitExceeded(f"{now} nodes, more than {self.max_nodes}")
        if len(self._level) > max(20_000, 8 * now):
            self.compact()
        elif len(self._sum) + len(self._gate) > 400_000:
            self._forget()

    def swap(self, level: int) -> "StateDiagram":
        """Exchange the qubits at this level and the next one; the state stays the same."""
        if not 0 <= level < self.n - 1:
            raise ValidationError("there is no such pair of levels")
        self.root = self._apply(_SWAP, (level + 1, level), self.root, self.n)
        self.order[level], self.order[level + 1] = self.order[level + 1], self.order[level]
        self.swaps += 1
        return self

    def sift(self, *, reach: int | None = None, give_up: float = 1.5) -> "StateDiagram":
        """Move every qubit through its neighbours and leave it where the diagram is smallest (Rudell)."""
        reach = self.n if reach is None else reach
        for q in sorted(range(self.n), key=lambda q: -self.widths()[self.order.index(q)]):
            best, start = self.nodes, self.order.index(q)
            place = start
            for step in (1, -1):
                at = self.order.index(q)
                while 0 <= at + step < self.n and (at + step - start) * step <= reach:
                    self.swap(min(at, at + step))
                    at += step
                    now = self.nodes
                    if now < best:
                        best, place = now, at
                    if now > give_up * best + 8 and (at - start) * step > 0:
                        break
            while (at := self.order.index(q)) != place:
                self.swap(min(at, at + (1 if place > at else -1)))
            self._limit()
        return self

    # ---------------------------------------------------------------- reading
    def _reach(self) -> list[int]:
        seen, stack = set(), [self.root[3]]
        while stack:
            k = stack.pop()
            if k and k not in seen:
                seen.add(k)
                stack += [self._low[k][3], self._high[k][3]]
        return sorted(seen)

    @property
    def nodes(self) -> int:
        """Nodes of the state; without labels every different value counts as one."""
        return len(self._reach())

    def widths(self) -> list[int]:
        """Nodes per level from the bottom, without the end nodes."""
        out = [0] * self.n
        for k in self._reach():
            if self._level[k]:
                out[self._level[k] - 1] += 1
        return out

    @property
    def bytes(self) -> int:
        """What an array of the nodes would need: two node numbers of 4 bytes, and per edge label 16 bytes and the word."""
        reach = self._reach()
        ends = sum(self._level[k] == 0 for k in reach)
        if self.labels == "none":
            return 8 * (len(reach) - ends) + 16 * ends
        if self.labels == "numbers":
            return 40 * (len(reach) - ends)
        return sum(24 + (2 * self._level[k] + 7) // 8 for k in reach if self._level[k])

    def compact(self) -> "StateDiagram":
        """Forget everything that the state does not need."""
        keep = self._reach()
        new = {0: 0} | {k: i + 1 for i, k in enumerate(keep)}
        move = lambda e: (*e[:3], new[e[3]])
        old = self._level, self._low, self._high, self._value, self._group
        self._clear()
        self._level += [old[0][k] for k in keep]
        self._low += [move(old[1][k]) for k in keep]
        self._high += [move(old[2][k]) for k in keep]
        self._value += [old[3][k] for k in keep]
        self._group += [old[4][k] for k in keep]
        for k in range(1, len(self._level)):
            n, low, high = self._level[k], self._low[k], self._high[k]
            for w in (low[2], high[2], self._value[k]):
                self._number(w)
            self._unique[("end", self._value[k]) if n == 0 else (n, low[3], high[3]) if self.labels == "none" else (n, low, high)] = k
        self.root = move(self.root)
        return self

    def _walk(self, index: int) -> complex:
        e = self.root
        for n in range(self.n, 0, -1):
            if not e[2]:
                return 0j
            e = self._children(e, n)[index >> self.order[n - 1] & 1]
        return e[2] * self._value[e[3]] if e[2] else 0j

    def amplitude(self, state: int | str) -> complex:
        """Of a basis state: a number (qubit 0 is the lowest bit) or a text with qubit 0 as the last letter."""
        k = int(state, 2) if isinstance(state, str) else int(state)
        if not 0 <= k < 1 << self.n:
            raise ValidationError("there is no such basis state")
        return self._walk(k)

    def vector(self) -> np.ndarray:
        if self.n > 20:
            raise ResourceLimitExceeded("more than 20 qubits are too many to write out")

        def full(e, n):
            if not e[2]:
                return np.zeros(1 << n, complex)
            if n == 0:
                return np.array([e[2] * self._value[e[3]]])
            return np.concatenate([full(c, n - 1) for c in self._children(e, n)])
        v = full(self.root, self.n)
        index = np.arange(1 << self.n)
        return v[sum((index >> q & 1) << k for k, q in enumerate(self.order))]

    def _weights(self) -> dict[int, float]:
        out = {0: 0.0}
        for k in sorted(self._reach(), key=lambda k: self._level[k]):
            out[k] = abs(self._value[k]) ** 2 if self._level[k] == 0 else sum(abs(e[2]) ** 2 * out[e[3]] for e in (self._low[k], self._high[k]))
        return out

    def norm(self) -> float:
        return math.sqrt(abs(self.root[2]) ** 2 * self._weights()[self.root[3]])

    def sample(self, shots: int, *, seed: int | None = None) -> dict[str, int]:
        """Counts of basis states, qubit 0 is the last letter."""
        rng, w, out = np.random.default_rng(seed), self._weights(), {}
        stack = [(self.root, self.n, 0, int(shots))]
        while stack:
            e, n, index, k = stack.pop()
            if not k:
                continue
            if n == 0:
                out[format(index, f"0{self.n}b")] = k
                continue
            a, b = self._children(e, n)
            p, q = (abs(c[2]) ** 2 * w[c[3]] for c in (a, b))
            ones = int(rng.binomial(k, min(1.0, q / (p + q))))
            stack += [(a, n - 1, index, k - ones), (b, n - 1, index | 1 << self.order[n - 1], ones)]
        return dict(sorted(out.items()))


def run_diagram(circuit: CircuitIR, *, labels: str = "numbers", reorder: float | None = None, order: Sequence[int] | None = None, max_nodes: int = 200_000, trace: list[int] | None = None) -> StateDiagram:
    """Run a circuit without measurements. With ``reorder`` (for example 2) the qubits are sorted anew each time the diagram has grown by this factor since the last time.

    ``trace`` receives the number of nodes after every gate."""
    from .quantum.simulator import instruction_matrix
    if circuit.parameters or (reorder is not None and not reorder > 1):
        raise ValidationError("angles must have values and the factor for a new order must be above 1")
    d = StateDiagram(circuit.n_qubits, labels=labels, order=order, max_nodes=max_nodes)
    last = max(16, 2 * circuit.n_qubits)
    for x in circuit:
        if x.name == "barrier":
            continue
        if x.condition is not None or x.name in ("measure", "reset"):
            raise ValidationError("only circuits of gates can become a diagram")
        d.apply(instruction_matrix(x), x.qubits)
        if reorder is not None and d.nodes > reorder * last:
            d.sift()
            last = max(last, d.nodes)
        if trace is not None:
            trace.append(d.nodes)
    return d


# ------------------------------------------------------------------ tensors as diagrams
class TensorDiagrams:
    """Tensors whose indices have two values, as diagrams in one fixed order of the indices. A tensor is an edge ``(factor, node)``."""

    def __init__(self, order: Sequence[Hashable], *, max_nodes: int = 200_000):
        self.place = {name: k for k, name in enumerate(order)}
        if len(self.place) != len(order):
            raise ValidationError("every index once")
        self.max_nodes = max_nodes
        self.nodes: list[tuple[int, tuple[complex, int], tuple[complex, int]]] = [(1 << 60, (0j, 0), (0j, 0))]
        self._unique: dict[Hashable, int] = {}
        self._sums: dict[Hashable, tuple[complex, int]] = {}
        self._number = _Numbers()

    def _make(self, v: int, low: tuple[complex, int], high: tuple[complex, int]) -> tuple[complex, int]:
        if not low[0] and not high[0]:
            return 0j, 0
        if low[1] == high[1] and abs(low[0] - high[0]) <= 1e-13 * abs(low[0]):
            return low
        f = low[0] if abs(low[0]) >= abs(high[0]) * (1 - 1e-9) else high[0]
        a, b = self._number(low[0] / f), self._number(high[0] / f)
        key = (v, (a, low[1] if a else 0), (b, high[1] if b else 0))
        if key not in self._unique:
            if len(self.nodes) >= 4 * self.max_nodes:
                raise ResourceLimitExceeded(f"more than {self.max_nodes} nodes")
            self._unique[key] = len(self.nodes)
            self.nodes.append(key)
        return f, self._unique[key]

    def of(self, tensor: Any, indices: Sequence[Hashable]) -> tuple[complex, int]:
        t = np.asarray(tensor, complex)
        if t.shape != (2,) * len(indices) or len(set(indices)) != len(indices) or not set(indices) <= set(self.place):
            raise ValidationError("one known index per direction of length 2 is needed")
        at = sorted(range(len(indices)), key=lambda k: self.place[indices[k]])
        t, places = t.transpose(at) if at else t, [self.place[indices[k]] for k in at]

        def build(t, k):
            if t.ndim == 0:
                return (complex(t), 0) if t else (0j, 0)
            return self._make(places[k], build(t[0], k + 1), build(t[1], k + 1))
        return build(t, 0)

    def _part(self, e: tuple[complex, int], v: int) -> tuple[tuple[complex, int], tuple[complex, int]]:
        w, low, high = self.nodes[e[1]]
        if w != v:
            return e, e
        return (e[0] * low[0], low[1]), (e[0] * high[0], high[1])

    def add(self, a: tuple[complex, int], b: tuple[complex, int]) -> tuple[complex, int]:
        if not a[0]:
            return b
        if not b[0]:
            return a
        if a[1] > b[1]:
            a, b = b, a
        r = b[0] / a[0]
        if a[1] == b[1]:
            return (a[0] * (1 + r), a[1]) if abs(1 + r) > 1e-13 * max(1, abs(r)) else (0j, 0)
        key = (a[1], b[1], self._number(r))
        if key not in self._sums:
            v = min(self.nodes[a[1]][0], self.nodes[b[1]][0])
            p, q = self._part((1 + 0j, a[1]), v), self._part((r, b[1]), v)
            self._sums[key] = self._make(v, self.add(p[0], q[0]), self.add(p[1], q[1]))
        w, k = self._sums[key]
        return w * a[0], k

    def contract(self, a: tuple[complex, int], b: tuple[complex, int], over: Sequence[Hashable] = ()) -> tuple[complex, int]:
        """Multiply two tensors entry by entry in equal indices and sum over the indices in ``over``."""
        places = sorted(self.place[x] for x in over)
        memo: dict[tuple[int, int, int], tuple[complex, int]] = {}

        def go(x, y, k):
            if not x[0] or not y[0]:
                return 0j, 0
            key = (x[1], y[1], k)
            if key not in memo:
                v = min(self.nodes[x[1]][0], self.nodes[y[1]][0])
                j = k
                while j < len(places) and places[j] < v:
                    j += 1
                if v == 1 << 60:
                    out = (1 + 0j, 0)
                else:
                    summed = j < len(places) and places[j] == v
                    p, q = self._part((1 + 0j, x[1]), v), self._part((1 + 0j, y[1]), v)
                    low, high = go(p[0], q[0], j + summed), go(p[1], q[1], j + summed)
                    out = self.add(low, high) if summed else self._make(v, low, high)
                memo[key] = out[0] * 2 ** (j - k), out[1]
            w, n = memo[key]
            return (w * x[0] * y[0], n) if w else (0j, 0)
        return go(a, b, 0)

    def size(self, e: tuple[complex, int]) -> int:
        seen, stack = set(), [e[1]]
        while stack:
            k = stack.pop()
            if k and k not in seen:
                seen.add(k)
                stack += [self.nodes[k][1][1], self.nodes[k][2][1]]
        return len(seen)

    def at(self, e: tuple[complex, int], values: Mapping[Hashable, int]) -> complex:
        w, k = e
        by = {self.place[a]: v for a, v in values.items()}
        while k:
            v, *parts = self.nodes[k]
            if v not in by:
                raise ValidationError("a value for every index is needed")
            f, k = parts[by[v]]
            w *= f
        return w

    def dense(self, e: tuple[complex, int], indices: Sequence[Hashable]) -> np.ndarray:
        if len(indices) > 20:
            raise ResourceLimitExceeded("more than 20 indices are too many to write out")
        at = sorted(range(len(indices)), key=lambda k: self.place[indices[k]])
        places = [self.place[indices[k]] for k in at]

        def full(e, k):
            if k == len(places):
                if e[1]:
                    raise ValidationError("the tensor has more indices")
                return np.array(e[0])
            return np.stack([full(p, k + 1) for p in self._part(e, places[k])])
        return full(e, 0).transpose(np.argsort(at)) if at else full(e, 0)


def tensor_run(circuit: CircuitIR, *, output: int | None = None, schedule: str = "small", max_nodes: int = 200_000) -> dict[str, Any]:
    """Contract a circuit on zeros with tensor diagrams: the whole state, or one amplitude with ``output``.

    Diagonal gates need no new index. ``schedule="time"`` takes the gates one after the other, ``"small"`` always joins the neighbours with the smallest diagrams."""
    from .quantum.simulator import instruction_matrix
    if circuit.parameters or schedule not in ("small", "time"):
        raise ValidationError("angles must have values; the schedule is small or time")
    n, wires, tensors, names = circuit.n_qubits, {}, [], []
    for q in range(n):
        wires[q] = (q, 0)
        names.append((q, 0))
        tensors.append((np.array([1, 0]), [(q, 0)]))
    for x in circuit:
        if x.name == "barrier":
            continue
        if x.condition is not None or x.name in ("measure", "reset"):
            raise ValidationError("only circuits of gates can be contracted")
        m, k = instruction_matrix(x), len(x.qubits)
        if not np.any(m - np.diag(np.diag(m))):
            tensors.append((np.diag(m).reshape((2,) * k), [wires[q] for q in x.qubits]))
            continue
        old = [wires[q] for q in x.qubits]
        for q in x.qubits:
            wires[q] = (q, wires[q][1] + 1)
            names.append(wires[q])
        tensors.append((m.reshape((2,) * 2 * k), [wires[q] for q in x.qubits] + old))
    keep = set(wires.values())
    if output is not None:
        if not 0 <= output < 1 << n:
            raise ValidationError("there is no such basis state")
        tensors += [(np.eye(2)[output >> q & 1], [wires[q]]) for q in range(n)]
        keep = set()
    start = time.perf_counter()
    d = TensorDiagrams(sorted(names), max_nodes=max_nodes)
    live: dict[int, tuple[tuple[complex, int], frozenset]] = {k: (d.of(t, i), frozenset(i)) for k, (t, i) in enumerate(tensors)}
    holders: dict[Hashable, set[int]] = {}
    for k, (_, i) in live.items():
        for a in i:
            holders.setdefault(a, set()).add(k)
    sizes = {k: d.size(e) for k, (e, _) in live.items()}
    peak, following = max(sizes.values()), len(live)
    while len(live) > 1:
        keys = sorted(live)
        if schedule == "time":
            a, b = keys[-1] if keys[-1] >= len(tensors) else keys[0], keys[0] if keys[-1] >= len(tensors) else keys[1]
        else:
            pairs = {(min(p, q), max(p, q)) for h in holders.values() if len(h) > 1 for p in h for q in h if p != q}
            a, b = min(pairs or {(keys[0], keys[1])}, key=lambda p: (sizes[p[0]] * sizes[p[1]], len(live[p[0]][1] ^ live[p[1]][1]), p))
        (e, i), (f, j) = live.pop(a), live.pop(b)
        over = [x for x in i | j if x not in keep and holders[x] <= {a, b}]
        r, rest = d.contract(e, f, over), (i | j) - set(over)
        for x in i | j:
            holders[x] -= {a, b}
        for x in rest:
            holders[x].add(following)
        live[following], sizes[following] = (r, rest), d.size(r)
        peak = max(peak, sizes[following])
        following += 1
    (e, _), = live.values()
    out: dict[str, Any] = {"diagrams": d, "tensor": e, "nodes": d.size(e), "peak_nodes": peak, "seconds": time.perf_counter() - start}
    if output is not None:
        out["amplitude"] = e[0]
    else:
        out["indices"] = [wires[q] for q in reversed(range(n))]  # highest qubit first
        if n <= 20:
            out["vector"] = lambda: d.dense(e, out["indices"]).reshape(-1)
    return out


# ------------------------------------------------------------------ which form grows how
def compare_growth(circuit: CircuitIR, *, max_nodes: int = 100_000, every: int = 1) -> dict[str, Any]:
    """Memory of the state after every gate in seven forms, for circuits of up to 14 qubits, checked against the state vector.

    The train of matrices keeps every singular value above 1e-10 of the largest. Largest sizes and times of whole runs are in ``peak`` and ``seconds``."""
    from .quantum.simulator import apply_matrix, instruction_matrix
    n = circuit.n_qubits
    if n > 14 or circuit.parameters or every < 1:
        raise ValidationError("up to 14 qubits and circuits without open angles")
    runs: dict[str, StateDiagram | None] = {"numbers": StateDiagram(n, max_nodes=max_nodes), "pauli": StateDiagram(n, labels="pauli", max_nodes=max_nodes), "none": StateDiagram(n, labels="none", max_nodes=max_nodes)}
    psi = np.zeros(1 << n, complex)
    psi[0] = 1
    rows: list[dict[str, float]] = []
    seconds = dict.fromkeys(runs, 0.0)
    for k, x in enumerate(circuit):
        if x.name == "barrier":
            continue
        m = instruction_matrix(x)
        psi = apply_matrix(psi, n, m, x.qubits)
        for name, d in runs.items():
            t = time.perf_counter()
            if d is not None:
                try:
                    d.apply(m, x.qubits)
                except ResourceLimitExceeded:
                    runs[name] = None
            seconds[name] += time.perf_counter() - t
        if (k + 1) % every and k + 1 < len(circuit):
            continue
        ranks = [1]
        for c in range(1, n):
            s = np.linalg.svd(psi.reshape(1 << (n - c), 1 << c), compute_uv=False)
            ranks.append(int((s > 1e-10 * s[0]).sum()))
        ranks.append(1)
        support = int((abs(psi) > 1e-12).sum())
        rows.append({"gate": k + 1, "dense": 16 << n, "sparse": 24 * support, "train": sum(32 * a * b for a, b in zip(ranks, ranks[1:])), "largest_rank": max(ranks)} | {f"diagram_{name}": d.bytes if d is not None else math.inf for name, d in runs.items()})
    difference = {name: float(np.linalg.norm(d.vector() - psi)) for name, d in runs.items() if d is not None}
    names = [k for k in rows[0] if k not in ("gate", "largest_rank")] if rows else []
    return {"rows": rows, "peak": {k: max(r[k] for r in rows) for k in names}, "seconds": seconds, "difference": difference}


__all__ = ["StateDiagram", "run_diagram", "TensorDiagrams", "tensor_run", "compare_growth"]
