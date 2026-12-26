"""Weighted folding of matrices: equal blocks, up to a factor, are stored once and their products are computed once.

A matrix of side 2**width is a tree of quadrants in the order 00, 01, 10, 11 (row bit first, highest bit first). Equal quadrants
share one node, and the common factor lives on the edge above it. The same kernel serves two number types:

* ``DDManager``: complex128. No tolerance-driven deletion or approximate merging; ordinary roundoff applies, and it can keep
  equal blocks apart.
* ``ExactDDManager``: fractions times roots of unity (``exactforms_a35.Cyclo``). Equal means equal; meant for whole numbers,
  fractions and Clifford+T circuits.

Folding pays for matrices with repeating structure. A general matrix of 2**n rows has 4**n independent numbers, which nothing
stores exactly in less; there it is far slower and larger than NumPy. Memory and work limits are counts, not process memory.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from functools import wraps
from itertools import product
from math import isfinite
import threading

import numpy as np

from .errors import ValidationError, ResourceLimitExceeded

Edge = tuple[int, complex]
ZERO: Edge = (0, 0j)
ONE: Edge = (0, 1+0j)
_QUADRANTS = ((0, 0), (0, 1), (1, 0), (1, 1))


def _locked(method):
    @wraps(method)
    def call(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)
    return call


@dataclass(frozen=True)
class DDMatrix:
    """A handle on a folded matrix. ``logical`` is the shape when it is not the full square of side ``2**width``."""
    manager: "DDManager"
    width: int
    edge: Edge
    logical: tuple[int, int] | None = None

    @property
    def shape(self): return self.logical or (1 << self.width,)*2
    @property
    def node_count(self): return self.manager.reachable(self)
    @property
    def nnz(self): return self.manager.count_nonzero(self)
    def entry(self, row, col): return self.manager.entry(self, row, col)
    def block(self, row, col, bits): return self.manager.block(self, row, col, bits)
    def to_dense(self, *, max_entries=1 << 18): return self.manager.to_dense(self, max_entries=max_entries)
    def __matmul__(self, other): return self.manager.multiply(self, other if isinstance(other, DDMatrix) else self.manager.fold(other))
    def __add__(self, other): return self.manager.add(self, other)
    def scale(self, x): return DDMatrix(self.manager, self.width, self.manager._scale(self.edge, self.manager._number(x)), self.logical)


@dataclass(frozen=True)
class DeferredProduct:
    """A product that has not been computed. An entry is found by summing over the shared indices, without building the result."""
    factors: tuple

    @property
    def shape(self): return (self.factors[0].shape[0], self.factors[-1].shape[1])
    def entry(self, row, col): return self.factors[0].manager.contract(self.factors, row, col)

    def evaluate(self):
        out = self.factors[0]
        for f in self.factors[1:]:
            out = out.manager.multiply(out, f)
        return out


class DDManager:
    exact = False
    unit = 1+0j

    def __init__(self, *, max_nodes=250000, max_work=2000000, max_cached=200000):
        if type(max_nodes) != int or type(max_work) != int or type(max_cached) != int or not 1 <= max_nodes <= 1000000 or not 1 <= max_work <= 10000000 or not 1 <= max_cached <= 4000000:
            raise ValidationError("invalid DD budget")
        self.max_nodes = max_nodes; self.max_work = max_work; self.max_cached = max_cached
        # node 0 is terminal; zero edge to terminal represents any-size zero
        self.nodes = [None]; self.unique = {}
        self.stats = {"node_hits": 0, "node_misses": 0, "multiply_hits": 0, "multiply_misses": 0, "add_hits": 0, "budget_refusals": 0}
        self._work = 0; self._mul = {}; self._sum = {}
        self._lock = threading.RLock()

    def _fresh(self):
        return type(self)(max_nodes=self.max_nodes, max_work=self.max_work, max_cached=self.max_cached)

    # ------------------------------------------------------------ number type
    def _number(self, value):
        w = complex(value)
        if not (isfinite(w.real) and isfinite(w.imag)):
            raise ValidationError("nonfinite DD coefficient")
        return w

    def _matrix(self, matrix):
        a = np.asarray(matrix, complex)
        if not np.isfinite(a).all():
            raise ValidationError("nonfinite matrix")
        return a

    def _pivot(self, children):
        p = max(range(4), key=lambda j: abs(children[j][1]))
        return p if children[p][1] else None

    def _ratio(self, w, pivot): return w / pivot
    def _key(self, level, edges): return (level, edges)
    def _value(self, w): return w

    @staticmethod
    def _edge(i, w):
        w = complex(w)
        if not (isfinite(w.real) and isfinite(w.imag)):
            raise ValidationError("nonfinite DD coefficient")
        return (i, w) if w else ZERO

    def _scale(self, e, w): return self._edge(e[0], e[1] * w)

    # ------------------------------------------------------------ kernel
    def _width(self, n):
        if type(n) != int or not 0 <= n <= 500:
            raise ValidationError("DD width must be 0..500")

    def _tick(self):
        self._work += 1
        if self._work > self.max_work:
            self.stats["budget_refusals"] += 1
            raise ResourceLimitExceeded("DD operation work budget")

    def _begin(self):
        """Start one operation. Finished products and sums stay: a node never changes, so they stay true."""
        self._work = 0
        if len(self._mul) + len(self._sum) > self.max_cached:
            self._mul.clear(); self._sum.clear()

    def _make(self, level, children):
        self._tick()
        p = self._pivot(children)
        if p is None:
            return ZERO
        weight = children[p][1]
        # explicit 1 at pivot avoids numerical drift for the same pivot
        edges = tuple(self._edge(i, self.unit if j == p else self._ratio(w, weight)) for j, (i, w) in enumerate(children))
        key = self._key(level, edges)
        node = self.unique.get(key)
        if node is not None:
            self.stats["node_hits"] += 1
        else:
            if len(self.nodes) - 1 >= self.max_nodes:
                self.stats["budget_refusals"] += 1
                raise ResourceLimitExceeded("DD node budget")
            node = len(self.nodes); self.nodes.append((level, edges)); self.unique[key] = node; self.stats["node_misses"] += 1
        return self._edge(node, weight)

    def _split(self, e, level):
        if e == ZERO:
            return (ZERO,)*4
        i, w = e
        if level < 1 or i == 0 or self.nodes[i][0] != level:
            raise ValidationError("DD edge level mismatch")
        return tuple(self._scale(x, w) for x in self.nodes[i][1])

    def _unit_children(self, i, level):
        if i == 0 or self.nodes[i][0] != level:
            raise ValidationError("DD node level mismatch")
        return self.nodes[i][1]

    def _check(self, a, b=None):
        if not isinstance(a, DDMatrix) or a.manager is not self:
            raise ValidationError("matrix belongs to another DD manager")
        if b is not None and (not isinstance(b, DDMatrix) or b.manager is not self):
            raise ValidationError("DD shape/manager mismatch")

    def _lift(self, edge, width, to):
        """The same matrix as the top left corner of a larger square of zeros."""
        for level in range(width + 1, to + 1):
            edge = self._make(level, (edge, ZERO, ZERO, ZERO))
        return edge

    def _wrap(self, width, edge, rows, cols):
        return DDMatrix(self, width, edge, None if rows == cols == 1 << width else (rows, cols))

    def _add(self, a, b, level):
        self._tick()
        if not a[1]:
            return b
        if not b[1]:
            return a
        if a[0] == b[0]:
            return self._edge(a[0], a[1] + b[1])
        if not level:
            return self._edge(0, a[1] + b[1])
        key = (level, a, b)
        if key in self._sum:
            self.stats["add_hits"] += 1
            return self._sum[key]
        aa, bb = self._split(a, level), self._split(b, level); parts = []
        for x, y in zip(aa, bb):
            parts.append(self._add(x, y, level - 1))
        result = self._make(level, parts); self._sum[key] = result
        return result

    def _multiply(self, a, b, level):
        self._tick()
        if not a[1] or not b[1]:
            return ZERO
        w = a[1] * b[1]
        if not level:
            return self._edge(0, w)
        key = (level, a[0], b[0])
        if key in self._mul:
            self.stats["multiply_hits"] += 1
            return self._scale(self._mul[key], w)
        self.stats["multiply_misses"] += 1
        aa = self._unit_children(a[0], level); bb = self._unit_children(b[0], level)
        parts = []
        for i, j in _QUADRANTS:
            x = self._multiply(aa[2*i], bb[j], level - 1)
            y = self._multiply(aa[2*i+1], bb[2+j], level - 1)
            parts.append(self._add(x, y, level - 1))
        result = self._make(level, parts); self._mul[key] = result
        return self._scale(result, w)

    @_locked
    def multiply(self, a, b):
        self._check(a, b)
        if a.shape[1] != b.shape[0]:
            raise ValidationError("DD shape/manager mismatch")
        self._begin()
        width = max(a.width, b.width)
        e = self._multiply(self._lift(a.edge, a.width, width), self._lift(b.edge, b.width, width), width)
        return self._wrap(width, e, a.shape[0], b.shape[1])

    @_locked
    def add(self, a, b):
        self._check(a, b)
        if a.shape != b.shape:
            raise ValidationError("DD shape/manager mismatch")
        self._begin()
        width = max(a.width, b.width)
        e = self._add(self._lift(a.edge, a.width, width), self._lift(b.edge, b.width, width), width)
        return self._wrap(width, e, *a.shape)

    # ------------------------------------------------------------ construction
    @_locked
    def identity(self, n):
        self._width(n); self._begin(); e = (0, self.unit)
        for level in range(1, n + 1):
            e = self._make(level, (e, ZERO, ZERO, e))
        return DDMatrix(self, n, e)

    @_locked
    def zero_state(self, n):
        """|0...0> as column zero of a square matrix (other columns zero)."""
        self._width(n); self._begin(); e = (0, self.unit)
        for level in range(1, n + 1):
            e = self._make(level, (e, ZERO, ZERO, ZERO))
        return DDMatrix(self, n, e)

    @_locked
    def uniform(self, n, value=1):
        """The square of side 2**n with every entry ``value``, built from one block per level without an array."""
        self._width(n); self._begin(); e = (0, self.unit)
        for level in range(1, n + 1):
            e = self._make(level, (e,)*4)
        return DDMatrix(self, n, self._scale(e, self._number(value)))

    @_locked
    def from_dense(self, matrix, *, max_entries=1 << 18):
        a = self._matrix(matrix)
        if a.ndim != 2 or a.shape[0] != a.shape[1] or not a.size or len(a) & (len(a) - 1) or a.size > max_entries:
            raise ValidationError("bounded power-of-two square matrix required")
        n = len(a).bit_length() - 1; self._width(n); self._begin()

        def build(x, level):
            if not level:
                return self._edge(0, x[0, 0])
            d = len(x) // 2
            return self._make(level, (build(x[:d, :d], level-1), build(x[:d, d:], level-1), build(x[d:, :d], level-1), build(x[d:, d:], level-1)))
        return DDMatrix(self, n, build(a, n))

    def _from_entries(self, shape, entries):
        """Any shape from (row, column, value) triples; the rest of the square of side 2**n is zero."""
        rows, cols = shape
        n = (max(rows, cols) - 1).bit_length(); self._width(n); self._begin()
        if len(entries) * max(1, n) > self.max_work:
            raise ResourceLimitExceeded("sparse conversion budget")

        def build(part, level):
            self._tick()
            if not part:
                return ZERO
            if not level:
                return self._edge(0, part[0][2])
            parts = [[], [], [], []]; s = level - 1
            for i, j, v in part:
                parts[2*((i >> s) & 1) + ((j >> s) & 1)].append((i, j, v))
            return self._make(level, [build(p, s) for p in parts])
        return self._wrap(n, build(entries, n), rows, cols)

    @_locked
    def from_sparse(self, matrix):
        if matrix.shape[0] != matrix.shape[1] or matrix.shape[0] & (matrix.shape[0] - 1):
            raise ValidationError("power-of-two square matrix required")
        return self._from_entries(matrix.shape, matrix.entries)

    @_locked
    def fold(self, matrix, *, max_entries=1 << 22):
        """A matrix of any two-dimensional shape: a nested list, an array, a SparseMatrix, or a handle of another manager."""
        if isinstance(matrix, DDMatrix):
            return self.adopt(matrix)
        if hasattr(matrix, "entries") and hasattr(matrix, "pattern"):
            return self._from_entries(matrix.shape, matrix.entries)
        a = np.asarray(matrix)
        if a.ndim != 2 or not a.size or a.size > max_entries:
            raise ValidationError("a matrix with two dimensions and a bounded number of entries is required")
        return self._from_entries(a.shape, [(int(i), int(j), a[i, j]) for i, j in zip(*np.nonzero(a))])

    @_locked
    def adopt(self, a):
        """A copy of a matrix of another manager. Exact and rounded numbers are not mixed."""
        if not isinstance(a, DDMatrix):
            raise ValidationError("expected a folded matrix")
        old = a.manager
        if old is self:
            return a
        if old.exact != self.exact:
            raise ValidationError("exact and rounded folded matrices cannot be combined; make both the same way")
        self._begin()
        memo = {}

        def copy(node):
            if node == 0:
                return (0, self.unit)
            if node not in memo:
                level, edges = old.nodes[node]
                memo[node] = self._make(level, [self._scale(copy(j), self._number(w)) if w else ZERO for j, w in edges])
            return memo[node]
        e = self._scale(copy(a.edge[0]), self._number(a.edge[1])) if a.edge[1] else ZERO
        return DDMatrix(self, a.width, e, a.logical)

    @_locked
    def kron(self, a, b):
        """The tensor product, factor by factor: every end of ``a`` continues with ``b``. Both must be full squares."""
        a, b = self.adopt(a), self.adopt(b)
        if a.logical or b.logical:
            raise ValidationError("the tensor product needs full squares with a side that is a power of two")
        n = a.width + b.width; self._width(n); self._begin()
        memo = {}

        def walk(node):
            if node == 0:
                return b.edge
            if node not in memo:
                level, edges = self.nodes[node]
                memo[node] = self._make(level + b.width, [self._scale(walk(j), w) if w else ZERO for j, w in edges])
            return memo[node]
        return DDMatrix(self, n, self._scale(walk(a.edge[0]), a.edge[1]) if a.edge[1] and b.edge[1] else ZERO)

    @_locked
    def embed(self, n, matrix, wires):
        """Embed local matrix; first listed wire is most significant local bit."""
        self._width(n); self._begin(); wires = tuple(wires); k = len(wires)
        if not 1 <= k <= 5 or len(set(wires)) != k or any(type(q) != int or not 0 <= q < n for q in wires):
            raise ValidationError("invalid local gate wires")
        a = self._matrix(matrix)
        if a.shape != (1 << k, 1 << k):
            raise ValidationError("invalid local matrix")
        local = {q: 1 << (k - 1 - i) for i, q in enumerate(wires)}; memo = {}

        def rec(level, r, c):
            if level == 0:
                return self._edge(0, a[r, c])
            key = (level, r, c)
            if key in memo:
                return memo[key]
            bit = local.get(level - 1, 0)
            if not bit:
                e = rec(level - 1, r, c); out = self._make(level, (e, ZERO, ZERO, e))
            else:
                out = self._make(level, [rec(level - 1, r + x*bit, c + y*bit) for x, y in _QUADRANTS])
            memo[key] = out
            return out
        return DDMatrix(self, n, rec(n, 0, 0))

    def _gate(self, instruction):
        from .quantum.simulator import instruction_matrix
        return instruction_matrix(instruction)

    def _phase(self, matrix, phase):
        return matrix.scale(np.exp(1j * phase))

    @_locked
    def circuit(self, circuit):
        """The matrix of a circuit of gates, qubit q at bit q of the index (as in the state vector simulator)."""
        if any(not i.is_gate and i.name != "barrier" or i.condition is not None for i in circuit) or not circuit.is_bound():
            raise ValidationError("a circuit of gates with numbers for all angles is needed")
        if len(circuit) > 100000:
            raise ResourceLimitExceeded("DD circuit operation budget")
        out = self.identity(circuit.n_qubits)
        for ins in circuit:
            if ins.name != "barrier":
                out = self.multiply(self.embed(circuit.n_qubits, self._gate(ins), ins.qubits), out)
        return self._phase(out, circuit.global_phase)

    # ------------------------------------------------------------ queries
    @_locked
    def entry(self, a, row, col):
        self._check(a)
        rows, cols = a.shape
        if type(row) != int or type(col) != int or not 0 <= row < rows or not 0 <= col < cols:
            raise ValidationError("DD index out of range")
        e = a.edge
        for q in reversed(range(a.width)):
            if not e[1]:
                break
            e = self._scale(self.nodes[e[0]][1][2*((row >> q) & 1) + ((col >> q) & 1)], e[1])
        return self._value(e[1])

    @_locked
    def block(self, a, row, col, bits):
        """The quadrant after ``bits`` steps: block (row, col) of a grid with 2**bits blocks on each side. Nothing is computed."""
        self._check(a)
        if type(bits) != int or not 0 <= bits <= a.width or type(row) != int or type(col) != int or not (0 <= row < 1 << bits and 0 <= col < 1 << bits):
            raise ValidationError("DD block out of range")
        e = a.edge
        for q in reversed(range(bits)):
            if not e[1]:
                break
            e = self._scale(self.nodes[e[0]][1][2*((row >> q) & 1) + ((col >> q) & 1)], e[1])
        size = 1 << (a.width - bits)
        rows, cols = min(size, a.shape[0] - row*size), min(size, a.shape[1] - col*size)
        if rows <= 0 or cols <= 0:
            raise ValidationError("DD block lies outside the matrix")
        return self._wrap(a.width - bits, e, rows, cols)

    def deferred(self, *factors):
        """The product of two to eight matrices, kept as a formula until entries or the whole result are asked for."""
        if not 2 <= len(factors) <= 8:
            raise ValidationError("give two to eight factors")
        for f in factors:
            self._check(f)
        if any(x.shape[1] != y.shape[0] for x, y in zip(factors, factors[1:])):
            raise ValidationError("DD shape/manager mismatch")
        return DeferredProduct(tuple(factors))

    @_locked
    def contract(self, factors, row, col):
        """One entry of a product: the bits of row and column are fixed level by level, the shared indices are summed."""
        first, last = factors[0], factors[-1]
        if type(row) != int or type(col) != int or not 0 <= row < first.shape[0] or not 0 <= col < last.shape[1]:
            raise ValidationError("DD index out of range")
        self._begin()
        width = max(f.width for f in factors)
        edges = [self._lift(f.edge, f.width, width) for f in factors]
        if any(not e[1] for e in edges):
            return self._value(ZERO[1])
        memo = {}

        def walk(level, nodes):
            if not level:
                return self.unit
            key = (level, nodes)
            if key in memo:
                return memo[key]
            r, c = (row >> (level - 1)) & 1, (col >> (level - 1)) & 1
            known = self._mul.get((level, *nodes)) if len(nodes) == 2 else None
            if known is not None:  # the product of this pair was computed before
                e = known
                for q in reversed(range(level)):
                    if not e[1]:
                        break
                    e = self._scale(self.nodes[e[0]][1][2*((row >> q) & 1) + ((col >> q) & 1)], e[1])
                memo[key] = e[1]
                return e[1]
            total = 0j
            for inner in product((0, 1), repeat=len(nodes) - 1):
                self._tick()
                path, weight, below = (r, *inner, c), self.unit, []
                for t, node in enumerate(nodes):
                    j, w = self.nodes[node][1][2*path[t] + path[t+1]]
                    if not w:
                        break
                    weight = weight * w
                    below.append(j)
                else:
                    value = walk(level - 1, tuple(below))
                    if value:
                        term = weight * value
                        total = term if not total else total + term
            memo[key] = total
            return total
        out = walk(width, tuple(e[0] for e in edges))
        for e in edges:
            out = e[1] * out if out else out
        return self._value(out)

    @_locked
    def count_nonzero(self, a):
        self._check(a)
        memo = {0: 1}

        def count(node):
            if node not in memo:
                memo[node] = sum(count(j) for j, w in self.nodes[node][1] if w)
            return memo[node]
        return count(a.edge[0]) if a.edge[1] else 0

    def reachable(self, a):
        self._check(a); seen = set(); todo = [a.edge[0]]
        while todo:
            i = todo.pop()
            if not i or i in seen:
                continue
            seen.add(i); todo.extend(x[0] for x in self.nodes[i][1])
        return len(seen)

    def to_dense(self, a, *, max_entries=1 << 18):
        self._check(a); rows, cols = a.shape
        if rows * cols > max_entries:
            raise ResourceLimitExceeded("DD expansion budget")
        return np.array([[self.entry(a, i, j) for j in range(cols)] for i in range(rows)], object if self.exact else complex)

    @_locked
    def compact(self, a):
        """Copy only reachable nodes into a fresh manager; old handles unaffected."""
        self._check(a); new = self._fresh()
        reachable = set(); todo = [a.edge[0]]
        while todo:
            i = todo.pop()
            if not i or i in reachable:
                continue
            reachable.add(i); todo.extend(x[0] for x in self.nodes[i][1])
        mapping = {0: 0}
        for i in sorted(reachable):
            level, edges = self.nodes[i]; edges = tuple((mapping[j], w) for j, w in edges)
            j = len(new.nodes); new.nodes.append((level, edges)); new.unique[new._key(level, edges)] = j; mapping[i] = j
        return DDMatrix(new, a.width, (mapping[a.edge[0]], a.edge[1]), a.logical)

    def sample_column(self, a, shots, *, seed=None):
        """Sample the normalized first column; never expand the state."""
        self._check(a)
        if self.exact or a.logical:
            raise ValidationError("sampling needs a rounded full square")
        if type(shots) != int or not 1 <= shots <= 100000 or shots * max(a.width, 1) > 10000000:
            raise ResourceLimitExceeded("DD sampling budget")
        # Nodes created in topological order. Compute column-zero mass for normalized nodes.
        mass = [1.]
        for node in self.nodes[1:]:
            _, es = node
            mass.append(sum(abs(es[j][1])**2 * mass[es[j][0]] for j in (0, 2)))
        total = abs(a.edge[1])**2 * mass[a.edge[0]]
        if not np.isfinite(total) or not np.isclose(total, 1, atol=1e-8):
            raise ValidationError("DD state column not normalized")
        rng = np.random.default_rng(seed); counts = {}
        for _ in range(shots):
            i = a.edge[0]; bits = []
            for _q in range(a.width):
                es = self.nodes[i][1]; m0 = abs(es[0][1])**2 * mass[es[0][0]]; m1 = abs(es[2][1])**2 * mass[es[2][0]]
                if not m0 + m1:
                    raise ValidationError("zero-probability path")
                b = int(rng.random() < m1 / (m0 + m1)); bits.append(str(b)); i = es[2*b][0]
            key = "".join(bits); counts[key] = counts.get(key, 0) + 1
        return counts


_EXACT_GATES = frozenset("I X Y Z H S Sdg T Tdg SX CNOT CY CZ SWAP Toffoli CCZ Fredkin".split())


class ExactDDManager(DDManager):
    """The same folding with exact numbers: fractions times powers of z = exp(2 pi i / order).

    Values that are already rounded decimals are refused, so that "exact" never means "exact copy of a rounding error".
    """
    exact = True

    def __init__(self, *, order=8, **limits):
        from .exactforms_a35 import Cyclo
        if order not in (8, 16, 32, 64):
            raise ValidationError("order must be 8, 16, 32 or 64")
        super().__init__(**limits)
        self.order, self._cyclo = order, Cyclo
        self.unit = Cyclo(order, [1])
        self._minus = Cyclo(order, [-1])
        half_root = Cyclo.sqrt(2).lift(8).lift(order) * Fraction(1, 2)
        self._alphabet = [Cyclo(order, [0])] + [Cyclo.root(8, k).lift(order) * f for k in range(8) for f in (self.unit, half_root, self.unit * Fraction(1, 2))]

    def _fresh(self):
        return type(self)(order=self.order, max_nodes=self.max_nodes, max_work=self.max_work, max_cached=self.max_cached)

    def _number(self, value):
        if isinstance(value, self._cyclo):
            if self.order % value.n:
                raise ValidationError(f"this number needs a root of unity of order {value.n}; the manager has order {self.order}")
            return value if value.n == self.order else value.lift(self.order)
        if isinstance(value, (int, np.integer, Fraction)):
            return self._cyclo(self.order, [value if isinstance(value, Fraction) else int(value)])
        w = complex(value)
        if not (isfinite(w.real) and isfinite(w.imag) and w.real.is_integer() and w.imag.is_integer()):
            raise ValidationError("a rounded decimal cannot be folded exactly; give it as a Fraction or a Cyclo, or fold without exact numbers")
        c = [0] * (self.order // 4 + 1)
        c[0], c[-1] = int(w.real), int(w.imag)
        return self._cyclo(self.order, c)

    def _matrix(self, matrix):
        a = np.asarray(matrix, dtype=object)
        return np.frompyfunc(self._number, 1, 1)(a) if a.size else a

    def _edge(self, i, w):
        if not isinstance(w, self._cyclo):
            if not w:
                return ZERO
            w = self._number(w)
        return (i, w) if any(w.c) else ZERO

    def _scale(self, e, w):
        if not e[1] or (not isinstance(w, self._cyclo) and not w):
            return ZERO
        return self._edge(e[0], e[1] * w)

    def _pivot(self, children):
        return next((j for j, (_, w) in enumerate(children) if w), None)

    def _ratio(self, w, pivot):
        if not w:
            return 0j
        if w.c == pivot.c:
            return self.unit
        if all(x == -y for x, y in zip(w.c, pivot.c)):
            return self._minus
        return w / pivot

    def _key(self, level, edges):
        return (level, tuple((i, w.c if w else None) for i, w in edges))

    def _value(self, w):
        return w if w else self._cyclo(self.order, [0])

    def _gate(self, instruction):
        from .quantum.simulator import instruction_matrix
        if instruction.name not in _EXACT_GATES:
            raise ValidationError(f"the gate {instruction.name!r} has no exact form here; exact folding takes Clifford+T gates")
        m = np.asarray(instruction_matrix(instruction))
        known = [(complex(v), v) for v in self._alphabet]
        out = np.empty(m.shape, object)
        for at, x in np.ndenumerate(m):
            value = next((v for f, v in known if abs(f - x) < 1e-12), None)
            if value is None:
                raise ValidationError(f"the gate {instruction.name!r} has an entry without an exact form")
            out[at] = value
        return out

    def _phase(self, matrix, phase):
        if phase:
            raise ValidationError("exact folding needs a circuit without a global phase")
        return matrix


def circuit_state(circuit,*,max_nodes=250000,max_work=2000000,compact_threshold=0.5,engine=None):
    from .quantum.simulator import instruction_matrix
    from .matrix_engine import DEFAULT_MATRIX_ENGINE
    if len(circuit)>100000:raise ResourceLimitExceeded("DD circuit operation budget")
    if not circuit.is_bound() or circuit.has_mid_circuit_measurement() or any(i.condition or i.name=="reset" for i in circuit):
        raise ValidationError("DD backend requires bound static circuit")
    if not 0<compact_threshold<1:raise ValidationError("invalid compaction threshold")
    engine=engine or DEFAULT_MATRIX_ENGINE
    from .planner_a31 import enter
    enter("diagram",circuit.n_qubits)
    mgr=DDManager(max_nodes=max_nodes,max_work=max_work);state=mgr.zero_state(circuit.n_qubits)
    for ins in circuit:
        if not ins.is_gate:continue
        if len(ins.qubits)>5 or (1<<(2*len(ins.qubits)))>engine.max_block_entries:raise ResourceLimitExceeded("DD local block too large")
        gate=mgr.embed(circuit.n_qubits,engine.block(instruction_matrix(ins)),ins.qubits)
        state=mgr.multiply(gate,state)
        if len(mgr.nodes)>max_nodes*compact_threshold:
            state=mgr.compact(state);mgr=state.manager
    return state.scale(np.exp(1j*circuit.global_phase))

def encode_dd(matrix,*,max_bytes=64<<20):
    """Portable exact-byte DD6 record: topologically ordered nodes, SHA-256, zlib. A padded matrix keeps its shape."""
    import struct,zlib,hashlib
    if matrix.manager.exact:raise ValidationError("exact folded matrices are not stored; store what they were built from")
    if matrix.logical:
        inner=encode_dd(DDMatrix(matrix.manager,matrix.width,matrix.edge),max_bytes=max_bytes)
        body=struct.pack(">II",*matrix.logical)+inner
        return b"SDDP"+hashlib.sha256(body).digest()+body
    matrix=matrix.manager.compact(matrix);m=matrix.manager;n=len(m.nodes)-1
    record=struct.Struct(">H"+"Idd"*4);head=struct.Struct(">4sHII dd")
    raw_size=record.size*n
    if raw_size+head.size+32>max_bytes:raise ResourceLimitExceeded("DD serialization budget")
    body=bytearray()
    for level,es in m.nodes[1:]:
        vals=[level]
        for i,w in es:vals.extend([i,w.real,w.imag])
        body+=record.pack(*vals)
    i,w=matrix.edge;raw=head.pack(b"SDD6",matrix.width,n,i,w.real,w.imag)+zlib.compress(body)
    if len(raw)+32>max_bytes:raise ResourceLimitExceeded("encoded DD budget")
    return hashlib.sha256(raw).digest()+raw

def decode_dd(data,*,max_bytes=64<<20,max_nodes=250000):
    import struct,zlib,hashlib
    if isinstance(data,bytes) and data[:4]==b"SDDP":
        body=data[36:]
        if len(data)<44 or len(data)>max_bytes or hashlib.sha256(body).digest()!=data[4:36] or body[8:12]==b"SDDP":raise ValidationError("DD checksum mismatch")
        rows,cols=struct.unpack(">II",body[:8]);full=decode_dd(body[8:],max_bytes=max_bytes,max_nodes=max_nodes)
        if not (1<=rows<=1<<full.width and 1<=cols<=1<<full.width) or not _inside(full,rows,cols):raise ValidationError("invalid DD shape")
        return full.manager._wrap(full.width,full.edge,rows,cols)
    record=struct.Struct(">H"+"Idd"*4);head=struct.Struct(">4sHII dd")
    if not isinstance(data,bytes) or len(data)>max_bytes or len(data)<32+head.size:raise ValidationError("invalid DD payload length")
    digest,raw=data[:32],data[32:]
    if hashlib.sha256(raw).digest()!=digest:raise ValidationError("DD checksum mismatch")
    magic,width,n,root,re,im=head.unpack(raw[:head.size])
    if magic!=b"SDD6" or not 0<=width<=500 or root>n or not isfinite(re) or not isfinite(im):raise ValidationError("invalid DD header")
    needed=n*record.size
    if n>max_nodes or needed>max_bytes:raise ResourceLimitExceeded("DD decoding budget")
    try:
        dec=zlib.decompressobj();body=dec.decompress(raw[head.size:],needed+1)
    except zlib.error as e:raise ValidationError("invalid DD compressed payload") from e
    if len(body)!=needed or not dec.eof or dec.unconsumed_tail or dec.unused_data:raise ValidationError("invalid DD body size")
    mgr=DDManager(max_nodes=max_nodes)
    for j,vals in enumerate(record.iter_unpack(body),1):
        level=vals[0]
        if not 1<=level<=width:raise ValidationError("invalid DD node level")
        es=[]
        for k in range(4):
            i,r,s=vals[1+3*k:4+3*k];w=complex(r,s)
            if not isfinite(r) or not isfinite(s) or i>=j or (not w and i!=0) or (w and ((level==1 and i!=0) or (level>1 and (i==0 or mgr.nodes[i][0]!=level-1)))):raise ValidationError("invalid DD child")
            es.append((i,w))
        if not any(w==1 for _,w in es) or any(abs(w)>1+1e-12 for _,w in es):raise ValidationError("non-normalized DD node")
        pair=(level,tuple(es))
        if pair in mgr.unique:raise ValidationError("duplicate DD node")
        mgr.nodes.append(pair);mgr.unique[pair]=j
    edge=mgr._edge(root,complex(re,im))
    if (not edge[1] and root) or (edge[1] and ((width==0 and root!=0) or (width>0 and (root==0 or mgr.nodes[root][0]!=width)))):raise ValidationError("invalid DD root")
    result=DDMatrix(mgr,width,edge)
    if result.node_count!=n:raise ValidationError("unreachable DD nodes")
    return result

def _inside(matrix, rows, cols):
    """True when everything outside the top left rows x cols is zero."""
    memo = {}

    def walk(node, level, r, c):
        if r >= 1 << level and c >= 1 << level:
            return True
        key = (node, r, c)
        if key not in memo:
            half, ok = 1 << (level - 1), True
            for q, (j, w) in enumerate(matrix.manager.nodes[node][1]):
                rr, cc = r - (q >> 1) * half, c - (q & 1) * half
                if w and (rr <= 0 or cc <= 0 or not walk(j, level - 1, min(rr, half), min(cc, half))):
                    ok = False
                    break
            memo[key] = ok
        return memo[key]
    return not matrix.edge[1] or walk(matrix.edge[0], matrix.width, rows, cols)
