"""Using results again: equal expressions, changes of inputs, precision of results, several programs, and when it pays.

    m = Matrices()
    a, b = m.leaf(x), m.leaf(y)
    (a @ b).H == b.H @ a.H                 # the same expression, calculated once

    g = Recipes(); g.set("h", h); g.rule("levels", ["h"], np.linalg.eigvalsh)
    g.get("levels"); g.set("h", h2)        # only what depends on h is calculated again
"""
from __future__ import annotations

import hashlib
import hmac
import io
import math
import os
import threading
import time
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .errors import ResourceLimitExceeded, ValidationError


# ------------------------------------------------------------------ expressions
def _digest(*parts: Any) -> str:
    h = hashlib.sha256()
    for p in parts:
        b = p if isinstance(p, bytes) else repr(p).encode()
        h.update(len(b).to_bytes(8, "little") + b)
    return h.hexdigest()


@dataclass(frozen=True, eq=False)
class Expr:
    """A number times a node of a :class:`Matrices` table. Two expressions that the rules make equal are equal objects of the table."""

    table: "Matrices"
    factor: complex
    node: str

    def __eq__(self, other: Any) -> bool:
        return isinstance(other, Expr) and self.table is other.table and self.node == other.node and self.factor == other.factor

    def __hash__(self) -> int:
        return hash((self.node, self.factor))

    @property
    def shape(self) -> tuple[int, int]:
        return self.table.nodes[self.node][1]

    def __matmul__(self, other: "Expr") -> "Expr":
        return self.table._product([self, other])

    def __add__(self, other: "Expr") -> "Expr":
        return self.table._sum([self, other])

    def __sub__(self, other: "Expr") -> "Expr":
        return self.table._sum([self, -1 * other])

    def __mul__(self, k: complex) -> "Expr":
        k = complex(k)
        if not np.isfinite(k):
            raise ValidationError("a finite factor is needed")
        f = self.factor * k
        return Expr(self.table, f, self.node) if f else self.table.zero(*self.shape)

    __rmul__ = __mul__

    @property
    def H(self) -> "Expr":
        return self.table._adjoint(self)

    def value(self) -> np.ndarray:
        return self.table.value(self)


class Matrices:
    """A table of matrix expressions in a normal form. Nodes are named by their content, so equal parts of all expressions exist once.

    Rules, all of them exact in matrix algebra: numbers move to the front; nested products and sums become one; identities and zeros vanish; equal
    terms of a sum are joined and sorted; an adjoint moves down to the matrices; products of fitting Kronecker products are taken factor by factor; and gates on
    different qubits are put in one fixed order. Rounding of the results may differ in the last digits from the order that was written.
    """

    def __init__(self, *, max_bytes: int = 1 << 28):
        self.nodes: dict[str, tuple] = {}  # name: (kind, shape, content)
        self.max_bytes, self.bytes = max_bytes, 0
        self._leaves: dict[str, np.ndarray] = {}
        self._values: dict[str, np.ndarray] = {}
        self.stats = {"operations": 0, "found": 0}

    def _node(self, kind: str, shape: tuple[int, int], content: Any) -> str:
        name = _digest(kind, shape, content)
        self.nodes.setdefault(name, (kind, shape, content))
        return name

    # -- parts
    def leaf(self, matrix: Any) -> Expr:
        a = np.ascontiguousarray(np.asarray(matrix), complex)
        if a.ndim != 2 or not np.isfinite(a).all():
            raise ValidationError("a finite matrix is needed")
        if not a.any():
            return self.zero(*a.shape)
        if a.shape[0] == a.shape[1] and np.array_equal(a, np.eye(len(a))):
            return self.identity(len(a))
        return Expr(self, 1 + 0j, self._node("leaf", a.shape, (self._keep(a), False)))

    def _keep(self, a: np.ndarray) -> str:
        a = a + 0.0  # one kind of zero
        key = _digest(a.shape, a.tobytes())
        if key not in self._leaves:
            a.setflags(write=False)
            self._leaves[key] = a
        return key

    def gate(self, matrix: Any, qubits: Sequence[int], n: int) -> Expr:
        """A matrix on some of n qubits; the first qubit is its most significant bit."""
        a, q = np.ascontiguousarray(np.asarray(matrix), complex), tuple(int(k) for k in qubits)
        if a.shape != (1 << len(q),) * 2 or len(set(q)) < len(q) or not q or min(q) < 0 or max(q) >= n or not np.isfinite(a).all() or n > 14:
            raise ValidationError("the matrix does not fit to the qubits (at most 14)")
        order = sorted(range(len(q)), key=lambda k: -q[k])  # one order of the qubits
        k = len(q)
        a = np.ascontiguousarray(a.reshape((2,) * 2 * k).transpose([*order, *(k + i for i in order)]).reshape(1 << k, 1 << k))
        if np.array_equal(a, np.eye(1 << k)):
            return self.identity(1 << n)
        return Expr(self, 1 + 0j, self._node("gate", (1 << n, 1 << n), (self._keep(a), False, tuple(q[i] for i in order))))

    def identity(self, n: int) -> Expr:
        return Expr(self, 1 + 0j, self._node("one", (n, n), None))

    def zero(self, rows: int, columns: int) -> Expr:
        return Expr(self, 1 + 0j, self._node("zero", (rows, columns), None))

    def kron(self, *factors: Expr) -> Expr:
        f, parts = 1 + 0j, []
        for e in factors:
            kind, shape, content = self.nodes[self._mine(e).node]
            f *= e.factor
            parts += content if kind == "kron" else [e.node]
        shape = (math.prod(self.nodes[p][1][0] for p in parts), math.prod(self.nodes[p][1][1] for p in parts))
        if any(self.nodes[p][0] == "zero" for p in parts):
            return self.zero(*shape)
        if len(parts) == 1:
            return Expr(self, f, parts[0])
        if all(self.nodes[p][0] == "one" for p in parts):
            return self.identity(shape[0]) * f
        return Expr(self, f, self._node("kron", shape, tuple(parts)))

    def _mine(self, e: Expr) -> Expr:
        if not isinstance(e, Expr) or e.table is not self:
            raise ValidationError("the expression belongs to another table")
        return e

    # -- rules
    def _product(self, factors: Sequence[Expr]) -> Expr:
        for a, b in zip(factors, factors[1:]):
            if self._mine(a).shape[1] != self._mine(b).shape[0]:
                raise ValidationError("the sizes do not fit")
        shape = (factors[0].shape[0], factors[-1].shape[1])
        f, parts = 1 + 0j, []
        for e in factors:
            kind, _, content = self.nodes[e.node]
            f *= e.factor
            if kind == "zero":
                return self.zero(*shape)
            parts += content if kind == "product" else [] if kind == "one" else [e.node]
        done: list[str] = []
        for p in parts:  # (A x B)(C x D) = AC x BD
            if done and self.nodes[p][0] == self.nodes[done[-1]][0] == "kron":
                a, b = self.nodes[done[-1]][2], self.nodes[p][2]
                if len(a) == len(b) and all(self.nodes[x][1][1] == self.nodes[y][1][0] for x, y in zip(a, b)):
                    e = self.kron(*(self._product([Expr(self, 1 + 0j, x), Expr(self, 1 + 0j, y)]) for x, y in zip(a, b)))
                    f *= e.factor
                    kind, _, content = self.nodes[e.node]
                    if kind == "zero":
                        return self.zero(*shape)
                    done.pop()
                    done += [] if kind == "one" else content if kind == "product" else [e.node]
                    continue
            done.append(p)
        done = self._sorted(done)
        if not done:
            return self.identity(shape[0]) * f
        return Expr(self, f, done[0]) if len(done) == 1 else Expr(self, f, self._node("product", shape, tuple(done)))

    def _sorted(self, parts: list[str]) -> list[str]:
        """Gates on different qubits commute: always take the gate with the smallest name among those that can come first."""
        out: list[str] = []
        k = 0
        while k < len(parts):
            end = k
            while end < len(parts) and self.nodes[parts[end]][0] == "gate":
                end += 1
            run, k0 = parts[k:end], end
            while run:
                blocked: set[int] = set()
                best = None
                for i, p in enumerate(run):
                    q = set(self.nodes[p][2][2])
                    if not q & blocked and (best is None or p < run[best]):
                        best = i
                    blocked |= q
                out.append(run.pop(best))
            if k0 < len(parts):
                out.append(parts[k0])
            k = k0 + 1
        return out

    def _sum(self, terms: Sequence[Expr]) -> Expr:
        shape = self._mine(terms[0]).shape
        total: dict[str, complex] = {}
        for e in terms:
            if self._mine(e).shape != shape:
                raise ValidationError("the sizes do not fit")
            kind, _, content = self.nodes[e.node]
            for p, c in content if kind == "sum" else [] if kind == "zero" else [(e.node, 1 + 0j)]:
                total[p] = total.get(p, 0j) + c * e.factor
        rows = sorted((p, c) for p, c in total.items() if c)
        if not rows:
            return self.zero(*shape)
        if len(rows) == 1:
            return Expr(self, rows[0][1], rows[0][0])
        f = rows[0][1]  # the first number moves to the front, if this does not change the others
        if all((c / f) * f == c for _, c in rows):
            return Expr(self, f, self._node("sum", shape, tuple((p, c / f) for p, c in rows)))
        return Expr(self, 1 + 0j, self._node("sum", shape, tuple(rows)))

    def _adjoint(self, e: Expr) -> Expr:
        kind, shape, content = self.nodes[self._mine(e).node]
        f, one = e.factor.conjugate(), lambda p: Expr(self, 1 + 0j, p)
        if kind == "one":
            return Expr(self, f, e.node)
        if kind == "zero":
            return self.zero(shape[1], shape[0])
        if kind == "product":
            return self._product([self._adjoint(one(p)) for p in reversed(content)]) * f
        if kind == "sum":
            return self._sum([self._adjoint(one(p)) * complex(c).conjugate() for p, c in content]) * f
        if kind == "kron":
            return self.kron(*(self._adjoint(one(p)) for p in content)) * f
        a = self._leaves[content[0]]
        same = a.shape[0] == a.shape[1] and np.array_equal(a, a.conj().T)
        return Expr(self, f, e.node if same else self._node(kind, (shape[1], shape[0]), (content[0], not content[1], *content[2:])))

    # -- values
    def value(self, e: Expr) -> np.ndarray:
        v = self._value(self._mine(e).node)
        return v if e.factor == 1 else e.factor * v

    def _value(self, name: str) -> np.ndarray:
        if name in self._values:
            self.stats["found"] += 1
            return self._values[name]
        kind, shape, content = self.nodes[name]
        if 16 * shape[0] * shape[1] > self.max_bytes:
            raise ResourceLimitExceeded("the result is larger than the limit")
        if kind in ("leaf", "gate"):
            a = self._leaves[content[0]]
            a = a.conj().T if content[1] else a
            if kind == "gate":
                a = self._times_gate(np.eye(shape[0], dtype=complex), a, content[2])
        elif kind == "one":
            a = np.eye(shape[0], dtype=complex)
        elif kind == "zero":
            a = np.zeros(shape, complex)
        elif kind == "kron":
            a = np.eye(1)
            for p in content:
                a = np.kron(a, self._value(p))
                self.stats["operations"] += 1
        elif kind == "sum":
            a = np.zeros(shape, complex)
            for p, c in content:
                a = a + c * self._value(p)
                self.stats["operations"] += 1
        else:  # from the right; a gate is applied to the rows without its large matrix
            a = self._value(content[-1])
            for p in reversed(content[:-1]):
                k, _, c = self.nodes[p]
                if k == "gate":
                    m = self._leaves[c[0]]
                    a = self._times_gate(a, m.conj().T if c[1] else m, c[2])
                else:
                    a = self._value(p) @ a
                self.stats["operations"] += 1
        a = np.ascontiguousarray(a)
        a.setflags(write=False)
        while self.bytes + a.nbytes > self.max_bytes and self._values:
            self.bytes -= self._values.pop(next(iter(self._values))).nbytes
        self._values[name] = a
        self.bytes += a.nbytes
        return a

    @staticmethod
    def _times_gate(a: np.ndarray, m: np.ndarray, qubits: tuple[int, ...]) -> np.ndarray:
        n, k = len(a).bit_length() - 1, len(qubits)
        axes = [n - 1 - q for q in qubits]
        t = np.tensordot(m.reshape((2,) * 2 * k), a.reshape((2,) * n + (-1,)), axes=(range(k, 2 * k), axes))
        return np.moveaxis(t, range(k), axes).reshape(a.shape)


# ------------------------------------------------------------------ what depends on what
class Recipes:
    """Values that are made from other values. A change is passed on only as far as results really change."""

    def __init__(self) -> None:
        self._inputs: dict[str, Any] = {}
        self._rules: dict[str, tuple[tuple[str, ...], Callable[..., Any]]] = {}
        self._made: dict[str, tuple[Any, str, tuple[str, ...]]] = {}  # value, digest, digests of its inputs
        self._lock = threading.RLock()
        self.runs: dict[str, int] = {}

    @staticmethod
    def _print(value: Any) -> str:
        if isinstance(value, np.ndarray):
            return _digest(value.dtype.str, value.shape, np.ascontiguousarray(value).tobytes())
        if isinstance(value, (list, tuple)):
            return _digest(type(value).__name__, *(Recipes._print(v) for v in value))
        if isinstance(value, dict):
            return _digest("dict", *(Recipes._print(x) for k in sorted(value, key=repr) for x in (k, value[k])))
        if isinstance(value, (int, float, complex, str, bytes, bool, type(None), np.generic)):
            return _digest(type(value).__name__, value)
        raise ValidationError(f"values of type {type(value).__name__} cannot be compared; use numbers, text, arrays, lists or dictionaries")

    def set(self, name: str, value: Any) -> None:
        with self._lock:
            if name in self._rules:
                raise ValidationError(f"{name} is made by a rule")
            if isinstance(value, np.ndarray):
                value = value.copy()
                value.setflags(write=False)
            self._inputs[name] = (value, self._print(value))

    def rule(self, name: str, needs: Sequence[str], function: Callable[..., Any]) -> None:
        with self._lock:
            if name in self._inputs:
                raise ValidationError(f"{name} is an input")
            old = self._rules.get(name)
            self._rules[name] = (tuple(needs), function)
            seen, stack = set(), list(needs)
            while stack:
                x = stack.pop()
                if x == name:
                    self._rules.pop(name)
                    if old:
                        self._rules[name] = old
                    raise ValidationError("a value cannot depend on itself")
                if x not in seen and x in self._rules:
                    seen.add(x)
                    stack += self._rules[x][0]
            self._made.pop(name, None)

    def get(self, name: str) -> Any:
        with self._lock:
            return self._get(name, {})[0]

    def _get(self, name, now):
        if name in now:
            return now[name]
        if name in self._inputs:
            return self._inputs[name]
        if name not in self._rules:
            raise ValidationError(f"nothing is known about {name}")
        needs, function = self._rules[name]
        parts = [self._get(x, now) for x in needs]
        seal = tuple(p[1] for p in parts)
        if name not in self._made or self._made[name][2] != seal:
            value = function(*(p[0] for p in parts))
            self.runs[name] = self.runs.get(name, 0) + 1
            if isinstance(value, np.ndarray):
                value = value.copy()
                value.setflags(write=False)
            self._made[name] = (value, self._print(value), seal)
        now[name] = self._made[name][:2]
        return now[name]

    def stale(self) -> set[str]:
        """Results that would be calculated again, as far as this is known without calculating."""
        with self._lock:
            out: set[str] = set()

            def check(x):
                if x in self._inputs or x not in self._rules:
                    return
                for y in self._rules[x][0]:
                    check(y)
                needs = self._rules[x][0]
                digest = lambda y: self._inputs[y][1] if y in self._inputs else self._made[y][1] if y in self._made else None
                if x not in self._made or any(y in out for y in needs) or self._made[x][2] != tuple(digest(y) for y in needs):
                    out.add(x)
            for x in self._rules:
                check(x)
            return out


# ------------------------------------------------------------------ exact and approximate
class ToleranceCache:
    """Results with their error. A result is given out only if it is at least as precise as asked; an exact request never gets an approximate one.

    ``make(tolerance)`` returns ``(value, error)``, with error 0 for exact results."""

    def __init__(self, *, max_entries: int = 1000):
        if max_entries < 1:
            raise ValidationError("room for at least one result is needed")
        self._items: dict[Hashable, tuple[Any, float]] = {}
        self.max_entries, self.stats = max_entries, {"hits": 0, "misses": 0, "too_rough": 0}

    def get(self, key: Hashable, make: Callable[[float], tuple[Any, float]], *, tolerance: float = 0.0) -> tuple[Any, float]:
        if not 0 <= tolerance < math.inf:
            raise ValidationError("the tolerance is a number from 0")
        kept = self._items.get(key)
        if kept is not None and kept[1] <= tolerance:
            self.stats["hits"] += 1
            self._items[key] = self._items.pop(key)
            return kept
        self.stats["too_rough" if kept is not None else "misses"] += 1
        value, error = make(tolerance)
        if not 0 <= error <= tolerance:
            raise ValidationError(f"the result has an error of {error}, more than the {tolerance} that was asked for")
        if isinstance(value, np.ndarray):
            value = value.copy()
            value.setflags(write=False)
        self._items.pop(key, None)
        self._items[key] = value, float(error)
        if len(self._items) > self.max_entries:
            self._items.pop(next(iter(self._items)))
        return self._items[key]


# ------------------------------------------------------------------ several programs
class SharedStore:
    """Arrays on disk for several programs at once. A name space with its own secret cannot find, read by name or replace the entries of another one.

    Every file has a seal made with the secret; a damaged or foreign file counts as missing. Files are written under another name and then renamed, so nobody sees half a file.
    The numbers themselves are not encrypted: who may read the folder can read them."""

    def __init__(self, folder: Any, *, secret: bytes, version: str = "1", max_bytes: int = 1 << 30):
        if not isinstance(secret, bytes) or len(secret) < 16 or max_bytes < 1:
            raise ValidationError("a secret of at least 16 bytes is needed")
        self.folder, self.max_bytes = Path(folder), max_bytes
        self.folder.mkdir(parents=True, exist_ok=True)
        self._secret, self._version = hashlib.sha256(b"sansqrit shared store" + secret).digest(), version
        self.stats = {"hits": 0, "misses": 0, "damaged": 0, "written": 0}

    def _path(self, key: str) -> tuple[Path, bytes]:
        name = hmac.new(self._secret, _digest(self._version, key).encode(), hashlib.sha256)
        return self.folder / f"{name.hexdigest()}.sqs", name.digest()

    def read(self, key: str) -> np.ndarray | None:
        path, name = self._path(key)
        try:
            data = path.read_bytes()
        except (FileNotFoundError, PermissionError):
            self.stats["misses"] += 1
            return None
        if len(data) < 33 or not hmac.compare_digest(data[:32], hmac.new(self._secret, name + data[32:], hashlib.sha256).digest()):
            self.stats["damaged"] += 1
            return None
        self.stats["hits"] += 1
        return np.load(io.BytesIO(data[32:]), allow_pickle=False)

    def write(self, key: str, value: Any) -> bool:
        """False if the array is larger than the whole store or another program is just using the file (it then has the same key)."""
        f = io.BytesIO()
        np.save(f, np.asarray(value), allow_pickle=False)
        path, name = self._path(key)
        data = hmac.new(self._secret, name + f.getvalue(), hashlib.sha256).digest() + f.getvalue()
        if len(data) > self.max_bytes:
            return False
        rough = self.folder / f"{path.stem}.{os.getpid()}.{threading.get_ident()}.tmp"
        rough.write_bytes(data)
        try:
            os.replace(rough, path)
        except PermissionError:
            rough.unlink(missing_ok=True)
            return False
        self.stats["written"] += 1
        self._trim(path)
        return True

    def get(self, key: str, make: Callable[[], Any]) -> np.ndarray:
        found = self.read(key)
        if found is None:
            found = np.asarray(make())
            self.write(key, found)
        return found

    def _trim(self, new: Path) -> None:
        files = []
        for p in self.folder.glob("*.sqs"):
            try:
                s = p.stat()
                files.append((s.st_mtime, s.st_size, p))
            except FileNotFoundError:
                continue
        total = sum(f[1] for f in files)
        for _, size, p in sorted(files, key=lambda f: f[0]):
            if total <= self.max_bytes:
                break
            if p != new:
                try:
                    p.unlink()
                    total -= size
                except (PermissionError, FileNotFoundError):
                    continue


# ------------------------------------------------------------------ when it pays
def break_even(direct: float, lookup: float, store: float = 0.0, build: float = 0.0) -> float:
    """After how many uses is keeping a result cheaper than calculating it every time? Infinity if a look into the cache is not faster.

    Every use costs ``direct`` without a cache. With it every use costs ``lookup``, the first one also ``direct`` and ``store``, and ``build`` is spent once before."""
    if min(direct, lookup, store, build) < 0:
        raise ValidationError("times are not negative")
    gain = direct - lookup
    return math.inf if gain <= 0 else max(1, math.ceil((direct + store + build) / gain * (1 - 1e-12)))


class BreakEven:
    """Learns from a few products of matrices how long products, keys and copies take here, and predicts for other sizes after how many uses a kept product pays."""

    def __init__(self) -> None:
        self.parts: dict[str, Any] = {}

    @staticmethod
    def _task(n: int, seed: int = 0):
        rng = np.random.default_rng(seed)
        return rng.normal(size=(n, n)), rng.normal(size=(n, n))

    @staticmethod
    def _measure(n: int) -> dict[str, float]:
        a, b = BreakEven._task(n)
        kept: dict[str, np.ndarray] = {}
        key = lambda: _digest(a.tobytes(), b.tobytes())
        c = a @ b
        kept[key()] = c

        def clock(f):
            best = math.inf
            for _ in range(5):
                t = time.perf_counter()
                f()
                best = min(best, time.perf_counter() - t)
            return max(best, 1e-8)
        return {"direct": clock(lambda: a @ b), "lookup": clock(lambda: kept[key()]), "store": clock(lambda: kept.__setitem__("x", c.copy()))}

    def fit(self, sizes: Sequence[int] = (16, 32, 48, 64, 96, 128, 192, 256, 384)) -> "BreakEven":
        from .forecast_a35 import Forecast
        rows = [self._measure(n) for n in sizes]
        for part, features in (("direct", lambda n: [1.0, n * n, n**3]), ("lookup", lambda n: [1.0, n * n]), ("store", lambda n: [1.0, n * n])):
            self.parts[part] = Forecast(features, lambda n: 0.0).fit(list(sizes), [r[part] for r in rows])
        return self

    def predict(self, n: int) -> dict[str, float]:
        if not self.parts:
            raise ValidationError("call fit first")
        t = {k: f.predict(n).value for k, f in self.parts.items()}
        return t | {"uses": break_even(**t)}

    def check(self, sizes: Sequence[int]) -> list[dict[str, float]]:
        """Prediction and measurement for sizes that were not used for the model. A margin is the time of a product divided by the time of a look into the cache; below 1 it never pays."""
        out = []
        for n in sizes:
            p, m = self.predict(n), self._measure(n)
            out.append({"size": n, "predicted_uses": p["uses"], "measured_uses": break_even(**m), "predicted_margin": p["direct"] / p["lookup"], "measured_margin": m["direct"] / m["lookup"], "direct_factor": math.exp(abs(math.log(p["direct"] / m["direct"]))), "lookup_factor": math.exp(abs(math.log(p["lookup"] / m["lookup"])))})
        return out


# ------------------------------------------------------------------ mean values of a train
class LocalMeans:
    """Mean values of many local observables of a matrix product state without writing the state out.

    The parts left and right of an observable are calculated once. After that an observable on neighbouring qubits costs the same for 10 and for 1000 qubits."""

    def __init__(self, train: Any):
        from .structures_a29 import Train
        if not isinstance(train, Train) or train.is_matrix:
            raise ValidationError("a state in the form of a train is needed")
        self.train, self.n = train, train.n_qubits
        self._left: list[np.ndarray] = [np.ones((1, 1), complex)]
        self._right: list[np.ndarray] = [np.ones((1, 1), complex)]
        self.steps = 0

    def _through(self, e: np.ndarray, core: np.ndarray, m: np.ndarray | None = None) -> np.ndarray:
        self.steps += 1
        t = np.tensordot(e, core, axes=(1, 0))
        if m is not None:
            t = np.einsum("xy,ayb->axb", m, t)
        return np.tensordot(core.conj(), t, axes=((0, 1), (0, 1)))

    def _l(self, k: int) -> np.ndarray:
        while len(self._left) <= k:
            j = len(self._left) - 1
            self._left.append(self._through(self._left[j], self.train.cores[j]))
        return self._left[k]

    def _r(self, k: int) -> np.ndarray:
        """Everything from tensor k on."""
        while len(self._right) <= self.n - k:
            j = self.n - len(self._right)
            self.steps += 1
            c = self.train.cores[j]
            self._right.append(np.tensordot(np.tensordot(c, self._right[-1], axes=(2, 1)), c.conj(), axes=((1, 2), (1, 2))).T)
        return self._right[self.n - k]

    def mean(self, operators: Mapping[int, Any]) -> complex:
        """Of a product of 2 x 2 matrices or letters X, Y, Z on some qubits, divided by the squared length of the state."""
        from .structures_a29 import _PAULI
        ops = {}
        for q, m in operators.items():
            m = _PAULI[m] if isinstance(m, str) and m in _PAULI else np.asarray(m, complex) if not isinstance(m, str) else None
            if m is None or m.shape != (2, 2) or not 0 <= q < self.n:
                raise ValidationError("a qubit and a 2 x 2 matrix or X, Y, Z are needed")
            ops[self.n - 1 - q] = m
        norm = self._r(0)[0, 0].real
        if not ops:
            return 1 + 0j
        lo, hi = min(ops), max(ops)
        e = self._l(lo)
        for k in range(lo, hi + 1):
            e = self._through(e, self.train.cores[k], ops.get(k))
        return complex(np.sum(e * self._r(hi + 1)) / norm)

    @property
    def bytes(self) -> int:
        return sum(e.nbytes for e in (*self._left, *self._right))


# ------------------------------------------------------------------ all of them, measured
def reuse_study(folder: Any, *, size: int = 200, repeats: int = 3, seed: int = 0) -> dict[str, dict[str, Any]]:
    """Each way of using results again on one stated workload: without it, with it empty (cold) and filled (warm). Results are compared with those without it.

    ``pays_after`` counts how often the workload must run until the cold run is paid back; infinity if a warm run is not faster."""
    from .quantum.circuit_ir import CircuitIR
    from .structures_a29 import Train
    if not 16 <= size <= 2000 or repeats < 1:
        raise ValidationError("a size from 16 to 2000 and at least one repetition are needed")
    rng = np.random.default_rng(seed)
    a, b, c = (rng.normal(size=(size, size)) for _ in range(3))
    h = (a + a.T) / math.sqrt(size)
    out: dict[str, dict[str, Any]] = {}

    def row(name: str, workload: str, plain: Callable[[], Any], new: Callable[[], Any], use: Callable[[Any], Any]) -> None:
        direct = cold = warm = math.inf
        for _ in range(repeats):
            t = time.perf_counter()
            want = plain()
            direct = min(direct, time.perf_counter() - t)
            state = new()
            t = time.perf_counter()
            first = use(state)
            cold = min(cold, time.perf_counter() - t)
            t = time.perf_counter()
            second = use(state)
            warm = min(warm, time.perf_counter() - t)
        gap = lambda got: max(float(np.abs(np.asarray(x) - np.asarray(y)).max() / (np.abs(np.asarray(y)).max() or 1.0)) for x, y in zip(got, want))
        gain = direct - warm
        out[name] = {"workload": workload, "direct_seconds": direct, "cold_seconds": cold, "warm_seconds": warm, "largest_difference": max(gap(first), gap(second)), "pays_after": math.inf if gain <= 0 else max(1, math.ceil((cold - warm) / gain))}

    def expressions(t):
        x, y, z = t.leaf(a), t.leaf(b), t.leaf(c)
        return [((x @ y) @ z).value(), (x @ (y @ z)).value(), (z.H @ y.H @ x.H).H.value(), (z + x @ y).value()]
    row("expressions", f"four expressions with common parts, {size} x {size}", lambda: [(a @ b) @ c, a @ (b @ c), (c.T @ b.T @ a.T).T, c + a @ b], Matrices, expressions)

    heat = lambda e, t: np.exp(-(e - e[0]) / t) / np.exp(-(e - e[0]) / t).sum()
    temperatures = (0.5, 1.0, 2.0)

    def recipes():
        g = Recipes()
        g.set("h", h)
        g.set("t", 0.1)
        g.rule("levels", ["h"], np.linalg.eigvalsh)
        g.rule("weights", ["levels", "t"], heat)
        return g

    def change(g):
        got = []
        for t in temperatures:
            g.set("t", t)
            got.append(g.get("weights"))
        return got
    row("dependencies", f"three temperatures for the same {size} x {size} matrix", lambda: [heat(np.linalg.eigvalsh(h), t) for t in temperatures], recipes, change)

    x, norm = rng.normal(size=size), float(np.linalg.norm(h, 2))
    x /= np.linalg.norm(x)

    def series(tolerance):
        """exp(h) x by its power series; the rest is below the next term times exp(norm)."""
        term, total, bound, k = x, x.copy(), math.exp(norm), 0
        while bound > tolerance:
            k += 1
            term = h @ term / k
            total += term
            bound *= norm / (k + 1) if k else 1.0
        return total, bound
    asked = (1e-9, 1e-3, 1e-6)
    row("tolerances", "exp(h) x with errors up to 1e-9, 1e-3 and 1e-6", lambda: [series(t)[0] for t in asked], ToleranceCache, lambda s: [s.get("x", series, tolerance=t)[0] for t in asked])

    count = iter(range(10**6))
    key = _digest(h.tobytes())
    row("shared store", f"eigenvectors of a {size} x {size} matrix, kept in a file", lambda: [np.abs(np.linalg.eigh(h)[1])], lambda: SharedStore(Path(folder) / f"study{next(count)}", secret=os.urandom(32)), lambda s: [np.abs(s.get(key, lambda: np.linalg.eigh(h)[1]))])

    n = 60
    circuit = CircuitIR(n)
    for _ in range(3):
        for q in range(n):
            circuit.append("Ry", [q], [float(rng.uniform(0, 6))])
        for q in range(n - 1):
            circuit.cx(q, q + 1)
    train = Train.from_circuit(circuit)
    pairs = [{q: "Z", q + 1: "Z"} for q in range(n - 1)]
    row("parts of a train", f"Z Z of all neighbours among {n} qubits", lambda: [LocalMeans(train).mean(p) for p in pairs], lambda: LocalMeans(train), lambda m: [m.mean(p) for p in pairs])
    return out


__all__ = ["Expr", "Matrices", "Recipes", "ToleranceCache", "SharedStore", "break_even", "BreakEven", "LocalMeans", "reuse_study"]
