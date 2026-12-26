"""Anyons: fusion rules, the F and R tables with their checks, braids as gates, and knots as a test.

    fib = fibonacci()                        # tau x tau = 1 + tau
    fib.check()                              # pentagon, hexagon, unitarity: largest violation
    b = Braids(fib, ["tau"] * 3, "tau")      # one qubit in three anyons
    find_braid(b, target, length=10)         # best braid for a gate, by trying all

Everything here is the exact algebra of ideal anyons with the numbers in double precision. No material, no temperature and no loss is described.
"""
from __future__ import annotations

import cmath
import math
from collections.abc import Callable, Mapping, Sequence
from functools import cached_property, lru_cache
from itertools import product
from typing import Any

import numpy as np

from .errors import ResourceLimitExceeded, ValidationError


class AnyonModel:
    """Kinds of anyons, how they fuse, and the numbers of the F and R moves. Every pair fuses into each kind at most once.

    F(a, b, c, d) goes from trees ((a b)e c)d to trees (a(b c)f)d and is a table [e, f] over ``left`` and ``right``; R(a, b, c) is the phase of exchanging
    a and b that fuse to c, counter-clockwise."""

    def __init__(self, name: str, kinds: Sequence[str], fuse: Callable[[str, str], Sequence[str]], f: Callable[..., complex], r: Callable[[str, str, str], complex], *, note: str = ""):
        self.name, self.kinds, self.note = name, tuple(kinds), note
        self._fuse = {(a, b): tuple(c for c in self.kinds if c in fuse(a, b)) for a in self.kinds for b in self.kinds}
        self._f, self._r = f, r
        one = self.kinds[0]
        for a in self.kinds:
            if self.fuse(one, a) != (a,) or self.fuse(a, one) != (a,) or sum(one in self.fuse(a, b) for b in self.kinds) != 1:
                raise ValidationError("the first kind must be the vacuum and every kind needs one partner")

    def fuse(self, a: str, b: str) -> tuple[str, ...]:
        try:
            return self._fuse[a, b]
        except KeyError:
            raise ValidationError(f"{self.name} has the kinds {', '.join(self.kinds)}") from None

    def partner(self, a: str) -> str:
        return next(b for b in self.kinds if self.kinds[0] in self.fuse(a, b))

    def left(self, a, b, c, d) -> list[str]:
        return [e for e in self.fuse(a, b) if d in self.fuse(e, c)]

    def right(self, a, b, c, d) -> list[str]:
        return [f for f in self.fuse(b, c) if d in self.fuse(a, f)]

    def f(self, a, b, c, d) -> np.ndarray:
        key = a, b, c, d
        table = self.__dict__.setdefault("_tables", {})
        if key not in table:
            table[key] = np.array([[self._f(a, b, c, d, e, f) for f in self.right(*key)] for e in self.left(*key)], complex).reshape(len(self.left(*key)), len(self.right(*key)))
        return table[key]

    def r(self, a, b, c) -> complex:
        if c not in self.fuse(a, b):
            raise ValidationError(f"{a} and {b} do not fuse to {c}")
        return complex(self._r(a, b, c))

    @cached_property
    def dimensions(self) -> dict[str, float]:
        """Quantum dimensions: the largest eigenvalues of the fusion tables."""
        return {a: float(max(abs(np.linalg.eigvals(np.array([[float(c in self.fuse(a, b)) for c in self.kinds] for b in self.kinds]))))) for a in self.kinds}

    def twist(self, a: str) -> complex:
        """Phase of turning one anyon once around itself."""
        d = self.dimensions
        return sum(d[c] / d[a] * self.r(a, a, c) for c in self.fuse(a, a))

    def monodromy(self, a: str, b: str, c: str) -> complex:
        """Phase of carrying a once around b, if both fuse to c."""
        return self.r(a, b, c) * self.r(b, a, c)

    def count(self, kinds: Sequence[str], total: str) -> int:
        """Number of ways to fuse a row of anyons to ``total``: the dimension of the space."""
        ways = {self.kinds[0]: 1}
        for k in kinds:
            new: dict[str, int] = {}
            for a, n in ways.items():
                for c in self.fuse(a, k):
                    new[c] = new.get(c, 0) + n
            ways = new
        return ways.get(total, 0)

    def check(self) -> dict[str, float]:
        """Largest violation of: associative fusion (number of cases), unitary F, the pentagon and both hexagon equations."""
        ks, fuse = self.kinds, self.fuse
        if len(ks) > 12:
            raise ResourceLimitExceeded("the check runs over all six-tuples; up to 12 kinds")
        broken = sum(len(self.left(*k)) != len(self.right(*k)) for k in product(ks, repeat=4))
        if broken:
            return {"associative": broken, "unitary": math.nan, "pentagon": math.nan, "hexagon": math.nan}
        unit = pent = hexa = 0.0

        def F(a, b, c, d, e, f):
            i, j = self.left(a, b, c, d), self.right(a, b, c, d)
            return self.f(a, b, c, d)[i.index(e), j.index(f)] if e in i and f in j else 0.0
        for k in product(ks, repeat=4):
            m = self.f(*k)
            if m.size:
                unit = max(unit, float(abs(m @ m.conj().T - np.eye(len(m))).max()))
        for a, b, c, d in product(ks, repeat=4):
            for f in fuse(a, b):
                for g in fuse(f, c):
                    for e in fuse(g, d):
                        for m in fuse(c, d):
                            for h in fuse(b, m):
                                if e not in fuse(f, m) or e not in fuse(a, h):
                                    continue
                                way1 = F(f, c, d, e, g, m) * F(a, b, m, e, f, h)
                                way2 = sum(F(a, b, c, g, f, x) * F(a, x, d, e, g, h) * F(b, c, d, h, x, m) for x in fuse(b, c))
                                pent = max(pent, abs(way1 - way2))
        for a, b, c, d in product(ks, repeat=4):
            for e in self.left(a, b, c, d):
                for R in (self.r, lambda x, y, z: self.r(y, x, z).conjugate()):  # a passes b and then c, or both together; in both directions
                    for h in self.left(b, c, a, d):
                        way1 = R(a, b, e) * sum(F(b, a, c, d, e, y) * R(a, c, y) * np.conj(F(b, c, a, d, h, y)) for y in self.right(b, a, c, d))
                        hexa = max(hexa, abs(way1 - F(a, b, c, d, e, h) * R(a, h, d)))
        return {"associative": 0, "unitary": unit, "pentagon": float(pent), "hexagon": float(hexa)}

    def table(self) -> str:
        return "\n".join(f"{a} x {b} = {' + '.join(self.fuse(a, b))}" for i, a in enumerate(self.kinds) for b in self.kinds[i:] if i)


def fibonacci() -> AnyonModel:
    g, s = (math.sqrt(5) - 1) / 2, math.sqrt((math.sqrt(5) - 1) / 2)

    def f(a, b, c, d, e, x):
        if (a, b, c, d) == ("tau",) * 4:
            return {("1", "1"): g, ("1", "tau"): s, ("tau", "1"): s, ("tau", "tau"): -g}[e, x]
        return 1.0
    r = lambda a, b, c: 1.0 if "1" in (a, b) else cmath.exp(-4j * math.pi / 5) if c == "1" else cmath.exp(3j * math.pi / 5)
    return AnyonModel("Fibonacci", ("1", "tau"), lambda a, b: [b] if a == "1" else [a] if b == "1" else ["1", "tau"], f, r, note="Braids come as close as wanted to every gate.")


def ising() -> AnyonModel:
    def fuse(a, b):
        if a == "1" or b == "1":
            return [b if a == "1" else a]
        if a == b:
            return ["1", "psi"] if a == "sigma" else ["1"]
        return ["sigma"]

    def f(a, b, c, d, e, x):
        if (a, b, c, d) == ("sigma",) * 4:
            return (-1 if e == x == "psi" else 1) / math.sqrt(2)
        return -1.0 if (a, b, c, d) in (("psi", "sigma", "psi", "sigma"), ("sigma", "psi", "sigma", "psi")) else 1.0

    def r(a, b, c):
        if "1" in (a, b):
            return 1.0
        if a == b == "sigma":
            return cmath.exp(-1j * math.pi / 8) * (1 if c == "1" else 1j)
        return -1.0 if a == b else -1j
    return AnyonModel("Ising", ("1", "sigma", "psi"), fuse, f, r, note="Braids give Clifford gates only; a T gate needs something else.")


def toric() -> AnyonModel:
    """The excitations of the surface code: e (a broken X check), m (a broken Z check), and both together."""
    bits = {"1": (0, 0), "e": (1, 0), "m": (0, 1), "em": (1, 1)}
    name = {v: k for k, v in bits.items()}
    return AnyonModel("toric code", tuple(bits), lambda a, b: [name[bits[a][0] ^ bits[b][0], bits[a][1] ^ bits[b][1]]], lambda *_: 1.0, lambda a, b, c: (-1.0) ** (bits[a][0] * bits[b][1]), note="Exchanges give signs only, so nothing is computed by braids.")


def su2_level(k: int) -> AnyonModel:
    """SU(2) at level k: spins 0, 1/2, ... k/2, written as twice the spin. The level cuts the spins off; k=2 and k=3 contain Ising- and Fibonacci-like anyons."""
    if type(k) is not int or not 1 <= k <= 10:
        raise ResourceLimitExceeded("levels 1 to 10")
    q = lambda n: math.sin(math.pi * n / (k + 2)) / math.sin(math.pi / (k + 2))
    fact = lru_cache(None)(lambda n: 1.0 if n <= 0 else q(n) * fact(n - 1))
    fuse = lambda a, b: [str(c) for c in range(abs(int(a) - int(b)), min(int(a) + int(b), 2 * k - int(a) - int(b)) + 1, 2)]
    delta = lambda a, b, c: math.sqrt(fact((a + b - c) // 2) * fact((a - b + c) // 2) * fact((b + c - a) // 2) / fact((a + b + c) // 2 + 1))

    def f(a, b, c, d, e, x):
        a, b, c, d, e, x = map(int, (a, b, c, d, e, x))
        low = max(a + b + e, e + c + d, b + c + x, a + x + d) // 2
        high = min(a + b + c + d, a + e + c + x, b + e + d + x) // 2
        total = sum((-1) ** z * fact(z + 1) / (fact(z - (a + b + e) // 2) * fact(z - (e + c + d) // 2) * fact(z - (b + c + x) // 2) * fact(z - (a + x + d) // 2)
                    * fact((a + b + c + d) // 2 - z) * fact((a + e + c + x) // 2 - z) * fact((b + e + d + x) // 2 - z)) for z in range(low, high + 1))
        return (-1) ** ((a + b + c + d) // 2) * math.sqrt(q(e + 1) * q(x + 1)) * delta(a, b, e) * delta(e, c, d) * delta(b, c, x) * delta(a, x, d) * total

    def r(a, b, c):
        a, b, c = int(a), int(b), int(c)
        return (-1) ** ((a + b - c) // 2) * cmath.exp(2j * math.pi / (k + 2) * (c * (c + 2) - a * (a + 2) - b * (b + 2)) / 8)
    return AnyonModel(f"SU(2) level {k}", tuple(str(a) for a in range(k + 1)), fuse, f, r, note=f"Spins above {k}/2 do not exist at this level.")


# ------------------------------------------------------------------ braids
class Braids:
    """The gates that exchanging neighbours makes on the space of a row of anyons with a fixed total. Basis: the kinds after fusing from left to right."""

    def __init__(self, model: AnyonModel, anyons: Sequence[str], total: str, *, max_dimension: int = 512):
        self.model, self.anyons, self.total = model, tuple(anyons), total
        if len(set(self.anyons)) != 1 or len(self.anyons) < 2:
            raise ValidationError("two or more anyons of one kind")
        size = model.count(self.anyons, total)
        if not 1 <= size <= max_dimension:
            raise ResourceLimitExceeded(f"the space has dimension {size}; allowed are 1 to {max_dimension}")
        a, paths = self.anyons[0], [(self.anyons[0],)]
        for _ in self.anyons[1:]:
            paths = [(*p, c) for p in paths for c in model.fuse(p[-1], a)]
        self.basis = sorted(p for p in paths if p[-1] == total)
        self.dimension = len(self.basis)
        index = {p: k for k, p in enumerate(self.basis)}
        self.generators = []
        for i in range(len(self.anyons) - 1):  # exchange anyons i and i+1
            m = np.zeros((size, size), complex)
            for p, col in index.items():
                if i == 0:
                    m[col, col] = model.r(a, a, p[1])
                    continue
                before, after = p[i - 1], p[i + 1]
                f, left, right = model.f(before, a, a, after), model.left(before, a, a, after), model.right(before, a, a, after)
                move = f.conj() @ np.diag([model.r(a, a, x) for x in right]) @ f.T
                for e in left:
                    m[index[(*p[:i], e, *p[i + 1:])], col] = move[left.index(e), left.index(p[i])]
            self.generators.append(m)

    def matrix(self, braid: Sequence[int]) -> np.ndarray:
        """1 exchanges the first two anyons, 2 the next two, ...; negative numbers go the other way. The first number happens first."""
        m = np.eye(self.dimension, dtype=complex)
        for s in braid:
            if not 1 <= abs(s) < len(self.anyons):
                raise ValidationError(f"exchanges are numbered 1 to {len(self.anyons) - 1}")
            g = self.generators[abs(s) - 1]
            m = (g if s > 0 else g.conj().T) @ m
        return m

    def check(self) -> float:
        """Largest violation of unitarity and of the braid relations."""
        g, d = self.generators, [0.0]
        d += [abs(x @ x.conj().T - np.eye(self.dimension)).max() for x in g]
        d += [abs(g[i] @ g[i + 1] @ g[i] - g[i + 1] @ g[i] @ g[i + 1]).max() for i in range(len(g) - 1)]
        d += [abs(g[i] @ g[j] - g[j] @ g[i]).max() for i in range(len(g)) for j in range(i + 2, len(g))]
        return float(max(d))


def gate_distance(a: np.ndarray, b: np.ndarray) -> float:
    """0 for equal gates up to a phase: sqrt(1 - |tr(a* b)|/n)."""
    return math.sqrt(max(0.0, 1 - abs(np.vdot(a, b)) / len(a)))


def find_braid(braids: Braids, target: np.ndarray, *, length: int = 10) -> dict[str, Any]:
    """The best braid with up to ``length`` exchanges, by trying all of them in two halves. Work grows as 3^length for three anyons."""
    target, k = np.asarray(target, complex), len(braids.anyons) - 1
    if target.shape != (braids.dimension,) * 2 or not np.allclose(target @ target.conj().T, np.eye(braids.dimension)):
        raise ValidationError(f"a unitary table of size {braids.dimension} is needed")
    half = (length + 1) // 2
    if length < 1 or (2 * k) * (2 * k - 1) ** max(half - 1, 0) > 200_000:
        raise ResourceLimitExceeded("too many braids")
    layers = [[()]]
    for _ in range(half):
        layers.append([(*b, s) for b in layers[-1] for s in (*range(1, k + 1), *range(-k, 0)) if not b or b[-1] != -s])
    words, tables, seen = [], [], set()
    for layer in layers:
        for b in layer:
            m = braids.matrix(b)
            pivot = m.flat[int(np.argmax(abs(m.ravel()) > 0.3))]
            key = np.round(m * abs(pivot) / pivot, 7) + 0.0
            if key.tobytes() not in seen:
                seen.add(key.tobytes())
                words.append(b)
                tables.append(m)
    t, n = np.array(tables), braids.dimension
    sizes = np.array([len(w) for w in words])
    # tr(target* second first): compare first with target second*
    first, rest = t.reshape(len(t), -1), np.einsum("kji,jl->kil", t.conj(), target).reshape(len(t), -1)
    best = (2.0, 0, 0, 0)
    for k0 in range(0, len(t), 2000):
        overlap = abs(first.conj() @ rest[k0:k0 + 2000].T) / n
        overlap[sizes[:, None] + sizes[None, k0:k0 + 2000] > length] = -1
        i, j = np.unravel_index(int(np.argmax(overlap)), overlap.shape)
        d = math.sqrt(max(0.0, 1 - overlap[i, j]))
        best = min(best, (d, int(sizes[i] + sizes[k0 + j]), int(i), int(k0 + j)))
    braid = [*words[best[2]], *words[best[3]]]
    return {"braid": braid, "distance": gate_distance(target, braids.matrix(braid)), "exchanges": len(braid), "different_gates": len(t)}


def braid_group_size(braids: Braids, *, limit: int = 5000) -> int | None:
    """How many different gates (up to a phase) braids can make; None if there are more than ``limit``. A finite number means: not universal."""
    def key(m):
        pivot = m.flat[int(np.argmax(abs(m.ravel()) > 1e-6))]
        return (np.round(m * abs(pivot) / pivot, 6) + 0.0).tobytes()
    start = np.eye(braids.dimension, dtype=complex)
    seen, border = {key(start)}, [start]
    while border:
        new = []
        for m in border:
            for g in braids.generators:
                x = g @ m
                if key(x) not in seen:
                    seen.add(key(x))
                    new.append(x)
        if len(seen) > limit:
            return None
        border = new
    return len(seen)


# ------------------------------------------------------------------ knots
def bracket(braid: Sequence[int], strands: int, a: complex) -> complex:
    """Kauffman bracket of the closed braid, by summing over all 2^n ways to open the crossings. This is the classical reference."""
    if len(braid) > 18 or strands > 12:
        raise ResourceLimitExceeded("up to 18 crossings")
    d, total = -a**2 - a**-2, 0j
    for choice in product((0, 1), repeat=len(braid)):
        parent = list(range(strands * (len(braid) + 1)))

        def root(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        loops, power = strands * (len(braid) + 1), 0
        joins = []
        for t, (s, c) in enumerate(zip(braid, choice)):
            i, here, there = abs(s) - 1, t * strands, (t + 1) * strands
            joins += [(here + x, there + x) for x in range(strands) if x not in (i, i + 1)]
            joins += [(here + i, there + i), (here + i + 1, there + i + 1)] if not c else [(here + i, here + i + 1), (there + i, there + i + 1)]
            power += (1 if s > 0 else -1) * (1 if not c else -1)
        joins += [(x, len(braid) * strands + x) for x in range(strands)]
        for x, y in joins:
            x, y = root(x), root(y)
            if x != y:
                parent[x] = y
                loops -= 1
        total += a**power * d ** (loops - 1)
    return total


def jones_value(braid: Sequence[int], strands: int, *, level: int = 3, method: str = "anyons") -> complex:
    """Value of the Jones polynomial of the closed braid at t = exp(2 pi i / (level + 2)): from braided anyons or from the sum over all openings.
    Positive exchanges are right-handed crossings; for links with an even number of parts sqrt(t) is the root with negative real part.

    The anyons are spin-1/2 particles of SU(2) at this level; ``level=3`` is the case in which braids can do any computation."""
    if not 2 <= strands <= 10 or not 1 <= level <= 10 or any(type(s) is not int or not 1 <= abs(s) < strands for s in braid):
        raise ValidationError("2 to 10 strands, levels 1 to 10 and exchanges between neighbours")
    a = 1j * cmath.exp(-1j * math.pi / (2 * (level + 2)))
    writhe = sum(1 if s > 0 else -1 for s in braid)
    if method == "sum":
        value = bracket(braid, strands, a)
    elif method == "anyons":
        m = su2_level(level)
        d, value = m.dimensions, 0j
        for total in m.kinds:
            if m.count(["1"] * strands, total):
                value += d[total] * np.trace(Braids(m, ["1"] * strands, total).matrix([-s for s in braid]))
        return complex(value / d["1"] * m.twist("1") ** writhe)  # each crossing also turns a strand once around itself
    else:
        raise ValidationError("anyons or sum")
    return (-(a**3)) ** (-writhe) * value


def surface_code_statistics(size: int = 5) -> dict[str, int]:
    """Signs from moving excitations of a real surface code patch: strings of Z move e, strings of X move m. -1 for carrying one around the other."""
    from .faults_a36 import commute, pauli
    if not 3 <= size <= 50:
        raise ResourceLimitExceeded("sizes 3 to 50")
    # qubits on the edges of a square lattice: h(r, c) to the right of a corner, v(r, c) below it
    h = lambda r, c: r * size + c
    v = lambda r, c: size * size + r * size + c
    ring = [f"Z{h(0, 0)}", f"Z{v(0, 1)}", f"Z{h(1, 0)}", f"Z{v(0, 0)}"]  # e once around the face (0, 0)
    inside, outside = [f"X{h(0, 0)}"], [f"X{v(2, 2)}"]  # the X string that brought m into the face, or elsewhere
    other = [f"Z{h(2, 1)}"]
    sign = lambda a, b: 1 if commute(pauli(" ".join(a)), pauli(" ".join(b))) else -1
    return {"e around m": sign(ring, inside), "e around nothing": sign(ring, outside), "e past e": sign(ring, other)}


__all__ = ["AnyonModel", "fibonacci", "ising", "toric", "su2_level", "Braids", "gate_distance", "find_braid", "braid_group_size", "bracket", "jones_value", "surface_code_statistics"]
