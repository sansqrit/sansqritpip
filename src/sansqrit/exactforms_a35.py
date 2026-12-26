"""Matrices with exact numbers and repeated parts: roots of unity, dyadic numbers, trigonometric polynomials, dictionaries and grammars.

    Cyclo.root(5) ** 5 == 1                          # exact, any root of unity, with division
    m = AngleMatrix.of(circuit); m.at(angles)        # one form for all angles, with exact derivatives
    BlockBook(8).store(matrix)                       # equal blocks once, up to a factor, transposition and conjugation

Everything here gives back exactly what was put in, or says by how much it can differ.
"""
from __future__ import annotations

import itertools
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from typing import Any

import numpy as np

from .errors import ResourceLimitExceeded, ValidationError
from .quantum.circuit_ir import CircuitIR


# ------------------------------------------------------------------ roots of unity
@lru_cache(maxsize=None)
def cyclotomic(n: int) -> tuple[int, ...]:
    """Coefficients of the polynomial whose roots are the primitive n-th roots of unity, constant term first."""
    if not 1 <= n <= 1000:
        raise ValidationError("orders from 1 to 1000")
    p = [-1] + [0] * (n - 1) + [1]
    for d in range(1, n):
        if n % d == 0:
            q, out = cyclotomic(d), [0] * (len(p) - len(cyclotomic(d)) + 1)
            rest = p[:]
            for k in range(len(out) - 1, -1, -1):  # exact division, leading coefficient 1
                out[k] = rest[k + len(q) - 1]
                for j, c in enumerate(q):
                    rest[k + j] -= out[k] * c
            p = out
    return tuple(p)


class Cyclo:
    """A number of the field Q(z), z = exp(2 pi i / n): a sum of fractions times powers of z. Equal numbers have equal coefficients."""

    __slots__ = ("n", "c")

    def __init__(self, n: int, coefficients: Sequence[Any]):
        p = cyclotomic(n)
        d, c = len(p) - 1, [Fraction(x) for x in coefficients]
        for k in range(len(c) - 1, d - 1, -1):
            if c[k]:
                for j in range(d + 1):
                    c[k - d + j] -= c[k] * p[j] if j < d else 0
        self.n, self.c = n, tuple(c[:d]) + (Fraction(0),) * (d - len(c))

    @classmethod
    def root(cls, n: int, power: int = 1) -> "Cyclo":
        return cls(n, [0] * (power % n) + [1])

    @classmethod
    def sqrt(cls, value: int) -> "Cyclo":
        """The positive square root of a positive whole number, as a sum of roots of unity (Gauss sum)."""
        if value < 1 or value > 200:
            raise ValidationError("whole numbers from 1 to 200")
        out, square, rest = cls(1, [1]), 1, value
        for p in range(2, value + 1):
            while rest % (p * p) == 0:
                square, rest = square * p, rest // (p * p)
            if rest % p == 0:
                rest //= p
                if p == 2:
                    r = cls.root(8) + cls.root(8, 7)
                else:
                    r = sum((cls.root(p, k * k) for k in range(p)), cls(1, [0]))
                    if p % 4 == 3:
                        r = r * cls.root(4, 3)
                out = out * r
        return out * square

    def lift(self, n: int) -> "Cyclo":
        """The same number written with the n-th root of unity."""
        if n % self.n:
            raise ValidationError("the new order must be a multiple")
        s = n // self.n
        c = [Fraction(0)] * (s * max(len(self.c) - 1, 0) + 1)
        for k, x in enumerate(self.c):
            c[k * s] = x
        return Cyclo(n, c)

    def _pair(self, other: Any) -> tuple["Cyclo", "Cyclo"]:
        if not isinstance(other, Cyclo):
            other = Cyclo(1, [other])
        n = math.lcm(self.n, other.n)
        return self.lift(n), other.lift(n)

    def __add__(self, other: Any) -> "Cyclo":
        a, b = self._pair(other)
        return Cyclo(a.n, [x + y for x, y in zip(a.c, b.c)])

    def __neg__(self) -> "Cyclo":
        return Cyclo(self.n, [-x for x in self.c])

    def __sub__(self, other: Any) -> "Cyclo":
        return self + (-other if isinstance(other, Cyclo) else -Fraction(other))

    def __mul__(self, other: Any) -> "Cyclo":
        a, b = self._pair(other)
        c = [Fraction(0)] * (len(a.c) + len(b.c) - 1)
        for i, x in enumerate(a.c):
            if x:
                for j, y in enumerate(b.c):
                    if y:
                        c[i + j] += x * y
        return Cyclo(a.n, c)

    __radd__, __rmul__ = __add__, __mul__

    def __rsub__(self, other: Any) -> "Cyclo":
        return -self + other

    def inverse(self) -> "Cyclo":
        """Solves self * x = 1 with fractions."""
        d = len(self.c)
        if not any(self.c):
            raise ZeroDivisionError("division by zero")
        rows = [list((self * Cyclo.root(self.n, k)).c) for k in range(d)]
        m = [[rows[j][i] for j in range(d)] + [Fraction(i == 0)] for i in range(d)]
        for k in range(d):
            p = next(i for i in range(k, d) if m[i][k])
            m[k], m[p] = m[p], m[k]
            m[k] = [x / m[k][k] for x in m[k]]
            for i in range(d):
                if i != k and m[i][k]:
                    m[i] = [x - m[i][k] * y for x, y in zip(m[i], m[k])]
        return Cyclo(self.n, [r[-1] for r in m])

    def __truediv__(self, other: Any) -> "Cyclo":
        return self * (other.inverse() if isinstance(other, Cyclo) else Fraction(1) / Fraction(other))

    def __rtruediv__(self, other: Any) -> "Cyclo":
        return self.inverse() * other

    def __pow__(self, k: int) -> "Cyclo":
        out, base = Cyclo(self.n, [1]), self if k >= 0 else self.inverse()
        for _ in range(abs(k)):
            out = out * base
        return out

    def conjugate(self) -> "Cyclo":
        return sum((Cyclo.root(self.n, -k) * x for k, x in enumerate(self.c)), Cyclo(self.n, [0]))

    def __eq__(self, other: Any) -> bool:
        if not isinstance(other, (Cyclo, int, Fraction)):
            return NotImplemented
        a, b = self._pair(other)
        return a.c == b.c

    def __hash__(self) -> int:
        a = self
        for p in range(2, self.n + 1):  # the smallest field that contains the number
            while a.n % p == 0:
                s = a.n // p
                small = _descend(a, s)
                if small is None:
                    break
                a = small
        return hash(a.c)

    def __complex__(self) -> complex:
        return complex(sum(float(x) * np.exp(2j * np.pi * k / self.n) for k, x in enumerate(self.c)))

    def __repr__(self) -> str:
        return " + ".join(f"{x}*z^{k}" if k else str(x) for k, x in enumerate(self.c) if x) + f" (z = e^(2 pi i/{self.n}))" if any(self.c) else "0"


def _descend(a: Cyclo, n: int) -> Cyclo | None:
    """``a`` written with the n-th root of unity if that is possible."""
    d = len(cyclotomic(n)) - 1
    basis = [Cyclo.root(n, k).lift(a.n).c for k in range(d)]
    m = [[basis[j][i] for j in range(d)] + [a.c[i]] for i in range(len(a.c))]
    row = 0
    for k in range(d):
        p = next((i for i in range(row, len(m)) if m[i][k]), None)
        if p is None:
            return None
        m[row], m[p] = m[p], m[row]
        m[row] = [x / m[row][k] for x in m[row]]
        for i in range(len(m)):
            if i != row and m[i][k]:
                m[i] = [x - m[i][k] * y for x, y in zip(m[i], m[row])]
        row += 1
    return Cyclo(n, [r[-1] for r in m[:d]]) if not any(r[-1] for r in m[row:]) else None


def cyclo_product(a: Sequence[Sequence[Cyclo]], b: Sequence[Sequence[Cyclo]]) -> list[list[Cyclo]]:
    """Exact product of two matrices."""
    if not a or any(len(r) != len(b) for r in a):
        raise ValidationError("the sizes do not fit")
    return [[sum((r[k] * b[k][j] for k in range(len(b))), Cyclo(1, [0])) for j in range(len(b[0]))] for r in a]


def fourier(n: int) -> list[list[Cyclo]]:
    """The unitary Fourier matrix of any size, exact."""
    s = Cyclo.sqrt(n).inverse()
    return [[Cyclo.root(n, i * j) * s for j in range(n)] for i in range(n)]


# ------------------------------------------------------------------ a dictionary of values
@dataclass(frozen=True)
class ValueBook:
    """A matrix as positions and small codes for its values. Values k/2^m times 1, sqrt(1/2) and products with i or exp(i pi/4) are kept as whole numbers, all others as their bytes.

    ``numbers[code]`` is the :class:`Cyclo` number that the value stands for, up to the last bits that products of gates get wrong, or ``None`` (also for all values if there are more than 4096); ``gap`` is the largest such difference.
    Reading back gives the same numbers in every case, and the same bytes with ``keep_signs`` (zeros with a minus sign are then stored too)."""

    shape: tuple[int, int]
    starts: np.ndarray
    columns: np.ndarray
    codes: np.ndarray
    values: np.ndarray
    numbers: tuple[Cyclo | None, ...]
    gap: float

    @classmethod
    def of(cls, matrix: Any, *, max_power: int = 12, keep_signs: bool = False) -> "ValueBook":
        a = np.asarray(matrix, complex)
        if a.ndim != 2 or not np.isfinite(a).all():
            raise ValidationError("a matrix of finite numbers is needed")
        raw = a.view(np.uint64).reshape(*a.shape, 2)
        r, c = np.nonzero((raw != 0).any(axis=2) if keep_signs else a)
        keys, codes = np.unique(raw[r, c], axis=0, return_inverse=True) if len(r) else (np.zeros((0, 2), np.uint64), np.zeros(0, int))
        values = np.ascontiguousarray(keys).view(complex).reshape(-1)
        kind = lambda n: np.uint8 if n <= 256 else np.uint16 if n <= 65536 else np.uint32
        starts = np.concatenate([[0], np.cumsum(np.bincount(r, minlength=len(a)))])
        numbers = tuple(_recognise(complex(v), max_power) if len(values) <= 4096 else None for v in values)
        gap = max((abs(complex(n) - v) for n, v in zip(numbers, values) if n is not None), default=0.0)
        return cls(a.shape, starts.astype(kind(len(r) + 1)), c.astype(kind(a.shape[1])), codes.reshape(-1).astype(kind(max(1, len(values)))), values, numbers, float(gap))

    @property
    def bytes(self) -> int:
        """Positions, codes and one double-precision value per code."""
        return self.starts.nbytes + self.columns.nbytes + self.codes.nbytes + self.values.nbytes

    def dense(self) -> np.ndarray:
        out = np.zeros(self.shape, complex)
        r = np.repeat(np.arange(self.shape[0]), np.diff(self.starts.astype(np.int64)))
        out[r, self.columns] = self.values[self.codes]
        return out

    def __matmul__(self, x: Any) -> np.ndarray:
        from scipy.sparse import csr_matrix
        return csr_matrix((self.values[self.codes], self.columns.astype(np.int32), self.starts.astype(np.int32)), shape=self.shape) @ np.asarray(x)

    def known(self) -> bool:
        """True if every value stands for a known number."""
        return None not in self.numbers


@lru_cache(maxsize=4096)
def _recognise(v: complex, max_power: int) -> Cyclo | None:
    """The simplest k / 2^m or k sqrt(1/2) / 2^m for both parts, at most four units of the last place away from the float."""
    def part(x):
        for m in range(max_power + 1):
            for root in (False, True):
                y = x * 2**m / (math.sqrt(0.5) if root else 1)
                k = round(y)
                same = abs((k / 2**m) * (math.sqrt(0.5) if root else 1) - x) <= 4 * math.ulp(x)
                if abs(k) <= 4096 and same:
                    return Cyclo(1, [Fraction(k, 2**m)]) * (Cyclo.sqrt(2) / 2 if root else 1)
        return None
    a, b = part(v.real), part(v.imag)
    return None if a is None or b is None else a + b * Cyclo.root(4)


# ------------------------------------------------------------------ dyadic numbers
@dataclass(frozen=True)
class DyadicMatrix:
    """Entries k / 2^power with whole numbers k (real and imaginary part), packed into the fewest bits. Products are exact."""

    shape: tuple[int, ...]
    power: int
    bits: int
    low: int
    data: bytes
    parts: int

    @classmethod
    def of(cls, matrix: Any, *, max_bits: int = 53) -> "DyadicMatrix":
        a = np.asarray(matrix)
        parts = 2 if np.iscomplexobj(a) and np.any(a.imag) else 1
        flat = (np.stack([a.real, a.imag], axis=-1) if parts == 2 else a.real).astype(float).reshape(-1)
        if not flat.size or not np.isfinite(flat).all():
            raise ValidationError("a non-empty array of finite numbers is needed")
        m, e = np.frexp(flat[flat != 0])
        w = np.ldexp(m, 53).astype(np.int64)
        zeros = np.array([(int(x) & -int(x)).bit_length() - 1 for x in np.unique(w)])
        zeros = zeros[np.searchsorted(np.unique(w), w)] if len(w) else w
        power = int(max(0, (53 - e - zeros).max())) if len(w) else 0
        top = (int(e.max()) if len(w) else 0) + power
        if top > 62:
            raise ValidationError("the numbers need more than 62 bits in a common scale", remediation="Use another form for a matrix with such different sizes.")
        k = np.ldexp(flat, power).astype(np.int64)
        low = int(k.min())
        bits = max(1, (int(k.max()) - low).bit_length())
        if bits > max_bits:
            raise ValidationError(f"{bits} bits per number are more than {max_bits}")
        u = (k - low).astype(np.uint64)
        packed = np.packbits(((u[:, None] >> np.arange(bits, dtype=np.uint64)) & np.uint64(1)).astype(np.uint8), bitorder="little")
        return cls(a.shape, power, bits, low, packed.tobytes(), parts)

    @property
    def bytes(self) -> int:
        return len(self.data) + 24

    def integers(self) -> np.ndarray:
        """The whole numbers, with a last direction of size 2 for complex matrices."""
        n = math.prod(self.shape) * self.parts
        b = np.unpackbits(np.frombuffer(self.data, np.uint8), count=n * self.bits, bitorder="little").reshape(n, self.bits)
        k = (b.astype(np.uint64) << np.arange(self.bits, dtype=np.uint64)).sum(axis=1).astype(np.int64) + self.low
        return k.reshape(*self.shape, 2) if self.parts == 2 else k.reshape(self.shape)

    def dense(self) -> np.ndarray:
        k = np.ldexp(self.integers().astype(float), -self.power)
        return k[..., 0] + 1j * k[..., 1] if self.parts == 2 else k

    def dot(self, other: "DyadicMatrix") -> "DyadicMatrix":
        """Exact matrix product, in 64-bit whole numbers. Refused if they could overflow."""
        a, b = self.integers(), other.integers()
        a, b = (x if p == 2 else np.stack([x, np.zeros_like(x)], axis=-1) for x, p in ((a, self.parts), (b, other.parts)))
        if len(self.shape) != 2 or len(other.shape) != 2 or self.shape[1] != other.shape[0]:
            raise ValidationError("the sizes do not fit")
        if 2 * self.shape[1] * int(abs(a).max()) * int(abs(b).max()) >= 1 << 53:
            raise ResourceLimitExceeded("the exact result may need more than 53 bits")
        re, im = a[..., 0] @ b[..., 0] - a[..., 1] @ b[..., 1], a[..., 0] @ b[..., 1] + a[..., 1] @ b[..., 0]
        return DyadicMatrix.of(np.ldexp(re.astype(float), -self.power - other.power) + 1j * np.ldexp(im.astype(float), -self.power - other.power))


# ------------------------------------------------------------------ matrices as functions of angles
class AngleMatrix:
    """A matrix whose entries are polynomials in exp(i angle/2) of several angles: one form for all values of a parameterized circuit.

    ``terms`` maps exponents (one per name) to matrices. The number of terms can double with every rotation about the same angle axis; ``max_terms`` stops that."""

    def __init__(self, names: Sequence[str], terms: Mapping[tuple[int, ...], np.ndarray]):
        self.names = tuple(names)
        if not terms:
            raise ValidationError("at least one term is needed")
        self.terms = {k: np.asarray(m, complex) for k, m in terms.items() if np.any(m)} or {(0,) * len(self.names): np.zeros(np.shape(next(iter(terms.values()))), complex)}
        self.shape = next(iter(self.terms.values())).shape
        if any(m.shape != self.shape for m in self.terms.values()) or any(len(k) != len(self.names) for k in self.terms):
            raise ValidationError("all terms need the same shape and one exponent per angle")

    @classmethod
    def of(cls, circuit: CircuitIR, *, max_terms: int = 4096, max_qubits: int = 8) -> "AngleMatrix":
        """Rx, Ry, Rz, Phase, RXX, RYY and RZZ may have a parameter as angle; all other gates must have numbers."""
        from .quantum.matrices import gate_matrix
        from .quantum.parameters import ParameterExpression
        from .quantum.simulator import apply_matrix, instruction_matrix
        n = circuit.n_qubits
        if n > max_qubits:
            raise ResourceLimitExceeded(f"at most {max_qubits} qubits")
        symbols = list(circuit.parameters)
        names = [p.name for p in symbols]
        if len(set(names)) < len(names):
            raise ValidationError("two parameters have the same name")
        at, terms = {p: k for k, p in enumerate(symbols)}, {(0,) * len(names): np.eye(1 << n, dtype=complex)}
        for x in circuit:
            if x.name == "barrier":
                continue
            if not x.is_gate:
                raise ValidationError("only gates have a matrix")
            free = [p for p in x.params if isinstance(p, ParameterExpression) and p.parameters]
            put = lambda m, g: np.stack([apply_matrix(m[:, j], n, g, x.qubits) for j in range(m.shape[1])], axis=1)
            if not free:
                g = instruction_matrix(x)
                terms = {k: put(m, g) for k, m in terms.items()}
                continue
            if x.name not in ("Rx", "Ry", "Rz", "Phase", "RXX", "RYY", "RZZ") or len(free) != 1:
                raise ValidationError(f"{x.name} with a parameter is not supported")
            slope, name, shift = _linear(free[0])
            step = round(slope)
            if abs(slope - step) > 1e-12 or not step:
                raise ValidationError("an angle must be a whole multiple of a parameter plus a number")
            if x.name == "Phase":  # 1 and exp(i a): exponents 0 and 2
                parts = [(0, np.diag([1.0, 0])), (2 * step, np.diag([0, np.exp(1j * shift)]))]
            else:  # exp(-i a P / 2) = cos - i P sin
                p = 1j * gate_matrix(x.name, [math.pi], len(x.qubits))
                e = np.eye(len(p))
                parts = [(-step, (e + p) / 2 * np.exp(-0.5j * shift)), (step, (e - p) / 2 * np.exp(0.5j * shift))]
            new: dict[tuple[int, ...], np.ndarray] = {}
            for k, m in terms.items():
                for power, g in parts:
                    key = k[:at[name]] + (k[at[name]] + power,) + k[at[name] + 1:]
                    add = put(m, g)
                    new[key] = new[key] + add if key in new else add
            terms = {k: m for k, m in new.items() if abs(m).max() > 1e-15}
            if len(terms) > max_terms:
                raise ResourceLimitExceeded(f"more than {max_terms} terms")
        return cls(names, terms)

    @property
    def bytes(self) -> int:
        return sum(m.nbytes + 8 * len(k) for k, m in self.terms.items())

    def _waves(self, values: Any) -> np.ndarray:
        v = np.asarray([values[k] for k in self.names] if isinstance(values, Mapping) else values, float)
        if v.shape[-1:] != (len(self.names),):
            raise ValidationError("one value per angle is needed")
        return np.exp(0.5j * (v @ np.array(list(self.terms), float).reshape(len(self.terms), -1).T))

    def at(self, values: Any) -> np.ndarray:
        """The matrix for one row of angles, or a stack of matrices for several rows."""
        return np.tensordot(self._waves(values), np.array(list(self.terms.values())), axes=(-1, 0))

    def derivative(self, name: str) -> "AngleMatrix":
        k = self.names.index(name)
        return AngleMatrix(self.names, {e: 0.5j * e[k] * m for e, m in self.terms.items() if e[k]} or {(0,) * len(self.names): np.zeros(self.shape)})

    def __matmul__(self, other: Any) -> "AngleMatrix":
        if not isinstance(other, AngleMatrix):
            v = np.asarray(other)
            return AngleMatrix(self.names, {e: m @ v for e, m in self.terms.items()})
        if self.names != other.names:
            raise ValidationError("both need the same angles")
        out: dict[tuple[int, ...], Any] = defaultdict(int)
        for a, x in self.terms.items():
            for b, y in other.terms.items():
                out[tuple(i + j for i, j in zip(a, b))] = out[tuple(i + j for i, j in zip(a, b))] + x @ y
        return AngleMatrix(self.names, out)


def _linear(e: Any) -> tuple[float, Any, float]:
    """An expression as slope * parameter + shift."""
    if len(e.parameters) != 1:
        raise ValidationError("an angle may contain one parameter")
    p, = e.parameters
    slopes = [d.evaluate({p: v}) if hasattr(d := e.diff(p), "evaluate") else float(d) for v in (p.bounds or (0.0, 1.7))]
    if abs(slopes[1] - slopes[0]) > 1e-12:
        raise ValidationError("the angle is not linear in its parameter")
    v = p.bounds[0] if p.bounds else 0.0
    return slopes[0], p, e.evaluate({p: v}) - slopes[0] * v


# ------------------------------------------------------------------ equal blocks
class BlockBook:
    """Keeps square blocks once: a block that is a multiple of a stored one, of its transpose, its conjugate or its adjoint is found again.

    With ``exact`` a block counts as found only if the factor gives back the same numbers. Otherwise differences up to ``tolerance`` times the largest entry of the block are accepted and reported.
    The same block is found whether it comes as an array, a sparse matrix or a decision diagram."""

    FORMS = ("plain", "transposed", "conjugated", "adjoint")

    def __init__(self, size: int, *, exact: bool = True, tolerance: float = 1e-14, max_bytes: int = 1 << 28):
        if size < 1 or not 0 < tolerance < 1e-3:
            raise ValidationError("a block size from 1 and a small tolerance are needed")
        self.size, self.exact, self.tolerance, self.max_bytes = size, exact, tolerance, max_bytes
        self.blocks: list[np.ndarray] = []
        self._where: dict[bytes, list[int]] = defaultdict(list)
        self.asked = self.found = 0

    @staticmethod
    def _dense(block: Any) -> np.ndarray:
        if hasattr(block, "toarray"):
            block = block.toarray()
        elif hasattr(block, "to_dense"):
            block = block.to_dense()
        return np.ascontiguousarray(np.asarray(block), complex)

    @staticmethod
    def _turn(b: np.ndarray, form: str) -> np.ndarray:
        return {"plain": b, "transposed": b.T, "conjugated": b.conj(), "adjoint": b.conj().T}[form]

    def _key(self, b: np.ndarray) -> bytes:
        """The same for all multiples: divide by the first of the largest entries, then round."""
        flat = b.reshape(-1)
        size = abs(flat)
        n = flat / flat[int(np.argmax(size >= size.max() * (1 - 1e-6)))]
        return (np.round(n, 9) + 0.0).view(np.int64).tobytes()

    def put(self, block: Any) -> tuple[int, complex, str]:
        """Number of a stored block, the factor and the form: block = factor * form(stored)."""
        b = self._dense(block)
        if b.shape != (self.size, self.size) or not np.isfinite(b).all():
            raise ValidationError(f"a finite block of {self.size} by {self.size} is needed")
        self.asked += 1
        if not b.any():
            return -1, 0j, "plain"
        for form in self.FORMS:
            t = self._turn(b, form)
            for k in self._where.get(self._key(np.ascontiguousarray(t)), ()):
                s = self._turn(self.blocks[k], form)
                p = np.unravel_index(np.argmax(abs(s)), s.shape)
                f = complex(b[p] / s[p])
                gap = f * s
                if (gap == b).all() if self.exact else abs(gap - b).max() <= self.tolerance * abs(b).max():
                    self.found += 1
                    return k, f, form
        if (len(self.blocks) + 1) * b.nbytes > self.max_bytes:
            raise ResourceLimitExceeded("the dictionary is full")
        self._where[self._key(b)].append(len(self.blocks))
        self.blocks.append(b.copy())
        return len(self.blocks) - 1, 1 + 0j, "plain"

    def get(self, number: int, factor: complex = 1, form: str = "plain") -> np.ndarray:
        return np.zeros((self.size, self.size), complex) if number < 0 else factor * self._turn(self.blocks[number], form)

    def store(self, matrix: Any) -> "BookMatrix":
        """A whole matrix as references into this dictionary."""
        a = self._dense(matrix)
        s = self.size
        if a.ndim != 2 or a.shape[0] % s or a.shape[1] % s:
            raise ValidationError("both sides must be multiples of the block size")
        r, c = a.shape[0] // s, a.shape[1] // s
        refs = [self.put(a[i * s:i * s + s, j * s:j * s + s]) for i in range(r) for j in range(c)]
        return BookMatrix(self, (r, c), np.array([x[0] for x in refs], np.int32), np.array([x[1] for x in refs]), np.array([self.FORMS.index(x[2]) for x in refs], np.uint8), 0.0 if self.exact else self.tolerance * float(abs(a).max()))


@dataclass
class BookMatrix:
    book: BlockBook
    grid: tuple[int, int]
    numbers: np.ndarray
    factors: np.ndarray
    forms: np.ndarray
    entry_error: float  # largest difference of an entry

    @property
    def bytes(self) -> int:
        """References and every block that this matrix uses."""
        used = np.unique(self.numbers[self.numbers >= 0])
        return self.numbers.nbytes + self.factors.nbytes + self.forms.nbytes + len(used) * self.book.size**2 * 16

    def dense(self) -> np.ndarray:
        s, out = self.book.size, np.zeros((self.grid[0] * self.book.size, self.grid[1] * self.book.size), complex)
        for k, (b, f, t) in enumerate(zip(self.numbers.tolist(), self.factors.tolist(), self.forms.tolist())):
            if b >= 0:
                i, j = divmod(k, self.grid[1])
                out[i * s:i * s + s, j * s:j * s + s] = self.book.get(b, f, BlockBook.FORMS[t])
        return out

    def __matmul__(self, x: Any) -> np.ndarray:
        """Every stored block and form is multiplied once with all parts of the vector that need it."""
        x, s = np.asarray(x, complex), self.book.size
        parts, out = x.reshape(self.grid[1], s), np.zeros((self.grid[0], s), complex)
        code = self.numbers.astype(np.int64) * 4 + self.forms
        order = np.argsort(code, kind="stable")
        order = order[np.searchsorted(code[order], 0):]
        for group in np.split(order, np.flatnonzero(np.diff(code[order])) + 1) if len(order) else []:
            b = BlockBook._turn(self.book.blocks[code[group[0]] >> 2], BlockBook.FORMS[code[group[0]] & 3])
            np.add.at(out, group // self.grid[1], (parts[group % self.grid[1]] @ b.T) * self.factors[group, None])
        return out.reshape(-1)


@dataclass(frozen=True)
class Place:
    """Where a block is: ``number`` in the dictionary, then factor, form, order of the qubits and flips of row and column qubits."""

    number: int
    factor: complex
    form: str
    order: tuple[int, ...]
    rows: int
    columns: int


class LocalBook:
    """Like :class:`BlockBook` for blocks of 1 to 4 qubits, and a block is also found again after a new order of its qubits and after X gates before and after it.

    Of all these versions one is chosen by a fixed rule, so that one look into the table is enough."""

    def __init__(self, qubits: int, *, exact: bool = True, tolerance: float = 1e-14, max_blocks: int = 100_000):
        if not 1 <= qubits <= 4 or not 0 < tolerance < 1e-3:
            raise ValidationError("1 to 4 qubits and a small tolerance are needed")
        self.qubits, self.exact, self.tolerance, self.max_blocks = qubits, exact, tolerance, max_blocks
        self.blocks: list[np.ndarray] = []
        self._where: dict[bytes, list[int]] = defaultdict(list)
        index = np.arange(1 << qubits)
        self._orders = {p: sum((index >> q & 1) << p[q] for q in range(qubits)) for p in itertools.permutations(range(qubits))}
        self.asked = self.found = 0

    def _versions(self, b: np.ndarray) -> list[tuple[bytes, str, tuple[int, ...], int, int]]:
        """All versions that bring one of the largest entries to the upper left corner, smallest key first."""
        out, length = [], 16 * b.size
        for form in BlockBook.FORMS:
            t = BlockBook._turn(b, form)
            size = abs(t)
            r, c = np.nonzero(size >= size.max() * (1 - 1e-6))
            for order, p in self._orders.items():
                v = t[(p ^ r[:, None])[:, :, None], (p ^ c[:, None])[:, None, :]]
                data = (np.round(v / v[:, :1, :1], 9) + 0.0).tobytes()
                out += [(data[k * length:(k + 1) * length], form, order, int(r[k]), int(c[k])) for k in range(len(r))]
        best = min(x[0] for x in out)
        return [x for x in out if x[0] == best]

    def put(self, block: Any) -> Place:
        b = BlockBook._dense(block)
        if b.shape != (1 << self.qubits,) * 2 or not np.isfinite(b).all():
            raise ValidationError(f"a finite block for {self.qubits} qubits is needed")
        self.asked += 1
        plain = tuple(range(self.qubits))
        if not b.any():
            return Place(-1, 0j, "plain", plain, 0, 0)
        versions = self._versions(b)
        for key, form, order, r, c in versions:
            p = self._orders[order]
            v = BlockBook._turn(b, form)[np.ix_(p ^ r, p ^ c)]
            for k in self._where.get(key, ()):
                f = complex(v[0, 0] / self.blocks[k][0, 0])
                gap = f * self.blocks[k]
                if (gap == v).all() if self.exact else abs(gap - v).max() <= self.tolerance * abs(v).max():
                    self.found += 1
                    return Place(k, f, form, order, r, c)
        if len(self.blocks) >= self.max_blocks:
            raise ResourceLimitExceeded("the dictionary is full")
        key, form, order, r, c = versions[0]
        p = self._orders[order]
        self._where[key].append(len(self.blocks))
        self.blocks.append(BlockBook._turn(b, form)[np.ix_(p ^ r, p ^ c)].copy())
        return Place(len(self.blocks) - 1, 1 + 0j, form, order, r, c)

    def get(self, place: Place) -> np.ndarray:
        out = np.zeros((1 << self.qubits,) * 2, complex)
        if place.number >= 0:
            p = self._orders[place.order]
            out[np.ix_(p ^ place.rows, p ^ place.columns)] = place.factor * self.blocks[place.number]
        return BlockBook._turn(out, place.form)


# ------------------------------------------------------------------ grammars
@dataclass(frozen=True)
class Grammar:
    """A sequence as rules ``symbol -> two symbols``. Symbols below ``letters`` are the letters themselves."""

    letters: int
    rules: tuple[tuple[int, int], ...]
    word: tuple[int, ...]

    def expand(self) -> list[int]:
        out, stack = [], list(reversed(self.word))
        while stack:
            s = stack.pop()
            if s < self.letters:
                out.append(s)
            else:
                a, b = self.rules[s - self.letters]
                stack += [b, a]
        return out

    @property
    def bytes(self) -> int:
        n = self.letters + len(self.rules)
        width = 1 if n <= 256 else 2 if n <= 65536 else 4
        return width * (2 * len(self.rules) + len(self.word)) + 8


def grammar(sequence: Sequence[int], *, separators: Sequence[int] = ()) -> Grammar:
    """Replace the most frequent pair of neighbours by a new symbol until no pair occurs twice (Re-Pair). Pairs with a separator are left alone."""
    from heapq import heappop, heappush
    s = [int(x) for x in sequence]
    if any(x < 0 for x in s):
        raise ValidationError("letters are whole numbers from 0")
    letters, stop = max(s, default=-1) + 1, set(separators)
    after, before = list(range(1, len(s) + 1)), list(range(-1, len(s) - 1))
    alive = [True] * len(s)
    where: dict[tuple[int, int], set[int]] = defaultdict(set)

    def pair(i):
        j = after[i]
        return (s[i], s[j]) if j < len(s) and s[i] not in stop and s[j] not in stop else None
    for i in range(len(s)):
        if (p := pair(i)) is not None:
            where[p].add(i)
    heap: list = []
    for p, w in where.items():
        heappush(heap, (-len(w), p))
    rules: list[tuple[int, int]] = []
    while heap:
        count, p = heappop(heap)
        now = len(where.get(p, ()))
        if now < 2:
            continue
        if now != -count:
            heappush(heap, (-now, p))
            continue
        places, last = [], -1
        for i in sorted(where[p]):
            if i != last:  # aaa holds only one pair of two a
                places.append(i)
                last = after[i]
            else:
                last = -1
        if len(places) < 2:
            where[p] = set(places)
            continue
        new, touched = letters + len(rules), set()
        rules.append(p)
        for i in places:
            if not alive[i] or pair(i) != p:
                continue
            j = after[i]
            for k in (before[i], i, j):
                if k >= 0 and (q := pair(k)) is not None:
                    where[q].discard(k)
            s[i], alive[j] = new, False
            after[i] = after[j]
            if after[j] < len(s):
                before[after[j]] = i
            for k in (before[i], i):
                if k >= 0 and (q := pair(k)) is not None:
                    where[q].add(k)
                    touched.add(q)
        for q in touched:
            heappush(heap, (-len(where[q]), q))
    return Grammar(letters, tuple(rules), tuple(x for x, a in zip(s, alive) if a))


class GrammarMatrix:
    """Rows as words over (value, column) pairs, compressed together. Products use every rule once, so repeated parts are calculated once."""

    def __init__(self, matrix: Any):
        a = np.asarray(matrix)
        if a.ndim != 2 or not np.isfinite(a).all():
            raise ValidationError("a matrix of finite numbers is needed")
        self.shape = a.shape
        r, c = np.nonzero(a)
        values, codes = np.unique(a[r, c], return_inverse=True)
        pairs, letters = np.unique(codes.reshape(-1).astype(np.int64) * a.shape[1] + c, return_inverse=True)
        self.values, self.columns = values[pairs // a.shape[1]], (pairs % a.shape[1]).astype(np.int32)
        word: list[int] = []
        ends = np.searchsorted(r, np.arange(a.shape[0]), side="right")
        end, start = len(pairs), 0
        for e in ends:
            word += letters.reshape(-1)[start:e].tolist() + [end]
            start = e
        self.grammar = grammar(word, separators=[end])
        # rules in layers, so that each layer can be summed at once
        n, depth = self.grammar.letters, []
        for x, y in self.grammar.rules:
            depth.append(1 + max(depth[x - n] if x >= n else 0, depth[y - n] if y >= n else 0))
        order = np.array(depth, int)
        rules = np.array(self.grammar.rules, int).reshape(-1, 2)
        self._layers = [(np.flatnonzero(order == d) + n, rules[order == d]) for d in range(1, max(depth, default=0) + 1)]
        w = np.array(self.grammar.word, int)
        self._word, self._row = w[w != end], np.cumsum(w == end)[w != end]

    @property
    def bytes(self) -> int:
        """Rules, word and the table of (value, column) pairs."""
        return self.grammar.bytes + self.values.nbytes + self.columns.nbytes

    def dense(self) -> np.ndarray:
        out, row, end = np.zeros(self.shape, self.values.dtype), 0, len(self.values)
        for x in self.grammar.expand():
            if x == end:
                row += 1
            else:
                out[row, self.columns[x]] = self.values[x]
        return out

    def __matmul__(self, x: Any) -> np.ndarray:
        x = np.asarray(x)
        if x.shape != (self.shape[1],):
            raise ValidationError("the vector has the wrong length")
        sums = np.zeros(self.grammar.letters + len(self.grammar.rules), np.result_type(self.values, x))
        sums[:len(self.values)] = self.values * x[self.columns]
        for at, two in self._layers:
            sums[at] = sums[two[:, 0]] + sums[two[:, 1]]
        out = np.zeros(self.shape[0], sums.dtype)
        np.add.at(out, self._row, sums[self._word])
        return out


__all__ = ["cyclotomic", "Cyclo", "cyclo_product", "fourier", "ValueBook", "DyadicMatrix", "AngleMatrix", "BlockBook", "BookMatrix", "Place", "LocalBook", "Grammar", "grammar", "GrammarMatrix"]
