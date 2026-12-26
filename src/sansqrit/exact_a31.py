"""Exact numbers for circuits: no rounding, so equal means equal.

    v = exact_state(CircuitIR(2).h(0).cx(0, 1))
    v.text(0)                       # '√2/2'
    exactly_equal(a, b)             # a proof, not a tolerance

Every entry is an integer combination of the powers of one root of unity z = exp(2πi/N), divided by a power of two. This holds √2,
i, exp(iπ/4) and all sines and cosines of the angles that occur. Each value has one shortest form, so two values are equal exactly
when their integers are equal. Angles must be multiples of π divided by a power of two; other angles are refused.
"""
from __future__ import annotations

import math
from fractions import Fraction
from functools import lru_cache
from typing import Any, Sequence

import numpy as np

from .errors import FeatureNotAvailableError, ResourceLimitExceeded, ValidationError
from .quantum.circuit_ir import CircuitIR

_WIDE = 1 << 61
MAX_ORDER = 1024


class ExactArray:
    """Values ``sum_j coef[..., j] z^j / 2^power`` with z = exp(2πi/order). Always kept in the shortest form."""

    __slots__ = ("coef", "power", "order")

    def __init__(self, coef: Any, power: int = 0, order: int = 8):
        if type(order) is not int or order not in {1 << k for k in range(3, 11)}:
            raise ValidationError(f"order must be a power of two from 8 to {MAX_ORDER}")
        a = np.asarray(coef)
        if a.dtype != object:
            if a.dtype.kind not in "iub":
                raise ValidationError("coefficients must be integers")
            a = a.astype(np.int64)
        elif not all(isinstance(x, int) for x in a.reshape(-1)):
            raise ValidationError("coefficients must be integers")
        if a.ndim < 1 or a.shape[-1] != order // 2 or type(power) is not int:
            raise ValidationError(f"the last axis must have length {order // 2}")
        self.coef, self.power, self.order = *_short(a, power), order

    @property
    def shape(self) -> tuple[int, ...]:
        return self.coef.shape[:-1]

    def in_order(self, order: int) -> "ExactArray":
        """The same values with a finer root of unity."""
        if order == self.order:
            return self
        if order < self.order or order % self.order:
            raise ValidationError("the new order must be a multiple of the present one")
        step = order // self.order
        out = np.zeros((*self.shape, order // 2), self.coef.dtype)
        out[..., ::step] = self.coef
        return ExactArray(out, self.power, order)

    def _with(self, other: "ExactArray"):
        n = max(self.order, other.order)
        return self.in_order(n), other.in_order(n)

    def __add__(self, other: "ExactArray") -> "ExactArray":
        a, b = self._with(other)
        p = max(a.power, b.power)
        x, y = _times_two(a.coef, p - a.power), _times_two(b.coef, p - b.power)
        if _top(x) + _top(y) >= _WIDE:
            x, y = x.astype(object), y.astype(object)
        return ExactArray(x + y, p, a.order)

    def __neg__(self) -> "ExactArray":
        return ExactArray(-self.coef, self.power, self.order)

    def __sub__(self, other: "ExactArray") -> "ExactArray":
        return self + -other

    def __mul__(self, other: "ExactArray") -> "ExactArray":
        """Product entry by entry, with NumPy's rules for shapes."""
        a, b = self._with(other)
        x, y, h = a.coef, b.coef, a.order // 2
        if _top(x) * _top(y) * h >= _WIDE:
            x, y = x.astype(object), y.astype(object)
        out = np.zeros((*np.broadcast_shapes(a.shape, b.shape), h), x.dtype)
        for j in range(h):
            if (y[..., j] != 0).any():
                out = out + _turn(x, j) * y[..., j, None]
        return ExactArray(out, a.power + b.power, a.order)

    def __matmul__(self, other: "ExactArray") -> "ExactArray":
        a, b = self._with(other)
        if len(a.shape) != 2 or len(b.shape) not in {1, 2} or a.shape[1] != b.shape[0]:
            raise ValidationError("the shapes do not fit")
        x, y, h = a.coef, b.coef, a.order // 2
        if _top(x) * _top(y) * h * a.shape[1] >= _WIDE:
            x, y = x.astype(object), y.astype(object)
        out = np.zeros((a.shape[0], *b.shape[1:], h), x.dtype)
        for j in range(h):
            if (x[..., j] != 0).any():
                out = out + np.tensordot(x[..., j], _turn(y, j), axes=1)
        return ExactArray(out, a.power + b.power, a.order)

    def conj(self) -> "ExactArray":
        out = np.empty_like(self.coef)
        out[..., 0] = self.coef[..., 0]
        out[..., 1:] = -self.coef[..., :0:-1]
        return ExactArray(out, self.power, self.order)

    @property
    def T(self) -> "ExactArray":
        if len(self.shape) != 2:
            raise ValidationError("only a matrix can be transposed")
        return ExactArray(self.coef.transpose(1, 0, 2), self.power, self.order)

    def sum(self) -> "ExactArray":
        x = self.coef.reshape(-1, self.order // 2)
        if _top(x) * max(len(x), 1) >= _WIDE:
            x = x.astype(object)
        return ExactArray(x.sum(0), self.power, self.order)

    def __getitem__(self, key) -> "ExactArray":
        key = key if isinstance(key, tuple) else (key,)
        if len(key) > len(self.shape) or any(k is None or k is Ellipsis for k in key):
            raise ValidationError("too many indices")
        return ExactArray(self.coef[key], self.power, self.order)

    def __eq__(self, other: object) -> bool:
        """Are all values equal? One answer for the whole array."""
        if not isinstance(other, ExactArray):
            return NotImplemented
        a, b = self._with(other)
        return a.shape == b.shape and a.power == b.power and bool((a.coef == b.coef).all())

    __hash__ = None  # type: ignore[assignment]

    def is_zero(self) -> bool:
        return not (self.coef != 0).any()

    def to_complex(self) -> np.ndarray:
        """The nearest floating-point numbers, up to rounding in the last step."""
        z = np.array([_root(j, self.order) for j in range(self.order // 2)])
        top = _top(self.coef)
        if self.power > 900 or top > 1 << 53:  # beyond what a float holds exactly
            scaled = np.frompyfunc(lambda x: float(Fraction(int(x), 1) / Fraction(2) ** self.power), 1, 1)(self.coef.astype(object)).astype(float)
        else:
            scaled = np.ldexp(self.coef.astype(float), -self.power)
        return scaled @ z

    def text(self, *index: int) -> str:
        """One value in words of roots: ``1/2 + √2/4·i``, or with z when it needs a finer root of unity."""
        c = self.coef[index].tolist()
        if len(index) != len(self.shape):
            raise ValidationError("give one index for each axis")
        h, d = self.order // 2, Fraction(1, 2) ** self.power
        used = [j for j in range(h) if c[j]]
        if any(j % (h // 4) for j in used):
            return " + ".join(f"{Fraction(c[j]) * d}" + (f"·z^{j}" if j else "") for j in used).replace("+ -", "- ") + f", z = exp(2πi/{self.order})"
        a, b, e, f = (Fraction(c[j * h // 4]) * d for j in range(4))  # a + b z + e i + f z^3 with z = (1+i)/√2
        parts = [x for x in (_term(a), _term((b - f) / 2, "√2"), _term(e, "", "i"), _term((b + f) / 2, "√2", "i")) if x]
        return " + ".join(parts).replace("+ -", "- ") or "0"

    def __repr__(self) -> str:
        return f"ExactArray(shape={self.shape}, order={self.order}, power={self.power})"


def _term(q: Fraction, root: str = "", unit: str = "") -> str:
    if not q:
        return ""
    top = f"{abs(q.numerator)}" if not root or abs(q.numerator) != 1 else ""
    body = f"{top}{root}" + (f"/{q.denominator}" if q.denominator != 1 else "")
    body = unit if unit and body == "1" else body + (f"·{unit}" if unit else "")
    return ("-" if q < 0 else "") + body


def _root(j: int, order: int) -> complex:
    if 4 * j > order:  # by symmetry, so that sums that are real come out real
        return -_root(order // 2 - j, order).conjugate()
    if 8 * j > order:
        z = _root(order // 4 - j, order)
        return complex(z.imag, z.real)
    if 8 * j == order:
        return complex(math.sqrt(0.5), math.sqrt(0.5))
    return complex(math.cos(2 * math.pi * j / order), math.sin(2 * math.pi * j / order))


def _top(a: np.ndarray) -> int:
    if not a.size:
        return 0
    return max(abs(int(a.max())), abs(int(a.min())))


def _times_two(a: np.ndarray, k: int) -> np.ndarray:
    if not k:
        return a
    if a.dtype != object and _top(a) << k >= _WIDE:
        a = a.astype(object)
    return a * (1 << k)


def _turn(a: np.ndarray, j: int) -> np.ndarray:
    """Times z^j; z^(order/2) is -1."""
    return a if not j else np.concatenate([-a[..., -j:], a[..., :-j]], -1)


def _short(a: np.ndarray, power: int) -> tuple[np.ndarray, int]:
    """Divide by two as often as all coefficients allow; back to machine integers when they fit."""
    if not (a != 0).any():
        return np.zeros(a.shape, np.int64), 0
    if a.dtype == object:
        all_bits = 0
        for x in a.reshape(-1).tolist():
            all_bits |= abs(x)
    else:
        all_bits = int(np.bitwise_or.reduce(np.abs(a), axis=None))
    k = (all_bits & -all_bits).bit_length() - 1
    if k:
        a, power = a // (1 << k) if a.dtype == object else a >> k, power - k
    if a.dtype == object and all_bits >> k < _WIDE:
        a = a.astype(np.int64)
    return a, power


# ------------------------------------------------------------------ constants and gates
def root(turn: Fraction | int) -> ExactArray:
    """exp(2πi · turn) for a turn whose denominator is a power of two."""
    t = Fraction(turn) % 1
    if t.denominator & (t.denominator - 1) or t.denominator > MAX_ORDER:
        raise ValidationError(f"the denominator of a turn must be a power of two up to {MAX_ORDER}")
    order = max(8, t.denominator)
    j, c = int(t * order), np.zeros(order // 2, np.int64)
    c[j % (order // 2)] = 1 if j < order // 2 else -1
    return ExactArray(c, 0, order)


def number(value: int | Fraction) -> ExactArray:
    q = Fraction(value)
    if q.denominator & (q.denominator - 1):
        raise ValidationError("only fractions with a power of two below the line")
    return ExactArray(np.array([q.numerator, 0, 0, 0], object), q.denominator.bit_length() - 1)


def cosine(turn: Fraction | int) -> ExactArray:
    return (root(turn) + root(-Fraction(turn))) * number(Fraction(1, 2))


def sine(turn: Fraction | int) -> ExactArray:
    return (root(turn) - root(-Fraction(turn))) * root(Fraction(-1, 4)) * number(Fraction(1, 2))


def constants() -> dict[str, ExactArray]:
    """The numbers that occur in the usual gates."""
    r = root(Fraction(1, 8)) + root(Fraction(-1, 8))
    return {"0": number(0), "1": number(1), "-1": number(-1), "1/2": number(Fraction(1, 2)), "i": root(Fraction(1, 4)), "√2": r, "1/√2": r * number(Fraction(1, 2)), "exp(iπ/4)": root(Fraction(1, 8)),
            "cos(π/8)": cosine(Fraction(1, 16)), "sin(π/8)": sine(Fraction(1, 16)), "√(2+√2)": cosine(Fraction(1, 16)) * number(2)}


def read_angle(value: Any, *, tolerance: float = 1e-12) -> Fraction:
    """The multiple of π that an angle stands for. A float is read as the nearest multiple of π/256 and refused if it is not that close."""
    if isinstance(value, Fraction):
        q = value
    else:
        x = float(value) / math.pi
        if not math.isfinite(x) or abs(x) > 1e6:
            raise ValidationError("an angle must be finite and below a million half turns")
        q = Fraction(round(x * 256), 256)
        if abs(float(q) - x) > tolerance * max(1.0, abs(x)):
            raise FeatureNotAvailableError(f"the angle {float(value)!r} is not a multiple of π/256; exact numbers cannot hold it")
    if q.denominator & (q.denominator - 1) or q.denominator > 256:
        raise FeatureNotAvailableError("an angle must be a multiple of π/256")
    return q


def _matrix(rows: Sequence[Sequence[ExactArray]]) -> ExactArray:
    n = max(x.order for r in rows for x in r)
    p = max(x.power for r in rows for x in r)
    return ExactArray(np.array([[_times_two(x.in_order(n).coef, p - x.in_order(n).power).tolist() for x in r] for r in rows], object), p, n)


def _diagonal(values: Sequence[ExactArray]) -> ExactArray:
    zero = number(0)
    return _matrix([[v if a == b else zero for b in range(len(values))] for a, v in enumerate(values)])


def _kron(a: ExactArray, b: ExactArray) -> ExactArray:
    (m, n), (p, q) = a.shape, b.shape
    x = ExactArray(a.coef[:, None, :, None], a.power, a.order) * ExactArray(b.coef[None, :, None, :], b.power, b.order)
    return ExactArray(x.coef.reshape(m * p, n * q, -1), x.power, x.order)


def _controlled(u: ExactArray, controls: int = 1) -> ExactArray:
    d, size = u.shape[0], u.shape[0] << controls
    out = np.zeros((size, size, u.order // 2), object)
    for k in range(size - d):
        out[k, k, 0] = 1 << max(u.power, 0)
    out[-d:, -d:] = _times_two(u.coef, max(-u.power, 0))
    return ExactArray(out, max(u.power, 0), u.order)


@lru_cache(maxsize=4096)
def exact_gate(name: str, angles: tuple[Fraction, ...] = (), wires: int = 1) -> ExactArray:
    """Matrix of a gate; ``angles`` are multiples of π. The first qubit is the highest bit, as everywhere in Sansqrit."""
    k = constants()
    o, e, i, r = k["0"], k["1"], k["i"], k["1/√2"]
    half = number(Fraction(1, 2))
    p, q = (e + i) * half, (e - i) * half
    fixed = {"I": lambda: _diagonal([e, e]), "X": lambda: _matrix([[o, e], [e, o]]), "Y": lambda: _matrix([[o, -i], [i, o]]), "Z": lambda: _diagonal([e, -e]), "H": lambda: _matrix([[r, r], [r, -r]]),
             "S": lambda: _diagonal([e, i]), "Sdg": lambda: _diagonal([e, -i]), "T": lambda: _diagonal([e, root(Fraction(1, 8))]), "Tdg": lambda: _diagonal([e, root(Fraction(-1, 8))]),
             "SX": lambda: _matrix([[p, q], [q, p]]), "SXdg": lambda: _matrix([[q, p], [p, q]]),
             "SWAP": lambda: _matrix([[e, o, o, o], [o, o, e, o], [o, e, o, o], [o, o, o, e]]), "iSWAP": lambda: _matrix([[e, o, o, o], [o, o, i, o], [o, i, o, o], [o, o, o, e]]),
             "SqrtSWAP": lambda: _matrix([[e, o, o, o], [o, p, q, o], [o, q, p, o], [o, o, o, e]]), "fSWAP": lambda: _matrix([[e, o, o, o], [o, o, e, o], [o, e, o, o], [o, o, o, -e]])}
    if name in fixed:
        return fixed[name]()
    of = {"CNOT": "X", "CZ": "Z", "CY": "Y", "CH": "H", "CSX": "SX", "Toffoli": "X", "CCZ": "Z", "MCX": "X", "MCZ": "Z", "CRx": "Rx", "CRy": "Ry", "CRz": "Rz", "CP": "Phase", "Fredkin": "SWAP"}
    if name in of:
        return _controlled(exact_gate(of[name], angles), {"Toffoli": 2, "CCZ": 2, "MCX": wires - 1, "MCZ": wires - 1}.get(name, 1))
    if name == "DCX":
        a = exact_gate("CNOT")
        s = exact_gate("SWAP")
        return s @ a @ s @ a
    cos, sin, turn = (lambda t: cosine(t / 4)), (lambda t: sine(t / 4)), (lambda t: root(t / 2))
    if name in {"Rx", "RXX", "RYY", "RZZ", "RZX", "Ry", "Rz", "MS", "ECR"}:
        words = {"Rx": "X", "Ry": "Y", "Rz": "Z", "RXX": "XX", "RYY": "YY", "RZZ": "ZZ", "RZX": "ZX", "MS": "XX", "ECR": "XX"}[name]
        if name == "ECR":  # (XI - YX)/√2, first qubit left
            return (_kron(exact_gate("X"), exact_gate("I")) - _kron(exact_gate("Y"), exact_gate("X"))) * r
        t = Fraction(1, 2) if name == "MS" else angles[0]
        w = exact_gate(words[0]) if len(words) == 1 else _kron(exact_gate(words[0]), exact_gate(words[1]))
        return _diagonal([cos(t)] * w.shape[0]) + w * (sin(t) * -i)
    if name in {"Phase", "U1"}:
        return _diagonal([e, turn(angles[0])])
    if name in {"U2", "U3", "CU"}:
        t, a, b = (Fraction(1, 2), *angles) if name == "U2" else angles
        u = _matrix([[cos(t), -(turn(b) * sin(t))], [turn(a) * sin(t), turn(a + b) * cos(t)]])
        return _controlled(u) if name == "CU" else u
    raise FeatureNotAvailableError(f"no exact matrix for {name}")


# ------------------------------------------------------------------ circuits
def _run(circuit: CircuitIR, start: ExactArray) -> ExactArray:
    n, x = circuit.n_qubits, start
    phase = read_angle(circuit.global_phase) if circuit.global_phase else Fraction(0)
    if phase:
        x = x * root(phase / 2)
    for i in circuit:
        if i.name == "barrier":
            continue
        if not i.is_gate or i.condition is not None or i.matrix is not None:
            raise FeatureNotAvailableError(f"{i.name} is not a named gate without condition")
        d = 1 << len(i.qubits)
        if d > 1024:
            raise ResourceLimitExceeded("gates on at most 10 qubits")
        g = exact_gate(i.name, tuple(read_angle(p) for p in i.params), len(i.qubits))
        x, g = x._with(g)
        c, h = x.coef.reshape((2,) * n + (-1, x.order // 2)), x.order // 2
        axes = [n - 1 - q for q in i.qubits]
        c = np.moveaxis(c, axes, range(len(axes)))
        kept = c.shape
        c = c.reshape(d, -1, h)
        if _top(c) * _top(g.coef) * h * d >= _WIDE:
            c = c.astype(object)
        out = np.zeros_like(c)
        for a, b, j in np.argwhere(g.coef != 0).tolist():
            out[a] += _turn(c[b], j) * int(g.coef[a, b, j])
        c = np.moveaxis(out.reshape(kept), range(len(axes)), axes)
        x = ExactArray(c.reshape(x.coef.shape), x.power + g.power, x.order)
    return x


def _room(circuit: CircuitIR, entries: int, max_entries: int) -> None:
    if not isinstance(circuit, CircuitIR):
        raise ValidationError("give a CircuitIR")
    if not circuit.is_bound():
        raise ValidationError("give every parameter a value first")
    if entries > max_entries:
        raise ResourceLimitExceeded(f"{entries} exact values, limit {max_entries}")


def exact_state(circuit: CircuitIR, *, max_entries: int = 1 << 16) -> ExactArray:
    """The state from |0...0>, without rounding."""
    _room(circuit, 1 << circuit.n_qubits, max_entries)
    start = np.zeros((1 << circuit.n_qubits, 4), np.int64)
    start[0, 0] = 1
    return _run(circuit, ExactArray(start))


def exact_unitary(circuit: CircuitIR, *, max_entries: int = 1 << 16) -> ExactArray:
    """The matrix of a circuit of gates, without rounding."""
    _room(circuit, 1 << 2 * circuit.n_qubits, max_entries)
    size = 1 << circuit.n_qubits
    start = np.zeros((size, size, 4), np.int64)
    start[np.arange(size), np.arange(size), 0] = 1
    return _run(circuit, ExactArray(start))


def exact_probabilities(state: ExactArray) -> ExactArray:
    return state * state.conj()


def exactly_equal(a: CircuitIR, b: CircuitIR, *, up_to_phase: bool = False, max_entries: int = 1 << 16) -> bool:
    """Do two circuits have the same matrix? Proved with integers; with ``up_to_phase`` a common factor of size one may differ."""
    if a.n_qubits != b.n_qubits:
        return False
    x, y = exact_unitary(a, max_entries=max_entries), exact_unitary(b, max_entries=max_entries)
    if not up_to_phase:
        return x == y
    at = np.argwhere((x.coef != 0).any(-1))[0]
    s, t = x[tuple(at)], y[tuple(at)]
    # x = f y with |f| = 1  <=>  x t = y s for one entry that is not zero, and |s| = |t|
    return bool(s * s.conj() == t * t.conj() and x * ExactArray(t.coef[None, None], t.power, t.order) == y * ExactArray(s.coef[None, None], s.power, s.order))


__all__ = ["ExactArray", "root", "number", "cosine", "sine", "constants", "read_angle", "exact_gate", "exact_state", "exact_unitary", "exact_probabilities", "exactly_equal"]
