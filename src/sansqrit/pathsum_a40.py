"""Symbolic execution of circuits as sums over paths, and proofs of equality for all inputs at once.

    a, b = CircuitIR(3).ccx(0, 1, 2), my_decomposition
    prove_equal(a, b).status                           # "equal", "different" with an input that shows it, or "unknown"
    print(PathSum.of(circuit).describe())              # |x0 x1> -> 1/sqrt2 sum over y0 of exp(2 pi i (...)) |...>

A circuit maps |x> to a sum over y of exp(2 pi i phase(x, y)) |f(x, y)>. ``phase`` and ``f`` are polynomials in bits with exact
fractions, so nothing is rounded and named angles stay names. Three rules remove path variables. If none is left, the polynomial is
the answer for every input: two circuits on hundreds of qubits are compared without any vector.

The rules decide all pairs of Clifford circuits met so far and many with T gates, Toffoli gates and rotations, but not every pair:
then numbers are tried on a few inputs, and if they do not decide either, the status is "unknown", never a guess. Angles given as
floating point numbers are read as fractions of a turn with 2^-50 as the smallest step, and what is left of the phase at the end
counts as 0 below 2^-36 of a turn, so that sums of such angles compare equal. ``rounding`` says by how much gates without
an exact rule here were changed when they were taken apart.

Reference: https://arxiv.org/abs/1805.06908
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Iterable, Mapping

import numpy as np

from .errors import FeatureNotAvailableError, ResourceLimitExceeded, UnboundParameterError, ValidationError
from .quantum.circuit_ir import CircuitIR

HALF = Fraction(1, 2)
_STEP = 1 << 50
Bits = frozenset  # of masks: a polynomial over bits, the sum modulo 2 of products of variables; the mask 0 is the constant 1


def turns(angle: Any, *, near: float = 1e-14) -> dict[str, Fraction]:
    """An angle in units of 2 pi: {"": constant, name: factor of that parameter}. Only linear expressions can be used."""
    from .quantum import parameters as P

    def walk(e) -> dict[str, Fraction]:
        if isinstance(e, P.Parameter):
            return {f"{e.name}#{e.uid}": Fraction(1)}
        if isinstance(e, P._Const) or not isinstance(e, P.ParameterExpression):
            v = float(getattr(e, "value", e))
            if not math.isfinite(v):
                raise ValidationError("an angle is not a number")
            return {"": Fraction(v)}
        if e.op in ("+", "-"):
            a, b = walk(e.a), walk(e.b)
            return {k: a.get(k, Fraction(0)) + (b.get(k, Fraction(0)) if e.op == "+" else -b.get(k, Fraction(0))) for k in a | b}
        if e.op in ("*", "/"):
            a, b = walk(e.a), walk(e.b)
            if e.op == "*" and set(a) <= {""}:
                a, b = b, a
            if set(b) <= {""} and (e.op == "*" or b.get("")):
                f = b.get("", Fraction(0)) if e.op == "*" else 1 / b[""]
                return {k: v * f for k, v in a.items()}
        raise FeatureNotAvailableError(f"the angle {e!r} is not linear in its parameters")
    out = {}
    for k, v in walk(angle).items():
        if k:
            out[k] = v  # a factor of the parameter itself; the common 1/(2 pi) is added when values are put in
        else:
            t = float(v) / (2 * math.pi)
            usual = Fraction(round(t * 720720), 720720)  # multiples of pi/360360 cover the usual fractions of pi
            out[""] = usual if abs(float(usual) - t) < near * max(1.0, abs(t)) else Fraction(round(t * _STEP), _STEP)
    return {k: v for k, v in out.items() if v}


@dataclass
class PathSum:
    """|x> -> 2^(-roots/2) sum over the variables in ``inner`` of exp(2 pi i phase) |outputs>.

    The phase has two parts. ``phase`` gives products of variables a factor in eighths of a turn. ``angles`` gives whole bit
    polynomials the factor of a named or unusual angle; written out as products, a sum of 30 bits would have 2^30 terms.
    """

    n: int
    outputs: list[Bits]
    phase: dict[int, Fraction] = field(default_factory=dict)
    angles: dict[tuple[Bits, str], Fraction] = field(default_factory=dict)
    inner: list[int] = field(default_factory=list)
    roots: int = 0
    next: int = 0
    zero: bool = False
    max_terms: int = 200_000
    rounding: float = 0.0
    end: float = math.inf  # of time.monotonic()
    seen: dict[str, int] = field(default_factory=lambda: {"paths": 0, "terms": 0, "removed": 0})

    # ------------------------------------------------------------- building
    @classmethod
    def start(cls, n: int, *, clean: Iterable[int] = (), values: int | None = None, max_terms: int = 200_000) -> "PathSum":
        """One variable per qubit, except for the ``clean`` ones, which are 0. ``values`` fixes all of them."""
        clean = set(clean)
        if values is not None:
            return cls(n, [Bits({0}) if values >> q & 1 else Bits() for q in range(n)], next=n, max_terms=max_terms)
        return cls(n, [Bits() if q in clean else Bits({1 << q}) for q in range(n)], next=n, max_terms=max_terms)

    @classmethod
    def of(cls, circuit: Any, *, clean: Iterable[int] = (), values: int | None = None, reduce: bool = True, max_terms: int = 200_000) -> "PathSum":
        from .interop import as_ir
        c = as_ir(circuit)
        s = cls.start(c.n_qubits, clean=clean, values=values, max_terms=max_terms)
        s.run(c)
        return s.reduce() if reduce else s

    def _count(self) -> None:
        self.seen["paths"] = max(self.seen["paths"], len(self.inner))
        self.seen["terms"] = max(self.seen["terms"], len(self.phase) + len(self.angles))
        if len(self.phase) > self.max_terms:
            raise ResourceLimitExceeded(f"the phase has more than {self.max_terms} terms")
        if time.monotonic() > self.end:
            raise ResourceLimitExceeded("the time for this sum has run out")

    def _times(self, a: Bits, b: Bits) -> Bits:
        out: set[int] = set()
        if len(a) * len(b) > self.max_terms:
            raise ResourceLimitExceeded(f"a product of bits has more than {self.max_terms} terms")
        for x in a:
            for y in b:
                out ^= {x | y}
        return Bits(out)

    def _lift(self, f: Bits, modulus: int | None) -> dict[int, int]:
        """The polynomial over the integers with the values of ``f``: a xor b = a + b - 2ab. Multiples of ``modulus`` drop out."""
        total: dict[int, int] = {}
        for m in f:
            more = {m: 1}
            for k, v in total.items():
                more[k | m] = more.get(k | m, 0) - 2 * v
            for k, v in more.items():
                v += total.get(k, 0)
                if modulus:
                    v %= modulus
                if v:
                    total[k] = v
                else:
                    total.pop(k, None)
            if len(total) > self.max_terms:
                raise ResourceLimitExceeded(f"a phase has more than {self.max_terms} terms")
        return total

    def _add(self, m: int, v: Fraction) -> None:
        v = (v + self.phase.get(m, 0)) % 1
        if v:
            self.phase[m] = v
        else:
            self.phase.pop(m, None)

    def turn(self, angle: Mapping[str, Fraction], f: Bits, times: int = 0) -> None:
        """Phase ``angle`` where the bit ``f`` is 1; ``times`` is a mask of further variables that must be 1."""
        for name, a in angle.items():
            if not name and 8 % a.denominator == 0:
                for m, v in self._lift(f, a.denominator).items():
                    self._add(m | times, a * v)
                continue
            g = self._times(f, Bits({times})) if times else f
            if 0 in g:  # a (1 xor g) = a - a g
                g = g ^ Bits({0})
                self._angle(Bits({0}), name, a)
                a = -a
            self._angle(g, name, a)
        self._count()

    def _angle(self, f: Bits, name: str, a: Fraction) -> None:
        if not f:
            return
        a += self.angles.pop((f, name), 0)
        if not name:
            a %= 1
            if 8 % a.denominator == 0:
                for m, v in self._lift(f, a.denominator).items():
                    self._add(m, a * v)
                return
        if a:
            self.angles[(f, name)] = a

    def _hadamard(self, q: int) -> None:
        y = 1 << self.next
        self.inner.append(self.next)
        self.next += 1
        for m in self.outputs[q]:
            self._add(m | y, HALF)
        self.outputs[q] = Bits({y})
        self.roots += 1
        self._count()

    def run(self, circuit: CircuitIR) -> "PathSum":
        if circuit.n_qubits != self.n:
            raise ValidationError(f"the circuit has {circuit.n_qubits} qubits and the sum {self.n}")
        self.turn(turns(circuit.global_phase), Bits({0}))
        for k, i in enumerate(circuit):
            if i.name in ("barrier", "I"):
                continue
            if not i.is_gate or i.condition is not None:
                raise FeatureNotAvailableError(f"instruction {k} ({i.name}): only gates without conditions have a path sum here")
            self._gate(i.name, i.qubits, i)
        return self

    def _gate(self, name: str, q: tuple[int, ...], i: Any) -> None:
        f, fixed = self.outputs, {"Z": HALF, "S": HALF / 2, "Sdg": -HALF / 2, "T": HALF / 4, "Tdg": -HALF / 4}
        one = Bits({0})
        if name == "H":
            self._hadamard(q[0])
        elif name in fixed:
            self.turn({"": fixed[name] % 1}, f[q[0]])
        elif name in ("X", "CNOT", "Toffoli", "MCX"):
            f[q[-1]] ^= self._all(q[:-1])
        elif name in ("CZ", "CCZ", "MCZ"):
            self.turn({"": HALF}, self._all(q))
        elif name == "SWAP":
            f[q[0]], f[q[1]] = f[q[1]], f[q[0]]
        elif name == "Fredkin":
            c = self._times(f[q[0]], f[q[1]] ^ f[q[2]])
            f[q[1]], f[q[2]] = f[q[1]] ^ c, f[q[2]] ^ c
        elif name in ("Phase", "U1", "CP"):
            self.turn(turns(i.params[0]), self._all(q))
        elif name in ("Rz", "CRz", "RZZ"):
            a = turns(i.params[0])
            half = {k: -v / 2 for k, v in a.items()}
            self.turn(a, f[q[0]] ^ f[q[1]] if name == "RZZ" else self._all(q))
            self.turn(half, f[q[0]] if name == "CRz" else one)
        elif name == "CH":  # H is Z turned by pi/4 about Y
            for back in (True, False):
                self._gate("Ry", q[1:], _Angle((-math.pi / 4 if back else math.pi / 4,)))
                if back:
                    self._gate("CZ", q, i)
        elif name in ("iSWAP", "fSWAP"):
            if name == "iSWAP":
                self._gate("S", q[:1], i)
                self._gate("S", q[1:], i)
            self._gate("CZ", q, i)
            f[q[0]], f[q[1]] = f[q[1]], f[q[0]]
        elif name == "DCX":
            f[q[1]] ^= f[q[0]]
            f[q[0]] ^= f[q[1]]
        elif name in ("RZX", "CSX"):
            self._hadamard(q[1])
            self._gate("RZZ" if name == "RZX" else "CP", q, i if name == "RZX" else _Angle((math.pi / 2,)))
            self._hadamard(q[1])
        elif name in ("Rx", "CRx", "SX", "SXdg"):
            self._hadamard(q[-1])
            if name[0] == "S":
                self.turn({"": Fraction(1 if name == "SX" else 3, 4)}, f[q[0]])
            else:
                self._gate("Rz" if name == "Rx" else "CRz", q, i)
            self._hadamard(q[-1])
        elif name in ("Ry", "CRy"):
            self._gate("Sdg", q[-1:], i)
            self._gate(name.replace("y", "x"), q, i)
            self._gate("S", q[-1:], i)
        elif name == "Y":  # i X Z
            self._gate("Z", q, i)
            f[q[0]] ^= one
            self.turn({"": HALF / 2}, one)
        elif name == "CY":
            self._gate("Sdg", q[1:], i)
            f[q[1]] ^= f[q[0]]
            self._gate("S", q[1:], i)
        elif name in ("RXX", "RYY"):
            for w in q:
                self._gate("Sdg", (w,), i) if name == "RYY" else None
                self._hadamard(w)
            self._gate("RZZ", q, i)
            for w in q:
                self._hadamard(w)
                self._gate("S", (w,), i) if name == "RYY" else None
        elif name == "U3":
            theta, phi, lam = i.params
            for g, a in (("Phase", lam), ("Ry", theta), ("Phase", phi)):
                self._gate(g, q, _Angle((a,)))
        elif i.params and any(set(turns(p)) - {""} for p in i.params):
            raise UnboundParameterError(f"{name} with named angles has no path sum here; give the parameters values")
        else:
            from .qir_a29 import lower_gates
            small = lower_gates(CircuitIR(len(q)).append(name, range(len(q)), i.numeric_params(), matrix=i.matrix), {"Ry", "Rz", "CNOT", "X", "H", "S", "T"})
            self.turn(self._round(small.global_phase), one)
            for g in small:
                w = tuple(q[k] for k in g.qubits)
                if g.name == "Rz":
                    a = self._round(float(g.params[0]))
                    self.turn(a, f[w[0]])
                    self.turn({k: -v / 2 for k, v in a.items()}, one)
                elif g.name == "Ry":
                    a = self._round(float(g.params[0]))
                    self._gate("Sdg", w, g)
                    self._hadamard(w[0])
                    self.turn(a, f[w[0]])
                    self.turn({k: -v / 2 for k, v in a.items()}, one)
                    self._hadamard(w[0])
                    self._gate("S", w, g)
                else:
                    self._gate(g.name, w, g)

    def _round(self, angle: float) -> dict[str, Fraction]:
        a = turns(angle, near=1e-9)
        self.rounding += abs(float(a.get("", 0)) * 2 * math.pi - angle)
        return a

    def _all(self, q: Iterable[int]) -> Bits:
        out = Bits({0})
        for w in q:
            out = self._times(out, self.outputs[w])
        return out

    # ------------------------------------------------------------- rules
    def _replace(self, v: int, f: Bits) -> None:
        """Put the bit ``f`` in place of the variable v."""
        bit = 1 << v
        moved = [(m & ~bit, a) for m, a in self.phase.items() if m & bit]
        for m, _ in moved:
            del self.phase[m | bit]
        for m, a in moved:
            self.turn({"": a}, f, m)
        held = [(g, name, a) for (g, name), a in self.angles.items() if any(m & bit for m in g)]
        for g, name, _ in held:
            del self.angles[(g, name)]
        for g, name, a in held:
            self.turn({name: a}, Bits(m for m in g if not m & bit) ^ self._times(Bits(m & ~bit for m in g if m & bit), f))
        for q, g in enumerate(self.outputs):
            hit = Bits(m & ~bit for m in g if m & bit)
            if hit:
                self.outputs[q] = Bits(m for m in g if not m & bit) ^ self._times(hit, f)

    def reduce(self) -> "PathSum":
        """Remove path variables as long as a rule fits. Every rule keeps the operator exactly."""
        again = True
        while again and not self.zero:
            again = False
            shown = 0
            for g in self.outputs:
                for m in g:
                    shown |= m
            for g, _ in self.angles:
                for m in g:
                    shown |= m
            for v in sorted(self.inner, reverse=True):
                bit = 1 << v
                if shown & bit:
                    continue
                part = {m & ~bit: a for m, a in self.phase.items() if m & bit}
                rest = Bits(m for m, a in part.items() if a == HALF)
                odd = part.get(0, HALF)
                if len(rest) + (odd != HALF) != len(part) or odd not in (HALF, HALF / 2, 3 * HALF / 2):
                    continue
                if odd == HALF:  # sum over v of (-1)^(v rest) is 2 where rest = 0
                    if rest == {0}:
                        self.zero = True
                        break
                    if rest:
                        solo = [w for w in self.inner if w != v and 1 << w in rest and sum(m >> w & 1 for m in rest) == 1]
                        if not solo:
                            continue
                        w = min(solo, key=lambda w: sum(m >> w & 1 for m in self.phase))
                        self._drop(v)
                        self._replace(w, rest ^ {1 << w})
                        self.inner.remove(w)
                    else:
                        self._drop(v)
                    self.roots -= 2
                else:  # sum over v of i^v (-1)^(v rest) is sqrt2 exp(2 pi i (1/8 - rest/4))
                    self._drop(v)
                    sign = 1 if odd == HALF / 2 else -1
                    self.turn({"": Fraction(sign, 8) % 1}, Bits({0}))
                    self.turn({"": Fraction(-sign, 4) % 1}, rest)
                    self.roots -= 1
                self.seen["removed"] += 1
                again = True
                break
        return self

    def _drop(self, v: int) -> None:
        self.inner.remove(v)
        for m in [m for m in self.phase if m >> v & 1]:
            del self.phase[m]

    # ------------------------------------------------------------- answers
    def amplitude(self, output: int | str, *, max_paths: int = 22) -> "Amplitude":
        """<output| C |x>, for a sum whose inputs were fixed with ``values``. Exact up to the final addition of 2^k complex numbers."""
        if isinstance(output, str):
            if len(output) != self.n or set(output) - {"0", "1"}:
                raise ValidationError(f"give an outcome of {self.n} bits")
            output = int(output, 2)
        if not 0 <= output < 1 << self.n:
            raise ValidationError(f"give an outcome of {self.n} bits")
        used = 0
        for g in [self.phase, *(g for g, _ in self.angles), *self.outputs]:
            for m in g:
                used |= m
        if used & ((1 << self.n) - 1):
            raise ValidationError("fix the inputs first: PathSum.of(circuit, values=0)")
        s = PathSum(self.n, [], dict(self.phase), dict(self.angles), list(self.inner), self.roots, self.next, self.zero, self.max_terms, self.rounding, self.end, dict(self.seen))
        for q, f in enumerate(self.outputs):  # 1/2 sum over z of (-1)^(z (f + bit)) is 1 where f = bit
            z = 1 << s.next
            s.inner.append(s.next)
            s.next += 1
            s.roots += 2
            for m in f ^ (Bits({0}) if output >> q & 1 else Bits()):
                s._add(m | z, HALF)
        s.reduce()
        if s.zero:
            return Amplitude(())
        if len(s.inner) > max_paths:
            raise ResourceLimitExceeded(f"{len(s.inner)} path variables are left; at most {max_paths} are added up")
        place = {v: k for k, v in enumerate(s.inner)}
        x, sums = np.arange(1 << len(place)), {"": np.zeros(1 << len(place))}

        def on(m):  # where a product of variables is 1
            mask = sum(1 << place[v] for v in place if m >> v & 1)
            return x & mask == mask
        for m, a in s.phase.items():
            sums[""] += np.where(on(m), float(a), 0.0)
        for (g, name), a in s.angles.items():
            bits = np.zeros(len(x), bool)
            for m in g:
                bits ^= on(m)
            sums[name] = sums.get(name, 0.0) + np.where(bits, float(a), 0.0)
        names = sorted(set(sums) - {""})
        base = np.exp(2j * np.pi * sums[""]) * 2.0 ** (-s.roots / 2)
        if not names:
            return Amplitude(((complex(base.sum()), ()),))
        rows, where = np.unique(np.stack([sums[k] for k in names]), axis=1, return_inverse=True)
        parts = np.bincount(np.ravel(where), base.real) + 1j * np.bincount(np.ravel(where), base.imag)
        return Amplitude(tuple((complex(c), tuple((k, float(f)) for k, f in zip(names, col) if f)) for c, col in zip(parts, rows.T) if abs(c) > 1e-15))

    def describe(self) -> str:
        """The map as text."""
        def var(v):
            return f"x{v}" if v < self.n else f"y{v - self.n}"

        def mono(m):
            return " ".join(var(v) for v in range(m.bit_length()) if m >> v & 1) or "1"

        def number(a):
            return str(a) if a.denominator < 1 << 20 else f"{float(a):.6g}"
        order = lambda m: (m.bit_count(), m)  # noqa: E731
        parts = [f"{number(a)}{' ' + mono(m) if m else ''}" for m, a in sorted(self.phase.items(), key=lambda t: order(t[0]))]
        for (g, name), a in self.angles.items():
            bits = " + ".join(map(mono, sorted(g, key=order)))
            parts.append(f"{number(a)}{' ' + name.split('#')[0] + '/(2 pi)' if name else ''}{'' if g == {0} else f' [{bits}]'}")
        ket = ", ".join(" + ".join(map(mono, sorted(f, key=order))) or "0" for f in self.outputs)
        root = f"2^(-{self.roots}/2) " if self.roots else ""
        paths = f"sum over {' '.join(map(var, self.inner))} of " if self.inner else ""
        return f"|{', '.join(var(q) for q in range(self.n))}> -> {root}{paths}{'exp(2 pi i (' + ' + '.join(parts) + ')) ' if parts else ''}|{ket}>"


@dataclass(frozen=True)
class _Angle:
    params: tuple[Any, ...]


@dataclass(frozen=True)
class Amplitude:
    """A sum of c exp(i (f1 p1 + f2 p2 + ...)) with the named angles p."""

    terms: tuple[tuple[complex, tuple[tuple[str, float], ...]], ...]

    def value(self, values: Mapping[Any, float] | None = None) -> complex:
        """The number for given angles, by name or by Parameter."""
        given = {}
        for k, v in (values or {}).items():
            given[f"{k.name}#{k.uid}" if hasattr(k, "uid") else str(k)] = float(v)
        total = 0j
        for c, powers in self.terms:
            angle = 0.0
            for name, f in powers:
                v = given.get(name, given.get(name.split("#")[0]))
                if v is None:
                    raise UnboundParameterError(f"give a value for {name.split('#')[0]}")
                angle += f * v
            total += c * complex(math.cos(angle), math.sin(angle))
        return total


@dataclass(frozen=True)
class EqualityProof:
    """``status`` is "equal", "different" or "unknown". ``witness`` is an input for which the circuits differ.

    ``paths_left`` counts the path variables that no rule removed; -1 if the polynomials became too long.
    """

    status: str
    method: str  # "rules" or "diagrams": proved for all inputs and angles; "numbers": all inputs were computed; otherwise ""
    phase: float | None
    witness: dict[str, Any] | None
    paths_left: int
    rounding: float
    details: dict[str, Any]

    def __bool__(self) -> bool:
        return self.status == "equal"


def prove_equal(a: Any, b: Any, *, clean: Iterable[int] = (), up_to_phase: bool = True, max_terms: int = 200_000, seconds: float = 60.0) -> EqualityProof:
    """Compare two circuits for all inputs, and for all values of their named angles.

    Qubits in ``clean`` start as 0: the circuits must agree only there, so helper qubits can be named here. A difference that
    depends on named angles is a difference for almost all values, not for every single one.
    """
    from .interop import as_ir
    a, b, start, clean = as_ir(a), as_ir(b), time.perf_counter(), sorted(set(clean))
    if a.n_qubits != b.n_qubits:
        raise ValidationError(f"the circuits have {a.n_qubits} and {b.n_qubits} qubits")
    try:
        s = PathSum.start(a.n_qubits, clean=clean, max_terms=max_terms)
        s.end = time.monotonic() + seconds
        s.run(a).reduce().run(b.inverse()).reduce()
    except ResourceLimitExceeded as exc:
        return EqualityProof("unknown", "", None, None, -1, 0.0, {"reason": exc.message, "seconds": time.perf_counter() - start, "qubits": a.n_qubits})
    want = PathSum.start(a.n_qubits, clean=clean)
    status, method, witness, phase = "unknown", "", None, None
    if not s.inner:
        method, x = "rules", None
        wrong = next((q for q in range(s.n) if s.outputs[q] != want.outputs[q]), None)
        size = lambda m: (m.bit_count(), m)  # noqa: E731
        if wrong is not None:  # a product that contains no other one: with exactly its variables set, the polynomial is 1
            status, x, why = "different", min(s.outputs[wrong] ^ want.outputs[wrong], key=size), f"qubit {wrong}"
        else:
            try:
                left = _written_out(s)
                small = min((m for m, _ in left if m), key=size, default=None)
                status = "equal" if small is None else "different"
                if small is not None:
                    x, why = small, "the phase against that of the input 0"
                elif any(name for _, name in left):
                    phase, why = None, "the phase"
                else:
                    phase, why = float(left.get((0, ""), 0)) * 2 * math.pi, "the phase"
                if status == "equal" and left and not up_to_phase:
                    status, x = "different", 0
            except ResourceLimitExceeded:
                method = ""
        if x is not None:
            phase, witness = None, {"input": format(x, f"0{s.n}b"), "differs_in": why}
    elif not s.angles or all(not name for _, name in s.angles):
        status, method, phase, witness = _by_numbers(a, b, s.n, clean, up_to_phase, max_terms)
    return EqualityProof(status, method, phase, witness, len(s.inner), s.rounding, {**s.seen, "seconds": time.perf_counter() - start, "qubits": a.n_qubits})


def _written_out(s: PathSum) -> dict[tuple[int, str], Fraction]:
    """The whole phase as products of variables. This form is unique, so it is empty only for the phase 0."""
    out = {(m, ""): a for m, a in s.phase.items()}
    for (g, name), a in s.angles.items():
        for m, v in s._lift(g, None).items():
            v = out.get((m, name), 0) + a * v
            v = v if name else v % 1
            if v:
                out[(m, name)] = v
            else:
                out.pop((m, name), None)
    return {k: v for k, v in out.items() if k[1] or min(v, 1 - v) > Fraction(1, 1 << 36)}  # rounded angles add up to less than this


def _by_numbers(a: CircuitIR, b: CircuitIR, n: int, clean: list[int], up_to_phase: bool, max_terms: int) -> tuple[str, str, float | None, dict[str, Any] | None]:
    """<x| b^-1 a |x> has absolute value 1 and the same phase for all x exactly if the circuits are equal."""
    free = [q for q in range(n) if q not in clean]
    every = len(free) <= 7
    rng = np.random.default_rng(0)
    first, both = None, a.copy().compose(b.inverse())
    for k in range(1 << len(free) if every else 8):
        x = sum(1 << q for j, q in enumerate(free) if (k >> j & 1 if every else k and rng.random() < 0.5))
        try:
            v = PathSum.of(both, values=x, max_terms=max_terms).amplitude(x, max_paths=18).value()
        except ResourceLimitExceeded:
            return "unknown", "", None, None
        first = v if first is None else first
        if abs(abs(v) - 1) > 1e-7 or abs(v - first) > 1e-7 or not up_to_phase and abs(v - 1) > 1e-7:
            why = "the state" if abs(abs(v) - 1) > 1e-7 else "the phase against that of the input 0" if abs(v - first) > 1e-7 else "the phase"
            return "different", "numbers", None, {"input": format(x, f"0{n}b"), "differs_in": why}
    return ("equal", "numbers", math.atan2(first.imag, first.real), None) if every else ("unknown", "", None, None)


__all__ = ["Amplitude", "EqualityProof", "PathSum", "prove_equal", "turns"]
