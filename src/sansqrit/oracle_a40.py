"""Oracles from formulas: write the question, get a circuit whose helper wires are clean.

    o = Oracle("a + b = 9 && a < b", a=3, b=3)
    o.bit().circuit                      # |a b>|y>|0>  ->  |a b>|y xor f>|0>
    o.phase().circuit                    # |a b>|0>     ->  (-1)^f |a b>|0>, by phase kickback
    o.check()                            # truth table, helper wires and signs for every input
    o.search().probabilities()           # Grover's search with the best number of rounds

    a, b = Var("a", 3), Var("b", 3)
    Oracle((a + b == 9) & (a < b))       # the same in Python

Phase kickback: the output qubit starts as |0> - |1>. Flipping it turns its sign, so the value of f becomes a sign of the input, and
the output qubit is as before. ``method="direct"`` puts a Z gate between computing and clearing f instead, without a further qubit
in superposition; both are compared in ``check``.

Operators are those of ``reversible_lang_a40``. Here every step has enough bits for the largest sum or product, so 3-bit numbers can
add up to 9. A difference below 0 wraps around, like unsigned numbers do.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from .errors import ResourceLimitExceeded, ValidationError
from .quantum.circuit_ir import CircuitIR
from .reversible_lang_a40 import MAX_WIDTH, ReversibleProgram, _Parser, names, run_bits, show, value, _check_size

MAX_TABLE = 20
_OUT = "result_"


@dataclass(frozen=True, eq=False)
class Expr:
    """A formula made in Python. ``&`` and ``|`` work bit by bit; comparisons give 0 or 1, so they join those as "and" and "or"."""

    tree: tuple
    widths: Mapping[str, int] = field(default_factory=dict)

    def _with(self, op: str, other: Any, turned: bool = False) -> "Expr":
        if type(other) is bool or not isinstance(other, (int, Expr)) or isinstance(other, int) and other < 0:
            raise ValidationError("formulas take variables and whole numbers from 0 on")
        o = other if isinstance(other, Expr) else Expr(("num", other))
        for x in self.widths.keys() & o.widths.keys():
            if self.widths[x] != o.widths[x]:
                raise ValidationError(f"{x} has two widths")
        a, b = (o, self) if turned else (self, o)
        return Expr((op, a.tree, b.tree), {**self.widths, **o.widths})

    def __add__(self, o): return self._with("+", o)
    def __radd__(self, o): return self._with("+", o, True)
    def __sub__(self, o): return self._with("-", o)
    def __rsub__(self, o): return self._with("-", o, True)
    def __mul__(self, o): return self._with("*", o)
    def __rmul__(self, o): return self._with("*", o, True)
    def __and__(self, o): return self._with("&", o)
    def __rand__(self, o): return self._with("&", o, True)
    def __or__(self, o): return self._with("|", o)
    def __ror__(self, o): return self._with("|", o, True)
    def __xor__(self, o): return self._with("^", o)
    def __rxor__(self, o): return self._with("^", o, True)
    def __eq__(self, o): return self._with("=", o)  # type: ignore[override]
    def __ne__(self, o): return self._with("!=", o)  # type: ignore[override]
    def __lt__(self, o): return self._with("<", o)
    def __le__(self, o): return self._with("<=", o)
    def __gt__(self, o): return self._with(">", o)
    def __ge__(self, o): return self._with(">=", o)

    def __invert__(self) -> "Expr":
        """Not true. For the opposite of every bit subtract from the largest number."""
        return Expr(("!", self.tree), self.widths)

    def __lshift__(self, k: int): return self._shift("<<", k)
    def __rshift__(self, k: int): return self._shift(">>", k)

    def _shift(self, op: str, k: int) -> "Expr":
        if type(k) is not int or not 0 <= k <= MAX_WIDTH:
            raise ValidationError("shift by a fixed whole number")
        return Expr((op, self.tree, ("num", k)), self.widths)

    def __getitem__(self, k: int) -> "Expr":
        if self.tree[0] != "var" or type(k) is not int or not 0 <= k < self.widths[self.tree[1]]:
            raise ValidationError("only a variable has bits, numbered from 0")
        return Expr(("bit", self.tree[1], k), self.widths)

    __hash__ = None  # type: ignore[assignment]

    def __bool__(self) -> bool:
        raise ValidationError("a formula has no value yet; use & , | and ~ in place of and, or, not, and compare two things at a time")

    def __str__(self) -> str:
        return show(self.tree)


def Var(name: str, width: int) -> Expr:
    """An unsigned number with this many bits."""
    if type(width) is not int or not 1 <= width <= MAX_WIDTH:
        raise ValidationError(f"a variable has 1 to {MAX_WIDTH} bits")
    p = _Parser(name)
    if p.name() != name or p.see():
        raise ValidationError(f"{name!r} is no name")
    return Expr(("var", name), {name: width})


def _largest(e: tuple, widths: Mapping[str, int]) -> tuple[int, int]:
    """The largest value, and the bits needed on the way to it."""
    kind = e[0]
    if kind == "num":
        return e[1], max(1, e[1].bit_length())
    if kind == "var":
        return (1 << widths[e[1]]) - 1, widths[e[1]]
    if kind == "bit":
        return 1, 1
    a, wa = _largest(e[1], widths)
    if kind == "!":
        return 1, wa
    if kind == "~":
        return (1 << max(wa, a.bit_length())) - 1, wa
    if kind in ("<<", ">>"):
        top = a << e[2][1] if kind == "<<" else a >> e[2][1]
        return top, max(wa, top.bit_length())
    b, wb = _largest(e[2], widths)
    if kind in ("+", "*", "&", "|", "^", "-"):
        top = {"+": a + b, "*": a * b, "&": min(a, b)}.get(kind, (1 << max(a.bit_length(), b.bit_length())) - 1)
        return top, max(wa, wb, top.bit_length())
    return 1, max(wa, wb)


@dataclass(frozen=True)
class OracleCircuit:
    """``wires`` names the qubits of each variable, bit 0 first. ``output`` is None for a sign without an output qubit."""

    circuit: CircuitIR
    wires: dict[str, tuple[int, ...]]
    output: int | None
    helpers: tuple[int, ...]
    report: dict[str, Any]


class Oracle:
    """A yes-or-no question about unsigned numbers. It is true where the formula is not 0."""

    def __init__(self, formula: "str | Expr", *, width: int | None = None, **widths: int):
        if isinstance(formula, Expr):
            if widths:
                raise ValidationError("the variables of this formula have their widths already")
            self.tree, self.widths = formula.tree, dict(formula.widths)
        else:
            p = _Parser(formula)
            self.tree = p.expression()
            if p.see():
                raise p.fail(f"{p.see()} does not belong here")
            self.widths = dict(widths)
        _check_size(self.tree)
        if not self.widths:
            raise ValidationError("name the variables and their bits: Oracle('a < 3', a=4)")
        if any(type(w) is not int or not 1 <= w <= MAX_WIDTH for w in self.widths.values()) or names(self.tree) - set(self.widths):
            missing = sorted(names(self.tree) - set(self.widths))
            raise ValidationError(f"no width for {', '.join(missing)}" if missing else f"a variable has 1 to {MAX_WIDTH} bits")
        need = max([_largest(self.tree, self.widths)[1], *self.widths.values()])
        self.width = need if width is None else width
        if self.width > MAX_WIDTH:
            raise ResourceLimitExceeded(f"this formula needs {need} bits; at most {MAX_WIDTH} are possible")
        self._program = ReversibleProgram(f"var {', '.join(f'{x}:{w}' for x, w in self.widths.items())}, {_OUT}:1\nprocedure main\n{_OUT} ^= ({show(self.tree)}) != 0\nend", width=self.width)

    def __str__(self) -> str:
        return show(self.tree)

    @property
    def n(self) -> int:
        """The number of input bits."""
        return sum(self.widths.values())

    # ------------------------------------------------------------- without circuits
    def value(self, **values: int) -> bool:
        if set(values) != set(self.widths) or any(type(v) is not int or not 0 <= v < 1 << self.widths[x] for x, v in values.items()):
            raise ValidationError(f"give values for {', '.join(self.widths)} within their bits")
        return bool(value(self.tree, values, self.width))

    def split(self, x: Any) -> dict[str, Any]:
        """The values of the variables in one number that has all input bits; the first variable has the lowest ones."""
        out, at = {}, 0
        for name, w in self.widths.items():
            out[name] = x >> at & (1 << w) - 1
            at += w
        return out

    def truth(self) -> np.ndarray:
        """The answer for every input."""
        if self.n > MAX_TABLE:
            raise ResourceLimitExceeded(f"a table for {self.n} bits is too long; at most {MAX_TABLE}")
        x = np.arange(1 << self.n, dtype=object if 2 * self.width > 62 else np.int64)
        return np.broadcast_to(np.asarray(value(self.tree, self.split(x), self.width) != 0, bool), x.shape).copy()

    # ------------------------------------------------------------- circuits
    def bit(self, *, strategy: str = "auto") -> OracleCircuit:
        """Flip an output qubit where the answer is yes."""
        c = self._program.compile(strategy=strategy)
        wires = {x: q for x, q in c.wires.items() if x != _OUT}
        return OracleCircuit(c.circuit, wires, c.wires[_OUT][0], c.helpers, c.report)

    def phase(self, *, method: str = "kickback", strategy: str = "auto") -> OracleCircuit:
        """Turn the sign where the answer is yes. All further qubits start and end as 0."""
        if method not in ("kickback", "direct"):
            raise ValidationError("method must be kickback or direct")
        b = self.bit(strategy=strategy)
        y = b.output
        if method == "kickback":
            c = CircuitIR(b.circuit.n_qubits).x(y).h(y).compose(b.circuit).h(y).x(y)
        else:
            c = b.circuit.copy().z(y).compose(b.circuit.inverse())
        return OracleCircuit(c, b.wires, None, tuple(sorted((*b.helpers, y))), {**b.report, "gates": len(c), "depth": c.depth(), "method": method})

    def check(self, *, strategy: str = "auto") -> dict[str, Any]:
        """Compare the circuits with the formula on every input: output, unchanged inputs, clean helpers, and signs.

        The kickback circuit has Hadamard gates, so it is compared with the direct one by a proof for all inputs.
        """
        from .pathsum_a40 import prove_equal
        truth = self.truth()
        x = np.arange(1 << self.n)
        out: dict[str, Any] = {"inputs": len(x), "yes": int(truth.sum())}
        b, d = self.bit(strategy=strategy), self.phase(method="direct", strategy=strategy)
        order = [q for name in self.widths for q in b.wires[name]]
        for start in (0, 1):
            bits = [np.zeros(len(x), bool) for _ in range(b.circuit.n_qubits)]
            for k, q in enumerate(order):
                bits[q] = (x >> k & 1).astype(bool)
            bits[b.output] = np.full(len(x), bool(start))
            end, turn = run_bits(b.circuit, bits)
            out["output"] = out.get("output", True) and bool(np.array_equal(end[b.output], truth ^ bool(start)))
            out["inputs kept"] = out.get("inputs kept", True) and all(np.array_equal(end[q], bits[q]) for q in order)
            out["helpers clean"] = out.get("helpers clean", True) and not any(end[q].any() for q in b.helpers) and not turn.any()
        bits[b.output] = np.zeros(len(x), bool)
        end, turn = run_bits(d.circuit, bits)
        out["signs"] = bool(np.allclose(turn, truth * 0.5)) and all(np.array_equal(end[q], bits[q]) for q in range(d.circuit.n_qubits))
        p = prove_equal(self.phase(strategy=strategy).circuit, d.circuit, clean=d.helpers, up_to_phase=False)
        out["kickback"] = p.status
        out["correct"] = out["output"] and out["inputs kept"] and out["helpers clean"] and out["signs"] and p.status != "different"
        return out

    # ------------------------------------------------------------- algorithms
    def fourier_sample(self) -> CircuitIR:
        """H, sign, H, and measure the inputs. For f(x) = s.x the result is s at once (Bernstein and Vazirani); for a constant f it is 0,
        and for one that is true for exactly half of the inputs never 0 (Deutsch and Jozsa)."""
        o = self.phase()
        order = [q for x in self.widths for q in o.wires[x]]
        c = CircuitIR(o.circuit.n_qubits, len(order))
        for q in order:
            c.h(q)
        c = c.compose(o.circuit)
        for q in order:
            c.h(q)
        return c.measure(order, range(len(order)))

    def search(self, *, rounds: int | None = None, solutions: int | None = None) -> "Search":
        """Grover's search. The best number of rounds needs the number of solutions; it is counted for up to 20 input bits."""
        size = 1 << self.n
        if solutions is None and rounds is None:
            solutions = int(self.truth().sum())
        if solutions is not None and not 0 <= solutions <= size:
            raise ValidationError("the number of solutions does not fit to the inputs")
        if rounds is None:
            rounds = 0 if not solutions else max(0, round(math.pi / (4 * math.asin(math.sqrt(solutions / size))) - 0.5))
        o = self.phase(method="direct")
        order = [q for x in self.widths for q in o.wires[x]]
        c = CircuitIR(o.circuit.n_qubits, len(order))
        for q in order:
            c.h(q)
        for _ in range(rounds):
            c = c.compose(o.circuit)
            for q in order:
                c.h(q).x(q)
            c.mcz(order) if len(order) > 1 else c.z(order[0])
            for q in order:
                c.x(q).h(q)
        c.measure(order, range(len(order)))
        want = None if solutions is None else math.sin((2 * rounds + 1) * math.asin(math.sqrt(solutions / size))) ** 2
        return Search(self, c, rounds, solutions, want, o)


@dataclass(frozen=True)
class Search:
    """``success`` is the probability to measure a solution, from the formula of the algorithm."""

    oracle: Oracle
    circuit: CircuitIR
    rounds: int
    solutions: int | None
    success: float | None
    sign: OracleCircuit

    def probabilities(self, *, max_inputs: int = 16) -> dict[str, Any]:
        """Simulate, and add up the outcomes that satisfy the formula.

        The gates of the oracle map bit patterns to bit patterns with a sign, so they are followed exactly on bits, with all helper
        wires, for every input. Only the inputs need a vector.
        """
        from .quantum.simulator import plain_evolution
        n = self.oracle.n
        if n > max_inputs:
            raise ResourceLimitExceeded(f"{n} input bits; at most {max_inputs} are simulated here")
        x, order = np.arange(1 << n), [q for v in self.oracle.widths for q in self.sign.wires[v]]
        bits = [np.zeros(len(x), bool) for _ in range(self.sign.circuit.n_qubits)]
        for k, q in enumerate(order):
            bits[q] = (x >> k & 1).astype(bool)
        end, turn = run_bits(self.sign.circuit, bits)
        if not all(np.array_equal(a, b) for a, b in zip(end, bits)):
            raise ValidationError("the oracle does not return its wires as they were")
        place, spread = {q: k for k, q in enumerate(order)}, CircuitIR(n)
        body = self.circuit.instructions[len(order):]
        step = len(self.sign.circuit.instructions)
        for i in body[step:step + 4 * n + 1] if self.rounds else ():  # what follows the oracle in each round
            spread.append(i.name, [place[q] for q in i.qubits], i.params)
        psi = np.full(1 << n, 2.0 ** (-n / 2), complex)
        for _ in range(self.rounds):
            psi = plain_evolution(spread, psi * np.exp(2j * np.pi * turn))
        got = abs(psi) ** 2
        best = np.argsort(-got, kind="stable")[:5]
        return {"success": float(got[self.oracle.truth()].sum()), "expected": self.success, "best": [{**{k: int(v) for k, v in self.oracle.split(int(b)).items()}, "probability": float(got[b])} for b in best]}


def table_oracle(bits: Sequence[int]) -> CircuitIR:
    """Flip the last qubit where a truth table has a 1, with one gate per product in the sum of products modulo 2 and no helpers."""
    t = np.asarray(bits)
    n = int(math.log2(len(t))) if len(t) else 0
    if t.ndim != 1 or 1 << n != len(t) or not 1 <= n <= 12 or not np.isin(t, (0, 1)).all():
        raise ValidationError("a table has 2, 4, 8, ... up to 4096 entries, each 0 or 1")
    a = t.astype(bool).copy()
    x = np.arange(len(a))
    for k in range(n):
        high = (x >> k & 1).astype(bool)
        a[high] ^= a[~high]
    c = CircuitIR(n + 1)
    for m in map(int, np.flatnonzero(a)):
        controls = [k for k in range(n) if m >> k & 1]
        c.append(("X", "CNOT", "Toffoli", "MCX")[min(len(controls), 3)], [*controls, n])
    return c


__all__ = ["Expr", "Oracle", "OracleCircuit", "Search", "Var", "table_oracle"]
