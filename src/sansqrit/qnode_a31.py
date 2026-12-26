"""Quantum functions with derivatives: write a circuit as a Python function, call it with numbers, ask for its gradient.

    @qnode(2)
    def f(c, w, x):
        c.append("Ry", [0], [w[0] * x]).cx(0, 1).append("CRx", [0, 1], [np.sin(w[1])])
        return mean({1: "Z"})

    f(w, 0.3)                          # a number
    f.gradient(w, 0.3)                 # with respect to the first argument
    f.jacobian(w, 0.3, argument=1)     # with respect to x
    f.with_shots(1000, seed=1)(w, 0.3) # an estimate, and f....report(...) with standard errors

The function returns one of ``mean``, ``variance``, ``probabilities`` or ``results``, or a tuple of them. ``counts`` can be returned too
but has no derivative. Without shots the derivative is exact: one pass back through the circuit for each output. With shots every gate
is measured at shifted angles, two for simple rotations and four for controlled ones, and the errors are carried along.

Measurements, resets and gates that depend on earlier results are allowed: all branches are followed, and the derivative includes how
the chance of each branch changes. With a ``Var`` of ``autodiff_a28`` as argument the call gives a ``Var``, so a loss can contain
classical layers, loops and several quantum functions, and ``backward`` runs through all of them.
"""
from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .errors import FeatureNotAvailableError, ResourceLimitExceeded, ValidationError
from .quantum.circuit_ir import CircuitIR
from .quantum.parameters import Parameter, ParameterExpression


@dataclass(frozen=True)
class Output:
    kind: str
    observable: Any = None
    qubits: tuple[int, ...] = ()


def mean(observable: Any) -> Output:
    """Expectation value of a ``PauliSum`` or of a product such as ``{0: "Z", 2: "X"}``."""
    return Output("mean", observable)


def variance(observable: Any) -> Output:
    return Output("variance", observable)


def probabilities(qubits: Sequence[int]) -> Output:
    """Probabilities of all results of these qubits; the first one is the highest bit of the index."""
    return Output("probabilities", qubits=tuple(qubits))


def results(clbits: Sequence[int]) -> Output:
    """Probabilities of the results that measurements inside the circuit wrote to these classical bits; the first one is the highest."""
    return Output("results", qubits=tuple(clbits))


def counts() -> Output:
    return Output("counts")


@dataclass(frozen=True)
class Report:
    """``errors`` are standard errors, zero without shots. ``runs`` counts simulated or sampled circuits."""

    value: Any
    jacobian: Any
    value_errors: Any
    jacobian_errors: Any
    method: str
    runs: int
    shots: int


# Angles in units where all frequencies are 1 and 2 (controlled gates have half frequencies): shifts and weights of the exact rule.
_FOUR = [((2 * m - 1) * math.pi / 4 * 2, (-1) ** (m - 1) / (8 * math.sin((2 * m - 1) * math.pi / 8) ** 2) / 2) for m in range(1, 5)]
_TWO = [(math.pi / 2, 0.5), (-math.pi / 2, -0.5)]
# Every entry of a gate matrix is a sum of exp(ikθ/2) with k between -2 and 2, so 8 points give its derivative without error.
_POINTS = [(math.pi * j / 2, (-1) ** (j + 1) / 4 / math.tan(math.pi * j / 8) if j != 4 else 0.0) for j in range(1, 8)]


def shift_rule(name: str, parameters: int = 1) -> list[tuple[float, float]]:
    """Pairs (shift, weight) with dE/dθ = Σ weight · E(θ + shift), exact for every gate of this package."""
    from .quantum.matrices import SHIFT_RULE_GATES
    return list(_TWO if name in SHIFT_RULE_GATES and parameters == 1 else _FOUR)


def _matrix_derivative(name: str, params: Sequence[float], which: int, wires: int) -> np.ndarray:
    from .quantum.matrices import gate_matrix
    out: Any = 0
    for shift, weight in _POINTS:
        if weight:
            p = list(params)
            p[which] += shift
            out = out + weight * np.asarray(gate_matrix(name, tuple(p), wires))
    return out


def _paulis(o: Any, n: int):
    """A PauliSum, from a PauliSum or a mapping."""
    from .quantum.observables import PauliSum
    if isinstance(o, PauliSum):
        if o.n_qubits != n:
            raise ValidationError("the observable is for another number of qubits")
        return o
    if isinstance(o, Mapping) and o and all(type(q) is int and 0 <= q < n and p in {"I", "X", "Y", "Z"} for q, p in o.items()):
        return PauliSum(n, {"".join(o.get(q, "I") for q in reversed(range(n))): 1.0})
    raise ValidationError('the observable is a PauliSum or a mapping such as {0: "Z"}')


class QNode:
    """Made by ``qnode``. ``max_qubits`` protects against vectors that are too large."""

    def __init__(self, build: Callable[..., Any], qubits: int, *, shots: int | None = None, seed: int | None = None, max_qubits: int = 20, clbits: int = 0, max_branches: int = 256):
        if type(qubits) is not int or qubits < 1:
            raise ValidationError("a positive number of qubits is needed")
        if qubits > max_qubits:
            raise ResourceLimitExceeded(f"{qubits} qubits need {16 << qubits:,} bytes, the limit is {max_qubits} qubits")
        if type(clbits) is not int or clbits < 0 or type(max_branches) is not int or max_branches < 1:
            raise ValidationError("clbits and max_branches must be whole numbers")
        if shots is not None and (type(shots) is not int or shots < 2):
            raise ValidationError("at least two shots are needed")
        self.build, self.qubits, self.shots, self.seed, self.max_qubits, self.clbits, self.max_branches = build, qubits, shots, seed, max_qubits, clbits, max_branches
        functools.update_wrapper(self, build)

    def with_shots(self, shots: int | None, *, seed: int | None = None) -> "QNode":
        return QNode(self.build, self.qubits, shots=shots, seed=seed, max_qubits=self.max_qubits, clbits=self.clbits, max_branches=self.max_branches)

    # -------------------------------------------------------------- tracing
    def _trace(self, arguments: tuple, argument: int | None):
        """Build the circuit. The chosen argument is replaced by symbols of the same shape."""
        args, symbols, values = list(arguments), [], {}
        if argument is not None:
            if type(argument) is not int or not 0 <= argument < len(args):
                raise ValidationError("argument is the position of one argument after the circuit")
            a = np.asarray(args[argument], float)
            if not np.isfinite(a).all():
                raise ValidationError("arguments must be finite")
            symbols = [Parameter(f"a{k}") for k in range(a.size)]
            values = dict(zip(symbols, a.reshape(-1).tolist()))
            box = np.empty(a.shape, object)
            box.reshape(-1)[:] = symbols
            args[argument] = box if a.ndim else symbols[0]
        c = CircuitIR(self.qubits, self.clbits)
        try:
            out = self.build(c, *args)
        except TypeError as exc:
            if argument is not None and "ParameterExpression" in str(exc) + "Parameter":
                raise ValidationError(f"the circuit cannot be built with a variable argument ({exc}); conditions on it have no derivative") from exc
            raise
        many = isinstance(out, (tuple, list))
        outputs = tuple(out) if many else (out,)
        if not outputs or any(not isinstance(x, Output) for x in outputs):
            raise ValidationError("return mean(...), variance(...), probabilities(...), results(...) or counts(), or a tuple of them")
        for x in outputs:
            if x.kind in {"mean", "variance"}:
                _paulis(x.observable, self.qubits)
            size = self.qubits if x.kind == "probabilities" else c.n_clbits
            if x.kind in {"probabilities", "results"} and (not x.qubits or len(x.qubits) > 10 or len(set(x.qubits)) != len(x.qubits) or any(type(q) is not int or not 0 <= q < size for q in x.qubits)):
                raise ValidationError(f"{x.kind} need one to ten different " + ("qubits" if x.kind == "probabilities" else "classical bits"))
        self._check_branches(c)
        return c, outputs, many, symbols, values

    def _check_branches(self, c: CircuitIR) -> None:
        if any(not i.is_gate and i.name not in {"measure", "reset", "barrier"} for i in c):
            raise FeatureNotAvailableError("only gates, measurements, resets and conditions have a derivative")
        splits = sum(len(i.qubits) for i in c if i.name in {"measure", "reset"})
        if 1 << splits > self.max_branches:
            raise ResourceLimitExceeded(f"{splits} measurements and resets give 2^{splits} branches, {self.max_branches} are allowed")

    @staticmethod
    def _numbers(c: CircuitIR, values: Mapping[Any, float]) -> CircuitIR:
        return c.bind(dict(values)) if c.parameters else c

    # -------------------------------------------------------------- values
    def _walk(self, c: CircuitIR, outputs: Sequence[Output], uses: Sequence[tuple]) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Values of all outputs and their derivatives by every angle in ``uses``.

        Each output is a sum of <psi|M|psi> over the branches. Forward to the next measurement, both results after it, then back with
        M|psi>. In a branch whose chance is zero the derivative of a square is zero too, so it can be left out.
        """
        from .quantum.simulator import apply_matrix, instruction_matrix
        n = self.qubits
        by_gate: dict[int, list[tuple[int, int]]] = {}
        for a, (k, j, _) in enumerate(uses):
            by_gate.setdefault(k, []).append((a, j))
        steps = [(k, i, q, b) for k, i in enumerate(c.instructions) if i.name != "barrier" for q, b in (zip(i.qubits, i.clbits or [None] * len(i.qubits)) if i.name in {"measure", "reset"} else [(None, None)])]
        values, slopes, index = [np.zeros(_size(x)) for x in outputs], [np.zeros((_size(x), len(uses))) for x in outputs], np.arange(1 << n)

        def ends(psi, bits):
            out = []
            for v, x in zip(values, outputs):
                if x.kind == "all":
                    x.total += np.abs(psi) ** 2
                    many = []
                elif x.kind == "mean":
                    many = [_apply(_paulis(x.observable, n), psi)]
                elif x.kind == "probabilities":
                    at = _index(n, x.qubits)
                    many = [np.where(at == k, psi, 0) for k in range(1 << len(x.qubits))]
                else:
                    word = int("".join(str(bits[b]) for b in x.qubits), 2)
                    many = [psi if k == word else np.zeros_like(psi) for k in range(1 << len(x.qubits))]
                v += [np.vdot(psi, m).real for m in many]
                out.append(many)
            return out

        def go(at, psi, bits):
            done = []
            while at < len(steps):
                k, i, q, b = steps[at]
                if i.condition is not None and bits[i.condition[0]] != i.condition[1]:
                    at += 1
                    continue
                if not i.is_gate:
                    break
                u = np.asarray(instruction_matrix(i))
                psi = apply_matrix(psi, n, u, i.qubits)
                done.append((k, i, u))
                at += 1
            if at == len(steps):
                back = ends(psi, bits)
            else:
                back = [[np.zeros(1 << n, complex) for _ in range(len(v))] for v in values]
                for value in (0, 1):
                    here = (index >> q & 1) == value
                    part = np.where(here, psi, 0)
                    if np.vdot(part, part).real < 1e-32:
                        continue
                    flip = i.name == "reset" and value
                    after = go(at + 1, part[index ^ (1 << q)] if flip else part, bits if b is None else (*bits[:b], value, *bits[b + 1:]))
                    for to, new in zip(back, after):
                        for x, y in zip(to, new):
                            x += np.where(here, y[index ^ (1 << q)] if flip else y, 0)
            if not uses:
                return back
            for k, i, u in reversed(done):
                turn = u.conj().T
                psi = apply_matrix(psi, n, turn, i.qubits)
                for a, j in by_gate.get(k, ()):
                    d = apply_matrix(psi, n, _matrix_derivative(i.name, [float(p) for p in i.params], j, len(i.qubits)), i.qubits)
                    for g, many in zip(slopes, back):
                        g[:, a] += [2 * np.vdot(m, d).real for m in many]
                back = [[apply_matrix(m, n, turn, i.qubits) for m in many] for many in back]
            return back
        psi = np.zeros(1 << n, complex)
        psi[0] = 1
        go(0, psi, (0,) * c.n_clbits)
        return values, slopes

    def _values(self, c: CircuitIR, outputs: Sequence[Output], uses: Sequence[tuple]) -> tuple[list[Any], list[np.ndarray]]:
        """As ``_walk``, with variances from the means of A and of A times A, and single numbers without an axis."""
        plain: list[Output] = []
        for x in outputs:
            if x.kind == "variance":
                o = _paulis(x.observable, self.qubits)
                plain += [Output("mean", o), Output("mean", _square(o))]
            else:
                plain.append(x)
        v, g = self._walk(c, plain, uses)
        vals, slopes, k = [], [], 0
        for x in outputs:
            if x.kind == "variance":
                m = v[k][0]
                vals.append(float(v[k + 1][0] - m * m))
                slopes.append(g[k + 1][0] - 2 * m * g[k][0])
                k += 2
            else:
                vals.append(float(v[k][0]) if x.kind == "mean" else v[k])
                slopes.append(g[k][0] if x.kind == "mean" else g[k])
                k += 1
        return vals, slopes

    def _sampled(self, c: CircuitIR, x: Output, rng: np.random.Generator) -> tuple[Any, Any]:
        """Value and standard error from ``shots`` runs (for each group of Pauli products that can be measured together)."""
        n, shots = self.qubits, self.shots
        if x.kind in {"counts", "probabilities", "results"}:
            p = self._chances(c) if x.kind != "results" else self._walk(c, [x], ())[0][0]
            drawn = rng.multinomial(shots, np.clip(p, 0, None) / p.sum())
            if x.kind == "counts":
                return {format(int(k), f"0{n}b"): int(drawn[k]) for k in np.flatnonzero(drawn)}, None
            f = drawn / shots if x.kind == "results" else _marginal(drawn / shots, x.qubits)
            return f, np.sqrt(f * (1 - f) / (shots - 1))
        o = _paulis(x.observable, n)
        if x.kind == "variance":
            if len(o.terms) != 1:
                raise FeatureNotAvailableError("a variance from shots needs an observable with one product of Pauli operators")
            m, e = self._sampled(c, Output("mean", o), rng)
            f = next(iter(o.terms.values()))
            return (f * f - m * m) * shots / (shots - 1), 2 * abs(m) * e + e * e
        total, spread = 0.0, 0.0
        for group in o.qubitwise_commuting_groups():
            turned = CircuitIR(n, c.n_clbits, list(c.instructions), global_phase=c.global_phase)
            for q in range(n):
                kinds = {w[n - 1 - q] for w in group} - {"I", "Z"}
                if "Y" in kinds:
                    turned.append("Sdg", [q])
                if kinds:
                    turned.append("H", [q])
            p = self._chances(turned)
            drawn = rng.multinomial(shots, np.clip(p, 0, None) / p.sum())
            each = sum(o.terms[w] * _sign(n, sum(1 << n - 1 - k for k, y in enumerate(w) if y != "I")) for w in group)
            m = float(drawn @ each) / shots
            total += m
            spread += float(drawn @ (each - m) ** 2) / shots / (shots - 1)
        return total, math.sqrt(spread)

    def _chances(self, c: CircuitIR) -> np.ndarray:
        """Probabilities of all basis states at the end, over all branches."""
        if all(i.is_gate and i.condition is None or i.name == "barrier" for i in c):
            return np.abs(c.statevector()) ** 2
        total = np.zeros(1 << self.qubits)
        self._walk(c, [_Total(total)], ())
        return total

    def __call__(self, *arguments: Any) -> Any:
        from .autodiff_a28 import Var
        if any(isinstance(a, Var) for a in arguments):
            return self._as_var(arguments, Var)
        c, outputs, many, _, _ = self._trace(arguments, None)
        if self.shots is None:
            if any(x.kind == "counts" for x in outputs):
                raise ValidationError("counts need shots: f.with_shots(1000)")
            out = self._values(c, outputs, ())[0]
        else:
            rng = np.random.default_rng(self.seed)
            out = [self._sampled(c, x, rng)[0] for x in outputs]
        return tuple(out) if many else out[0]

    def _as_var(self, arguments: tuple, Var: Any) -> Any:
        """One node of a larger calculation, with one pass back for each argument that is a ``Var``."""
        plain = [a.value if isinstance(a, Var) else a for a in arguments]
        where = [k for k, a in enumerate(arguments) if isinstance(a, Var)]
        reports = [self.report(*plain, argument=k) for k in where]
        value = reports[0].value

        def node(v, slopes):
            return Var(v, tuple((arguments[k], lambda g, s=s: np.tensordot(g, s, np.ndim(v))) for k, s in zip(where, slopes)))
        if isinstance(value, tuple):
            return tuple(node(v, [r.jacobian[j] for r in reports]) for j, v in enumerate(value))
        return node(value, [r.jacobian for r in reports])

    def circuit(self, *arguments: Any) -> CircuitIR:
        return self._trace(arguments, None)[0]

    # -------------------------------------------------------------- derivatives
    def report(self, *arguments: Any, argument: int = 0) -> Report:
        """Value and derivative with their standard errors."""
        c, outputs, many, symbols, values = self._trace(arguments, argument)
        if any(x.kind == "counts" for x in outputs):
            raise FeatureNotAvailableError("counts have no derivative; use probabilities")
        shape = np.shape(arguments[argument])
        numbers = self._numbers(c, values)
        uses, chain = _chain(c, symbols, values)
        if self.shots is None:
            found = self._values(numbers, outputs, uses)
            parts = [(v, g, np.zeros(np.shape(v)) if np.ndim(v) else 0.0, np.zeros(g.shape), 0) for v, g in zip(*found)]
            parts[0] = (*parts[0][:4], 1 + sum(_size(x) for x in outputs))
        else:
            parts = [self._shifted(numbers, x, uses) for x in outputs]
        vals, slopes, errs, slope_errs, runs = [], [], [], [], 0
        for x, (v, g, ve, ge, r) in zip(outputs, parts):
            vals.append(v)
            errs.append(ve)
            slopes.append((g @ chain).reshape(np.shape(v) + shape))
            slope_errs.append(np.sqrt(ge ** 2 @ chain ** 2).reshape(np.shape(v) + shape))
            runs += r
        box = (lambda t: tuple(t)) if many else (lambda t: t[0])
        return Report(box(vals), box(slopes), box(errs), box(slope_errs), "one pass back for each output" if self.shots is None else "shifted angles", runs, self.shots or 0)

    def jacobian(self, *arguments: Any, argument: int = 0) -> Any:
        """Derivative of each output; its shape is the shape of the output followed by the shape of the argument."""
        return self.report(*arguments, argument=argument).jacobian

    def gradient(self, *arguments: Any, argument: int = 0) -> Any:
        """As ``jacobian``, for a function that returns one number."""
        r = self.report(*arguments, argument=argument)
        if isinstance(r.value, tuple) or np.ndim(r.value):
            raise ValidationError("the function returns several numbers; use jacobian")
        return r.jacobian if np.ndim(r.jacobian) else float(r.jacobian)

    def _shifted(self, c: CircuitIR, x: Output, uses: list) -> tuple[Any, np.ndarray, Any, np.ndarray, int]:
        from .quantum.circuit_ir import Instruction
        rng = np.random.default_rng(self.seed)
        v, ve = self._sampled(c, x, rng)
        if x.kind == "variance":  # d(<A²> - <A>²); for one Pauli product <A²> is constant
            _, g, _, ge, runs = self._shifted(c, Output("mean", x.observable), uses)
            m, me = self._sampled(c, Output("mean", x.observable), rng)
            return v, -2 * m * g, ve, 2 * np.sqrt((m * ge) ** 2 + (me * g) ** 2), runs + 2
        g, ge2, runs = np.zeros(np.shape(v) + (len(uses),)), np.zeros(np.shape(v) + (len(uses),)), 1
        for a, (k, j, _) in enumerate(uses):
            i = c.instructions[k]
            for shift, weight in shift_rule(i.name, len(i.params)):
                p = [float(q) for q in i.params]
                p[j] += shift
                moved = list(c.instructions)
                moved[k] = Instruction(i.name, i.qubits, tuple(p), i.clbits, i.condition, i.matrix, i.label)
                e, s = self._sampled(CircuitIR(c.n_qubits, c.n_clbits, moved, c.name, global_phase=c.global_phase), x, rng)
                g[..., a] += weight * np.asarray(e)
                ge2[..., a] += (weight * np.asarray(s)) ** 2
                runs += 1
        return v, g, ve, np.sqrt(ge2), runs


def _chain(c: CircuitIR, symbols: Sequence[Any], values: Mapping[Any, float]) -> tuple[list[tuple], np.ndarray]:
    """All angles that depend on the symbols, and the derivative of each angle by each symbol."""
    uses = [(k, j, p) for k, i in enumerate(c.instructions) for j, p in enumerate(i.params) if isinstance(p, ParameterExpression) and p.parameters]
    chain = np.zeros((len(uses), len(symbols)))
    place = {s: k for k, s in enumerate(symbols)}
    for a, (_, _, p) in enumerate(uses):
        for s in p.parameters:
            chain[a, place[s]] = float(p.diff(s).evaluate(values))
    if not np.isfinite(chain).all():
        raise ValidationError("an angle has no finite derivative at this point")
    return uses, chain


def circuit_slopes(circuit: Any, observable: Any, values: Sequence[float], *, max_qubits: int = 20, max_branches: int = 256) -> tuple[float, np.ndarray]:
    """Expectation value and its exact derivative by every parameter of a circuit, in the order of their names.

    The circuit may measure, reset and decide; the derivative covers all branches.
    """
    from .interop import as_ir
    c = as_ir(circuit)
    symbols = sorted(c.parameters, key=lambda p: p.name)
    x = np.asarray(values, float)
    if x.shape != (len(symbols),) or not np.isfinite(x).all():
        raise ValidationError(f"one finite number for each of {[p.name for p in symbols]} is needed")
    node = QNode(lambda c: None, c.n_qubits, clbits=c.n_clbits, max_qubits=max_qubits, max_branches=max_branches)
    node._check_branches(c)
    bound = dict(zip(symbols, x.tolist()))
    uses, chain = _chain(c, symbols, bound)
    v, g = node._values(node._numbers(c, bound), [mean(_paulis(observable, c.n_qubits))], uses)
    return v[0], g[0] @ chain


class _Total:
    """Collects the probabilities of all basis states at the end of every branch."""

    kind = "all"
    qubits = ()

    def __init__(self, total: np.ndarray):
        self.total = total


def _size(x: Any) -> int:
    return {"mean": 1, "variance": 2, "all": 0}.get(x.kind, 1 << len(x.qubits))


def _square(o: Any) -> Any:
    """A times A as a sum of Pauli products."""
    from .quantum.observables import PauliSum
    table = {("X", "Y"): ("Z", 1j), ("Y", "Z"): ("X", 1j), ("Z", "X"): ("Y", 1j), ("Y", "X"): ("Z", -1j), ("Z", "Y"): ("X", -1j), ("X", "Z"): ("Y", -1j)}
    if len(o.terms) > 2000:
        raise ResourceLimitExceeded("the variance needs the square of the observable; at most 2000 terms")
    out: dict[str, complex] = {}
    for a, f in o.terms.items():
        for b, g in o.terms.items():
            word, phase = [], 1 + 0j
            for x, y in zip(a, b):
                if x == y or "I" in (x, y):
                    word.append("I" if x == y else x if y == "I" else y)
                else:
                    letter, turn = table[x, y]
                    word.append(letter)
                    phase *= turn
            key = "".join(word)
            out[key] = out.get(key, 0) + f * g * phase
    return PauliSum(len(next(iter(o.terms))), {k: v.real for k, v in out.items() if abs(v) > 1e-15} or {"I" * o.n_qubits: 0.0})


def _sign(n: int, z: int) -> np.ndarray:
    sign, index = np.ones(1 << n), np.arange(1 << n)
    for q in range(n):
        if z >> q & 1:
            sign *= 1 - 2 * (index >> q & 1)
    return sign


def _index(n: int, qubits: Sequence[int]) -> np.ndarray:
    index, out = np.arange(1 << n), np.zeros(1 << n, np.int64)
    for q in qubits:
        out = out << 1 | index >> q & 1
    return out


def _marginal(p: np.ndarray, qubits: Sequence[int]) -> np.ndarray:
    return np.bincount(_index(len(p).bit_length() - 1, qubits), p, 1 << len(qubits))


def _apply(o: Any, psi: np.ndarray) -> np.ndarray:
    index, out = np.arange(len(psi)), np.zeros(len(psi), complex)
    for word, f in o.terms.items():
        n = len(word)
        x = sum(1 << n - 1 - k for k, p in enumerate(word) if p in "XY")
        z = sum(1 << n - 1 - k for k, p in enumerate(word) if p in "YZ")
        out[index ^ x] += f * 1j ** word.count("Y") * _sign(n, z) * psi
    return out


def qnode(qubits: int, *, clbits: int = 0, shots: int | None = None, seed: int | None = None, max_qubits: int = 20, max_branches: int = 256) -> Callable[[Callable[..., Any]], QNode]:
    """Decorator for ``def f(circuit, *arguments)``. Arguments are numbers or arrays; NumPy functions such as ``np.sin`` work on them."""
    return lambda build: QNode(build, qubits, shots=shots, seed=seed, max_qubits=max_qubits, clbits=clbits, max_branches=max_branches)


__all__ = ["Output", "mean", "variance", "probabilities", "results", "counts", "Report", "shift_rule", "QNode", "qnode", "circuit_slopes"]
