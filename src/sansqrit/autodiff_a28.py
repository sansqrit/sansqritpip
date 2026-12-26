"""Reverse derivatives for NumPy arrays, also complex ones, and quantum models as one more operation.

``Var`` records what is calculated; ``backward`` then gives the derivative of one real number by every input. For a complex
input z = a + ib the result is dL/da + i dL/db, so a step against it always goes downhill (PyTorch has the same convention;
JAX returns the conjugate). ``quantum`` puts a model of ``learn_a24`` into such a calculation: classical layers before and
after it, trained inputs, kernels and hybrid networks need no code of their own.
"""
from __future__ import annotations

import math
from typing import Any, Callable, Sequence

import numpy as np

from .errors import ResourceLimitExceeded, ValidationError
from .learn_a24 import _GATES, Model, _turn


def _fit(g, like):
    """Undo broadcasting, and drop the imaginary part if the input was real."""
    while g.ndim > like.ndim:
        g = g.sum(0)
    for k, n in enumerate(like.shape):
        if n == 1 and g.shape[k] != 1:
            g = g.sum(k, keepdims=True)
    return g if np.iscomplexobj(like) else g.real


class Var:
    """An array in a calculation. ``grad`` is set by ``backward``."""

    __array_ufunc__ = None  # NumPy leaves operators with a Var to this class
    __slots__ = ("value", "grad", "_from")

    def __init__(self, value, _from=()):
        self.value = np.asarray(value)
        if self.value.dtype.kind not in "fc":
            self.value = self.value.astype(float)
        self.grad = None
        self._from = _from  # pairs of an input and the function that turns the derivative of this into the derivative of the input

    shape = property(lambda self: self.value.shape)

    def __repr__(self):
        return f"Var({self.value!r})"

    def __len__(self):
        return len(self.value)

    def backward(self) -> None:
        if self.value.size != 1 or np.iscomplexobj(self.value):
            raise ValidationError("backward starts from one real number")
        order, seen, stack = [], set(), [(self, False)]
        while stack:  # no recursion: long sequences make deep graphs
            v, done = stack.pop()
            if done:
                order.append(v)
            elif id(v) not in seen:
                seen.add(id(v))
                stack.append((v, True))
                stack += [(p, False) for p, _ in v._from]
        for v in order:
            v.grad = None
        self.grad = np.ones_like(self.value)
        for v in reversed(order):
            if v.grad is None:
                continue
            for p, f in v._from:
                g = _fit(np.asarray(f(v.grad)), p.value)
                p.grad = g if p.grad is None else p.grad + g

    def __add__(self, o):
        o = _var(o)
        return Var(self.value + o.value, ((self, lambda g: g), (o, lambda g: g)))

    __radd__ = __add__

    def __neg__(self):
        return Var(-self.value, ((self, lambda g: -g),))

    def __sub__(self, o):
        return self + -_var(o)

    def __rsub__(self, o):
        return _var(o) + -self

    def __mul__(self, o):
        o = _var(o)
        a, b = self.value, o.value
        return Var(a * b, ((self, lambda g: g * b.conj()), (o, lambda g: g * a.conj())))

    __rmul__ = __mul__

    def __truediv__(self, o):
        return self * _var(o) ** -1

    def __rtruediv__(self, o):
        return _var(o) * self ** -1

    def __pow__(self, k):
        if not isinstance(k, (int, float)):
            raise ValidationError("the exponent must be a number")
        a = self.value
        return Var(a ** k, ((self, lambda g: g * np.conj(k * a ** (k - 1)) if k != 0 else 0 * g),))

    def __matmul__(self, o):
        o = _var(o)
        a, b = self.value, o.value
        if a.ndim < 2 or b.ndim < 2:
            raise ValidationError("@ needs arrays with at least two axes")
        t = lambda m: m.conj().swapaxes(-1, -2)
        return Var(a @ b, ((self, lambda g: g @ t(b)), (o, lambda g: t(a) @ g)))

    def __rmatmul__(self, o):
        return _var(o) @ self

    def __getitem__(self, k):
        a = self.value

        def back(g):
            out = np.zeros(a.shape, g.dtype)
            np.add.at(out, k, g)
            return out
        return Var(a[k], ((self, back),))

    def reshape(self, *shape):
        old = self.value.shape
        return Var(self.value.reshape(*shape), ((self, lambda g: g.reshape(old)),))

    def swapaxes(self, a, b):
        return Var(self.value.swapaxes(a, b), ((self, lambda g: g.swapaxes(a, b)),))

    def sum(self, axis=None):
        a = self.value
        return Var(a.sum(axis), ((self, lambda g: np.broadcast_to(g if axis is None else np.expand_dims(g, axis), a.shape)),))

    def mean(self, axis=None):
        return self.sum(axis) * (1 / (self.value.size if axis is None else self.value.shape[axis]))

    def conj(self):
        return Var(self.value.conj(), ((self, lambda g: g.conj()),))

    @property
    def real(self):
        return Var(self.value.real, ((self, lambda g: g),))

    def abs2(self):
        a = self.value
        return Var(a.real ** 2 + a.imag ** 2, ((self, lambda g: 2 * g * a),))


def _var(x) -> Var:
    return x if isinstance(x, Var) else Var(x)


def _elementwise(f, slope):
    def g(x):
        x = _var(x)
        y = f(x.value)
        return Var(y, ((x, lambda g: g * np.conj(slope(x.value, y))),))
    return g


exp = _elementwise(np.exp, lambda x, y: y)
log = _elementwise(np.log, lambda x, y: 1 / x)
sin = _elementwise(np.sin, lambda x, y: np.cos(x))
cos = _elementwise(np.cos, lambda x, y: -np.sin(x))
tanh = _elementwise(np.tanh, lambda x, y: 1 - y * y)
relu = _elementwise(lambda x: np.maximum(x, 0), lambda x, y: (x > 0).astype(float))
softplus = _elementwise(lambda x: np.logaddexp(0, x), lambda x, y: 0.5 * (1 + np.tanh(x / 2)))
sigmoid = _elementwise(lambda x: 0.5 * (1 + np.tanh(x / 2)), lambda x, y: y * (1 - y))


def stack(parts: Sequence, axis: int = 0) -> Var:
    parts = [_var(p) for p in parts]
    return Var(np.stack([p.value for p in parts], axis), tuple((p, lambda g, k=k: np.take(g, k, axis)) for k, p in enumerate(parts)))


def concatenate(parts: Sequence, axis: int = 0) -> Var:
    parts = [_var(p) for p in parts]
    ends = np.cumsum([p.value.shape[axis] for p in parts])
    return Var(np.concatenate([p.value for p in parts], axis), tuple((p, lambda g, a=e - p.value.shape[axis], e=e: np.take(g, range(a, e), axis)) for p, e in zip(parts, ends)))


def gradient(f: Callable[..., Var], *inputs) -> tuple[float, list[np.ndarray]]:
    """Value of ``f`` and its derivative by every input."""
    v = [Var(np.array(x)) for x in inputs]
    y = f(*v)
    y.backward()
    return float(y.value), [np.zeros_like(x.value) if x.grad is None else x.grad for x in v]


def check_gradient(f: Callable[..., Var], *inputs, step: float = 1e-6) -> float:
    """Largest difference between ``gradient`` and central differences, over all real and imaginary parts."""
    inputs = [np.array(x, dtype=complex if np.iscomplexobj(x) else float) for x in inputs]
    _, grads = gradient(f, *inputs)
    worst = 0.0
    value = lambda: float(np.asarray(f(*(Var(x.copy()) for x in inputs)).value))
    for x, g in zip(inputs, grads):
        for k in np.ndindex(x.shape):
            for unit in ((1, 1j) if np.iscomplexobj(x) else (1,)):
                old = x[k]
                x[k] = old + step * unit
                up = value()
                x[k] = old - step * unit
                slope = (up - value()) / (2 * step)
                x[k] = old
                worst = max(worst, abs(slope - (g[k].imag if unit == 1j else g[k].real)))
    return worst


def minimise(loss: Callable[..., Var], start: Sequence, *, steps: int = 200, rate: float = 0.02, decay: float = 0.0) -> tuple[list[np.ndarray], list[float]]:
    """Adam on a list of arrays. ``loss`` gets one ``Var`` per array. ``decay`` pulls the numbers to zero."""
    if type(steps) is not int or not 0 <= steps <= 100_000 or not rate > 0 or decay < 0:
        raise ValidationError("steps from 0 to 100000, a positive rate and a decay of at least 0")
    p, losses = [np.array(x, dtype=complex if np.iscomplexobj(x) else float) for x in start], []
    first, second = [0.0] * len(p), [0.0] * len(p)
    for t in range(1, steps + 1):
        value, grads = gradient(loss, *p)
        if not math.isfinite(value):
            raise ValidationError(f"the loss is not finite at step {t}; use a smaller rate")
        losses.append(value)
        for k, g in enumerate(grads):
            first[k] = 0.9 * first[k] + 0.1 * g
            second[k] = 0.999 * second[k] + 0.001 * np.abs(g) ** 2
            p[k] = p[k] * (1 - rate * decay) - rate * (first[k] / (1 - 0.9 ** t)) / (np.sqrt(second[k] / (1 - 0.999 ** t)) + 1e-9)
    return p, losses


# ------------------------------------------------------------------ quantum models
def _z(model: Model, qubits) -> np.ndarray:
    index = np.arange(1 << model.n_qubits)
    return np.array([1.0 - 2 * (index >> q & 1) for q in qubits])


def pullback(model: Model, x, w, back, *, final=None) -> tuple[np.ndarray, np.ndarray]:
    """Derivatives by weights and by features of a real number L with dL = sum of 2 Re <back[row]| d state[row]>."""
    x, w = model._inputs(x, w)
    s, b = model.states(x, w) if final is None else final, np.asarray(back, dtype=complex)
    if b.shape != s.shape:
        raise ValidationError(f"need one vector of {s.shape[1]} numbers per row")
    gw, gx = np.zeros(model.n_weights), np.zeros(x.shape)
    for t, act in zip(reversed(model.turns), reversed(model._acts)):
        if t.gate not in _GATES:
            s, b = _turn(s, act, None), _turn(b, act, None)
            continue
        slope = np.einsum("ij,ij->i", b.conj(), act[1] * s[:, act[0]]).imag
        if t.bias is not None:
            gw[t.bias] += slope.sum()
        if t.scale is not None:
            gw[t.scale] += slope @ x[:, t.feature]
        if t.feature is not None:
            gx[:, t.feature] += slope if t.scale is None else w[t.scale] * slope
        a = -model._angle(t, x, w)
        s, b = _turn(s, act, a), _turn(b, act, a)
    return gw, gx


def _node(model, x, w, value, back_of):
    """An operation on (x, w): both derivatives come from one backward pass."""
    kept: dict[int, Any] = {}

    def both(g):
        if id(g) not in kept:
            kept.clear()
            kept[id(g)] = (g, pullback(model, x.value, w.value, *back_of(g)))
        return kept[id(g)][1]
    return Var(value, ((w, lambda g: both(g)[0]), (x, lambda g: both(g)[1])))


def quantum(model: Model, x, w, *, qubits: Sequence[int] | None = None) -> Var:
    """<Z> of each named qubit (all if not given), one row per row of ``x``. Differentiable by ``x`` and ``w``."""
    x, w = _var(x), _var(w)
    z = _z(model, range(model.n_qubits) if qubits is None else qubits)
    s = model.states(x.value, w.value)
    return _node(model, x, w, np.abs(s) ** 2 @ z.T, lambda g: ((g @ z) * s,) if g.shape == (len(s), len(z)) else (np.zeros_like(s),))


def probabilities(model: Model, x, w) -> Var:
    """Probability of every basis state."""
    x, w = _var(x), _var(w)
    s = model.states(x.value, w.value)
    return _node(model, x, w, np.abs(s) ** 2, lambda g: (g * s,))


def overlaps(model: Model, x, w) -> Var:
    """Fidelity kernel |<state i|state j>|**2 of all pairs of rows, differentiable by features and weights."""
    x, w = _var(x), _var(w)
    if len(x.value) > 2000:
        raise ResourceLimitExceeded("at most 2000 rows")
    s = model.states(x.value, w.value)
    inner = s.conj() @ s.T
    # dL = sum G_ij 2 Re[(<ds_i|s_j> + <s_i|ds_j>) <s_j|s_i>], so back_i = sum_j (G_ij + G_ji) <s_j|s_i> s_j.
    return _node(model, x, w, np.abs(inner) ** 2, lambda g: (((g + g.T) * inner.T) @ s,))


def shift_rule(model: Model, x, w, *, shots: int | None = None, seed: int = 0) -> tuple[np.ndarray, int]:
    """Derivatives of the output by every weight, per row, from shifted circuits only; returns them and the number of circuits.

    Works on hardware too. Rotations need two circuits, controlled rotations four. Weights used by many gates add up.
    """
    x, w = model._inputs(x, w)
    out, circuits = np.zeros((len(x), model.n_weights)), 0
    rng = np.random.default_rng(seed)
    from dataclasses import replace
    a, b = (math.sqrt(2) + 1) / (4 * math.sqrt(2)), (math.sqrt(2) - 1) / (4 * math.sqrt(2))
    for k, t in enumerate(model.turns):
        if t.bias is None and t.scale is None:
            continue
        rule = ((math.pi / 2, a), (-math.pi / 2, -a), (3 * math.pi / 2, -b), (-3 * math.pi / 2, b)) if t.gate.startswith("CR") else ((math.pi / 2, 0.5), (-math.pi / 2, -0.5))
        slope = np.zeros(len(x))
        for shift, weight in rule:
            m = replace(model, turns=model.turns[:k] + (replace(t, offset=t.offset + shift),) + model.turns[k + 1:])
            slope += weight * m.predict(x, w, shots=shots, seed=int(rng.integers(1 << 31)))
            circuits += len(x)
        if t.bias is not None:
            out[:, t.bias] += slope
        if t.scale is not None:
            out[:, t.scale] += slope * x[:, t.feature]
    return out, circuits


__all__ = ["Var", "exp", "log", "sin", "cos", "tanh", "relu", "softplus", "sigmoid", "stack", "concatenate", "gradient", "check_gradient", "minimise", "pullback", "quantum", "probabilities", "overlaps", "shift_rule"]
