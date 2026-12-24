"""A small transformer block whose attention comes from overlaps of quantum states, next to the usual one of the same size.

A row is a sequence of tokens. Each token becomes a state; two tokens attend to each other as much as their states overlap. A device
measures each overlap with one circuit. The last token asks and all tokens answer, as in a language model that continues a text.
Everything here is simulated, and classical blocks are part of every study: a Gaussian kernel compares tokens in much the same way.
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from . import autodiff_a28 as ad
from .autodiff_a28 import Var, _node, _var, quantum
from .errors import ResourceLimitExceeded, ValidationError
from .learn_a24 import Model, Turn
from .study_a28 import Net, classification_metrics, compare, mlp, split

__all__ = ["attention_net", "attention_study", "classical_attention_net", "lookup_sequences", "row_overlaps", "with_shots"]


def _token_circuit(qubits: int, layers: int, name: str) -> Model:
    turns, n = [], 0
    for _ in range(layers):
        for q in range(qubits):
            turns += [Turn("Ry", (q,), n, feature=q), Turn("Rz", (q,), n + 1)]
            n += 2
        turns += [Turn("CNOT", (q, q + 1)) for q in range(qubits - 1)]
    return Model(name, qubits, n, qubits, tuple(turns), (0,))


def row_overlaps(model: Model, x, w, tokens: int) -> Var:
    """|<token i|token j>|**2 for all pairs of tokens of the same row, differentiable by features and weights. ``x`` has rows * tokens lines."""
    x, w = _var(x), _var(w)
    if type(tokens) is not int or tokens < 1 or x.value.ndim != 2 or len(x.value) % tokens:
        raise ValidationError("the number of lines must be a multiple of the number of tokens")
    s = model.states(x.value, w.value)
    b = s.reshape(-1, tokens, s.shape[1])
    inner = b.conj() @ b.swapaxes(1, 2)
    return _node(model, x, w, np.abs(inner) ** 2, lambda g: ((((g + g.swapaxes(1, 2)) * inner.swapaxes(1, 2)) @ b).reshape(s.shape),))


def _check(tokens, width, qubits, layers):
    if not all(type(v) is int and v >= 1 for v in (tokens, width, qubits, layers)):
        raise ValidationError("tokens, width, qubits and layers are positive whole numbers")
    if tokens > 64 or qubits > 8 or layers > 10:
        raise ResourceLimitExceeded("at most 64 tokens, 8 qubits and 10 layers")


def _head(p, values, attention):
    """What the last token gets from all tokens, one layer, one number."""
    return (ad.tanh((attention @ values).reshape(-1, values.shape[2]) @ p[0] + p[1]) @ p[2])[:, 0] + p[3][0]


def _tokens(x, tokens, width):
    x = _var(x)
    if x.value.ndim != 2 or x.value.shape[1] != tokens * width:
        raise ValidationError(f"a row has {tokens} tokens of {width} numbers")
    return x.reshape(-1, tokens, width)


def _ending(n: int):
    return [(n, n), (n,), (n, 1), (1,)]


def attention_net(tokens: int, *, width: int = 1, qubits: int = 2, layers: int = 1) -> Net:
    """Attention from overlaps, values from <Z> of a second circuit. ``net.circuits`` counts the circuits per row."""
    _check(tokens, width, qubits, layers)
    look, give = _token_circuit(qubits, layers, "attention"), _token_circuit(qubits, layers, "values")
    shapes = [(width, qubits), (tokens, qubits), (look.n_weights,), (width, qubits), (give.n_weights,), *_ending(qubits)]

    def forward(p, x):
        t = _tokens(x, tokens, width)
        a = row_overlaps(look, ((t @ p[0] + p[1]) * math.pi).reshape(-1, qubits), p[2], tokens)[:, -1:, :]
        return _head(p[5:], quantum(give, (t @ p[3] * math.pi).reshape(-1, qubits), p[4]).reshape(-1, tokens, qubits), a / a.sum(2).reshape(-1, 1, 1))
    net = Net(f"quantum attention with {qubits} qubits", shapes, forward, kind="quantum")
    net.circuits, net.parts, net.tokens, net.width = 2 * tokens - 1, (look, give), tokens, width
    return net


def classical_attention_net(tokens: int, *, width: int = 1, hidden: int = 2, kernel: str = "softmax") -> Net:
    """The usual attention, a softmax of products of trained queries and keys, or with ``kernel="gaussian"`` one that compares distances."""
    _check(tokens, width, 1, 1)
    if type(hidden) is not int or not 1 <= hidden <= 64 or kernel not in ("softmax", "gaussian"):
        raise ValidationError("1 to 64 hidden units, and softmax or gaussian as kernel")
    shapes = [(width, hidden), (tokens, hidden), (hidden, hidden), (width, hidden), (hidden,), *_ending(hidden)]

    def forward(p, x):
        t = _tokens(x, tokens, width)
        look = t @ p[0] + p[1]
        if kernel == "gaussian":
            look = look @ p[2]
            scores = ((look[:, -1:, :] - look) ** 2).sum(2).reshape(-1, 1, tokens) * -8.0
        else:
            look = ad.tanh(look)
            scores = (look[:, -1:, :] @ p[2]) @ look.swapaxes(1, 2) * (8 / math.sqrt(hidden))
        a = ad.exp(scores - scores.value.max(2, keepdims=True))
        return _head(p[5:], ad.tanh(t @ p[3] + p[4]), a / a.sum(2).reshape(-1, 1, 1))
    return Net(f"classical attention ({kernel}) with {hidden} units", shapes, forward)


def with_shots(net: Net, p, x, *, shots: int, seed: int = 0) -> np.ndarray:
    """Output of a trained quantum block if every overlap and every value comes from ``shots`` runs."""
    if not hasattr(net, "parts") or type(shots) is not int or shots < 1:
        raise ValidationError("need a net from attention_net and a positive number of shots")
    rng, (look, give), n = np.random.default_rng(seed), net.parts, net.tokens
    q, t = look.n_qubits, _tokens(x, n, net.width).value
    a = np.clip(row_overlaps(look, ((t @ p[0] + p[1]) * math.pi).reshape(-1, q), p[2], n).value[:, -1:, :], 0, 1)
    m = rng.binomial(shots, a) / shots
    m[:, :, -1] = 1  # the overlap of a state with itself needs no measurement
    z = np.array([1.0 - 2 * (np.arange(1 << q) >> k & 1) for k in range(q)])
    prob = np.abs(give.states((t @ p[3] * math.pi).reshape(-1, q), p[4])) ** 2
    v = np.array([rng.multinomial(shots, r / r.sum()) @ z.T / shots for r in prob]).reshape(-1, n, q)
    return _head([Var(k) for k in p[5:]], Var(v), Var(m / m.sum(2, keepdims=True))).value


def lookup_sequences(rows: int = 200, pairs: int = 3, *, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Tokens are (key, value), the last one is (one of the keys, 0). The label says whether the value of that key is positive.

    Keys are different numbers from -1 to 1 in random order, so the answer needs a comparison of tokens. The rows have 2 (pairs + 1) numbers.
    """
    if not 8 <= rows <= 100_000 or not 2 <= pairs <= 12:
        raise ValidationError("8 to 100000 rows and 2 to 12 pairs")
    rng, y = np.random.default_rng(seed), np.arange(rows) % 2
    x = np.zeros((rows, pairs + 1, 2))
    for k in range(rows):
        x[k, :pairs, 0] = rng.permutation(np.linspace(-1, 1, pairs) + rng.uniform(-0.3, 0.3, pairs) / pairs)
        x[k, :pairs, 1] = rng.uniform(0.2, 1, pairs) * rng.choice([-1, 1], pairs)
        ask = int(rng.integers(pairs))
        x[k, ask, 1] = abs(x[k, ask, 1]) * (1 if y[k] else -1)
        x[k, pairs, 0] = x[k, ask, 0]
    order = rng.permutation(rows)
    return x[order].reshape(rows, -1), y[order].astype(float)


def attention_study(x, y, tokens: int, *, width: int = 1, qubits: int = 2, steps: int = 300, rates: Sequence[float] = (0.03, 0.1), shots: int = 1000, seeds: Sequence[int] = (0, 1, 2)) -> dict[str, Any]:
    """Quantum attention against two kinds of classical attention and a plain network of about the same size, with equal trials for all.

    ``shots`` gives the accuracy of the quantum block when a device would measure it, and ``circuits_per_row`` its price.
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    q = attention_net(tokens, width=width, qubits=qubits)
    size = lambda h: classical_attention_net(tokens, width=width, hidden=h).size
    hidden = min(range(1, 17), key=lambda h: abs(size(h) - q.size))
    usual, kernel = (classical_attention_net(tokens, width=width, hidden=hidden, kernel=k) for k in ("softmax", "gaussian"))
    nets = {"quantum attention": q, "classical attention": usual, "Gaussian attention": kernel, "plain network": mlp(tokens * width, max(1, round((q.size - 1) / (tokens * width + 2))))}
    fits = {k: [(f"rate {r}", n.fit(task="classification", steps=steps, rate=r)) for r in rates] for k, n in nets.items()}
    r = compare(fits, x, y, seeds=seeds)
    measured = []
    for s, run in zip(seeds, [v for v in r["runs"] if v["family"] == "quantum attention"]):
        part = split(len(x), s, y=y)
        a, t = part["train"], part["test"]
        spread = np.where(x[a].std(0) == 0, 1, x[a].std(0))
        z = (x - x[a].mean(0)) / spread
        f = dict(fits["quantum attention"])[run["chosen"]](z[a], y[a], s)
        measured.append(classification_metrics(y[t], 0.5 * (1 + np.tanh(with_shots(q, f.parameters, z[t], shots=shots, seed=s) / 2)))["accuracy"])
    return {**r, "numbers": {k: n.size for k, n in nets.items()}, "accuracy_with_shots": float(np.mean(measured)), "shots": shots, "circuits_per_row": q.circuits, "steps": steps}
