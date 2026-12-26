"""Small quantum learning models that are always reported next to a classical baseline.

Every model is a list of rotations whose angles are ``offset + w[bias] + w[scale] * x[feature]``. Gradients are exact (adjoint
method, whole batch at once) and ``Model.circuit`` gives the same model as an ordinary circuit. ``experiment`` trains on
one part of the data, tests on the rest, with exact values and with a finite number of shots, for several seeds, and
reports the training cost and two classical methods on the same split. Simulation only: up to 10 qubits.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np

from .errors import ResourceLimitExceeded, ValidationError
from .quantum.circuit_ir import CircuitIR

_GATES = {"Rx": "X", "Ry": "Y", "Rz": "Z", "RXX": "XX", "RYY": "YY", "RZZ": "ZZ", "CRx": "PX", "CRy": "PY", "CRz": "PZ"}


@dataclass(frozen=True)
class Turn:
    """One gate. CZ and CNOT have no angle."""

    gate: str
    qubits: tuple[int, ...]
    bias: int | None = None
    scale: int | None = None
    feature: int | None = None
    offset: float = 0.0


@dataclass(frozen=True)
class Model:
    name: str
    n_qubits: int
    n_weights: int
    n_features: int
    turns: tuple[Turn, ...]
    readout: tuple[int, ...]  # the output is the mean of <Z> over these qubits

    def __post_init__(self):
        if not 1 <= self.n_qubits <= 10:
            raise ResourceLimitExceeded("learning models have 1 to 10 qubits")
        for t in self.turns:
            if t.gate not in {*_GATES, "CZ", "CNOT"} or len(set(t.qubits)) != len(t.qubits) or any(not 0 <= q < self.n_qubits for q in t.qubits):
                raise ValidationError(f"unsupported gate {t}")
            if any(k is not None and not 0 <= k < n for k, n in ((t.bias, self.n_weights), (t.scale, self.n_weights), (t.feature, self.n_features))) or t.scale is not None and t.feature is None:
                raise ValidationError(f"weight or feature out of range in {t}")
        index = np.arange(1 << self.n_qubits)
        object.__setattr__(self, "_acts", tuple(_monomial(t, index) for t in self.turns))
        object.__setattr__(self, "_z", np.mean([1.0 - 2 * (index >> q & 1) for q in self.readout], axis=0) if self.readout else np.zeros(len(index)))

    def _angle(self, t: Turn, x, w):
        a = np.full(len(x), t.offset, dtype=float)
        if t.bias is not None:
            a += w[t.bias]
        if t.feature is not None:
            a += (1.0 if t.scale is None else w[t.scale]) * x[:, t.feature]
        return a

    def _inputs(self, x, w):
        x, w = np.atleast_2d(np.asarray(x, dtype=float)), np.asarray(w, dtype=float)
        if x.ndim != 2 or x.shape[1] != self.n_features or w.shape != (self.n_weights,) or not np.isfinite(x).all() or not np.isfinite(w).all():
            raise ValidationError(f"{self.name} takes rows of {self.n_features} finite features and {self.n_weights} weights")
        return x, w

    def states(self, x, w) -> np.ndarray:
        x, w = self._inputs(x, w)
        s = np.zeros((len(x), 1 << self.n_qubits), dtype=complex)
        s[:, 0] = 1
        for t, act in zip(self.turns, self._acts):
            s = _turn(s, act, self._angle(t, x, w) if t.gate in _GATES else None)
        return s

    def predict(self, x, w, *, shots: int | None = None, seed: int = 0) -> np.ndarray:
        """Mean <Z> of the readout qubits, exact or from ``shots`` simulated measurements per row."""
        p = np.abs(self.states(x, w)) ** 2
        if shots is None:
            return p @ self._z
        if type(shots) is not int or not 1 <= shots <= 10 ** 9:
            raise ValidationError("shots must be a positive integer")
        rng = np.random.default_rng(seed)
        return np.array([rng.multinomial(shots, row / row.sum()) @ self._z / shots for row in p])

    def gradient(self, x, w, diagonal) -> np.ndarray:
        """Gradient of sum over rows of <diagonal[row]> with respect to the weights; ``diagonal`` holds one value per basis state."""
        x, w = self._inputs(x, w)
        s = self.states(x, w)
        back = np.broadcast_to(diagonal, s.shape) * s
        g = np.zeros(self.n_weights)
        for t, act in zip(reversed(self.turns), reversed(self._acts)):
            if t.gate not in _GATES:
                s, back = _turn(s, act, None), _turn(back, act, None)  # CZ and CNOT are their own inverse
                continue
            # d/da exp(-i a G / 2) = -i/2 G exp(...), so the slope is Im <back| G |s>.
            slope = np.einsum("ij,ij->i", back.conj(), act[1] * s[:, act[0]]).imag
            if t.bias is not None:
                g[t.bias] += slope.sum()
            if t.scale is not None:
                g[t.scale] += slope @ x[:, t.feature]
            a = -self._angle(t, x, w)
            s, back = _turn(s, act, a), _turn(back, act, a)
        return g

    def circuit(self, row, w) -> CircuitIR:
        x, w = self._inputs(row, w)
        c = CircuitIR(self.n_qubits, name=self.name)
        for t in self.turns:
            c.append(t.gate, t.qubits, [float(self._angle(t, x, w)[0])] if t.gate in _GATES else [])
        return c


def _monomial(t: Turn, index):
    """The gate's generator (or the gate itself) as: take entry j ^ mask and multiply by a phase."""
    if t.gate == "CNOT":
        c, q = t.qubits
        return index ^ ((index >> c & 1) << q), np.ones(len(index)), None
    phase, mask = np.ones(len(index), dtype=complex), 0
    if t.gate == "CZ":
        return index, 1.0 - 2 * (index >> t.qubits[0] & index >> t.qubits[1] & 1), None
    for q, p in zip(t.qubits, _GATES[t.gate]):
        bit = index >> q & 1
        if p == "P":
            phase = phase * bit
        elif p == "Z":
            phase = phase * (1 - 2 * bit)
        else:
            mask |= 1 << q
            if p == "Y":
                phase = phase * 1j * (2 * bit - 1)
    return index ^ mask, phase, np.abs(phase) ** 2


def _turn(s, act, angle):
    source, phase, square = act
    if angle is None:
        return phase * s[:, source]
    c, k = np.cos(angle / 2)[:, None], np.sin(angle / 2)[:, None]
    return s + (c - 1) * square * s - 1j * k * phase * s[:, source]


# ------------------------------------------------------------------ models
class _Weights:
    def __init__(self):
        self.n = 0

    def __call__(self) -> int:
        self.n += 1
        return self.n - 1


def reuploading(features: int, *, qubits: int = 2, layers: int = 3, entangle: bool = True) -> Model:
    """The data enter again in every layer, with trained scales."""
    w, turns = _Weights(), []
    for _ in range(layers):
        for f in range(max(features, qubits)):
            for gate in ("Ry", "Rz"):
                turns.append(Turn(gate, (f % qubits,), w(), w(), f % features))
        if entangle and qubits > 1:
            turns += [Turn("CZ", (q, (q + 1) % qubits)) for q in range(qubits if qubits > 2 else 1)]
    for q in range(qubits):
        turns.append(Turn("Ry", (q,), w()))
    return Model("data re-uploading", qubits, w.n, features, tuple(turns), (0,))


def convolutional(qubits: int = 8) -> Model:
    """One feature per qubit. Convolutions share weights over all neighbours; pooling halves the active qubits."""
    if qubits not in (2, 4, 8):
        raise ValidationError("a convolutional model has 2, 4 or 8 qubits")
    w, active = _Weights(), list(range(qubits))
    turns = [Turn("Ry", (q,), feature=q) for q in active]
    while len(active) > 1:
        shared = [w() for _ in range(5)]
        for start in (0, 1):
            for k in range(start, len(active) if len(active) > 2 else 1, 2):
                a, b = active[k], active[(k + 1) % len(active)]
                turns += [Turn("Ry", (a,), shared[0]), Turn("Ry", (b,), shared[1]), Turn("RXX", (a, b), shared[2]), Turn("RYY", (a, b), shared[3]), Turn("RZZ", (a, b), shared[4])]
        pool = [w(), w()]
        for k in range(0, len(active), 2):
            turns += [Turn("CRy", (active[k + 1], active[k]), pool[0]), Turn("CRz", (active[k + 1], active[k]), pool[1])]
        active = active[::2]
    turns.append(Turn("Ry", (active[0],), w()))
    return Model("quantum convolutional network", qubits, w.n, qubits, tuple(turns), (active[0],))


def recurrent(steps: int, *, memory: int = 2) -> Model:
    """A sequence enters one value at a time on qubit 0; the same trained cell acts after each value."""
    n, w, turns = memory + 1, _Weights(), []
    scale, cell = w(), [w() for _ in range(3 * n + 2 * memory)]
    for f in range(steps):
        turns.append(Turn("Ry", (0,), scale=scale, feature=f))
        k = iter(cell)
        for q in range(n):
            turns += [Turn(g, (q,), next(k)) for g in ("Rz", "Ry", "Rz")]
        for q in range(memory):
            turns += [Turn("RXX", (q, q + 1), next(k)), Turn("RZZ", (q, q + 1), next(k))]
    turns.append(Turn("Ry", (n - 1,), w()))
    return Model("quantum recurrent network", n, w.n, steps, tuple(turns), (n - 1,))


def graph_network(nodes: int, *, layers: int = 2) -> Model:
    """Features: one value per node, then the edge weights of the pairs (0,1), (0,2), ... The output ignores node order."""
    pairs = [(a, b) for a in range(nodes) for b in range(a + 1, nodes)]
    w, turns = _Weights(), []
    for _ in range(layers):
        own, turn, edge, mix = w(), w(), w(), w()
        turns += [Turn("Ry", (q,), turn, own, q) for q in range(nodes)]
        turns += [Turn("RZZ", p, scale=edge, feature=nodes + k) for k, p in enumerate(pairs)]
        turns += [Turn("Rx", (q,), mix) for q in range(nodes)]
    return Model("quantum graph network", nodes, w.n, nodes + len(pairs), tuple(turns), tuple(range(nodes)))


# ------------------------------------------------------------------ training and comparison
def adam(slope: Callable[[np.ndarray], tuple[float, np.ndarray]], start, *, steps: int, rate: float) -> tuple[np.ndarray, list[float]]:
    w, m, v, losses = np.array(start, dtype=float), 0.0, 0.0, []
    for k in range(1, steps + 1):
        loss, g = slope(w)
        losses.append(float(loss))
        m, v = 0.9 * m + 0.1 * g, 0.999 * v + 0.001 * g * g
        w = w - rate * (m / (1 - 0.9 ** k)) / (np.sqrt(v / (1 - 0.999 ** k)) + 1e-9)
    return w, losses


def fit(model: Model, x, y, *, steps: int = 80, rate: float = 0.1, seed: int = 0) -> dict[str, Any]:
    """Least squares on labels -1 and +1 (or values in between), from random starting weights."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if len(x) != len(y) or not len(y) or np.abs(y).max() > 1 or not 1 <= steps <= 10_000 or not rate > 0:
        raise ValidationError("need as many labels as rows, labels from -1 to 1, and positive steps and rate")
    start = time.perf_counter()

    def slope(w):
        error = model.predict(x, w) - y
        return np.mean(error ** 2), model.gradient(x, w, (2 / len(y)) * error[:, None] * model._z)
    w, losses = adam(slope, np.random.default_rng(seed).normal(0, 0.5, model.n_weights), steps=steps, rate=rate)
    return {"weights": w, "losses": losses, "seed": seed, "steps": steps, "seconds": time.perf_counter() - start,
            "hardware_circuits": int(steps * len(x) * (1 + 2 * sum((t.bias is not None or t.scale is not None) * (2 if t.gate.startswith("CR") else 1) for t in model.turns)))}


def _linear(x, y, z):
    a = np.column_stack([np.ones(len(x)), x])
    return np.column_stack([np.ones(len(z)), z]) @ np.linalg.solve(a.T @ a + 1e-3 * len(x) * np.eye(a.shape[1]), a.T @ y)


def _rbf(x, y, z):
    """Kernel ridge regression; width and penalty by the exact leave-one-out error on the training part."""
    d = lambda a, b: ((a[:, None] - b[None]) ** 2).sum(-1)
    base, best = np.median(d(x, x)[np.triu_indices(len(x), 1)]) or 1.0, None
    for width in (0.1, 0.3, 1.0, 3.0):
        k = np.exp(-d(x, x) / (width * base))
        for ridge in (1e-3, 1e-2, 1e-1, 1.0):
            inverse = np.linalg.inv(k + ridge * np.eye(len(x)))
            alpha = inverse @ y
            error = np.mean((alpha / np.diag(inverse)) ** 2)
            if best is None or error < best[0]:
                best = error, width, alpha
    return np.exp(-d(z, x) / (best[1] * base)) @ best[2]


BASELINES = {"linear ridge regression": _linear, "kernel ridge regression (RBF)": _rbf}


def experiment(model: Model, x, y, *, steps: int = 80, rate: float = 0.1, shots: int = 1000, seeds: Sequence[int] = (0, 1, 2), test_fraction: float = 0.4) -> dict[str, Any]:
    """Held-out accuracy for labels -1 and +1, for the model and for classical methods on the same splits."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.ndim != 2 or len(x) != len(y) or set(np.unique(y)) != {-1.0, 1.0} or not 0.1 <= test_fraction <= 0.9 or not seeds:
        raise ValidationError("need rows with labels -1 and +1, both present, and a test fraction from 0.1 to 0.9")
    rows = []
    for seed in seeds:
        order = np.random.default_rng(seed).permutation(len(y))
        cut = round(len(y) * test_fraction)
        test, train = order[:cut], order[cut:]
        score = lambda p: float(np.mean(np.where(p >= 0, 1, -1) == y[test]))
        f = fit(model, x[train], y[train], steps=steps, rate=rate, seed=seed)
        rows.append({"seed": seed, "train_rows": len(train), "test_rows": cut, "loss": [f["losses"][0], f["losses"][-1]], "accuracy": score(model.predict(x[test], f["weights"])),
                     "accuracy_with_shots": score(model.predict(x[test], f["weights"], shots=shots, seed=seed)), "training_seconds": f["seconds"], "hardware_circuits": f["hardware_circuits"],
                     "classical": {k: score(b(x[train], y[train], x[test])) for k, b in BASELINES.items()}, "weights": f["weights"].tolist()})
    mean = lambda get: float(np.mean([get(r) for r in rows]))
    quantum = mean(lambda r: r["accuracy_with_shots"])
    classical = {k: mean(lambda r: r["classical"][k]) for k in BASELINES}
    best = max(classical, key=classical.get)
    noise = 2 * math.sqrt(0.25 / sum(r["test_rows"] for r in rows))
    verdict = "no clear difference" if abs(quantum - classical[best]) <= noise else "model better on this data" if quantum > classical[best] else "classical method better"
    return {"model": model.name, "qubits": model.n_qubits, "weights": model.n_weights, "shots": shots, "seeds": list(seeds), "steps": steps, "accuracy": mean(lambda r: r["accuracy"]), "accuracy_with_shots": quantum,
            "classical": classical, "best_classical": best, "verdict": verdict, "margin_needed": noise, "runs": rows, "scope": "noise-free simulation on this data set; not evidence of a quantum advantage"}


def search_architecture(candidates: Sequence[Model], x, y, *, steps: int = 40, seed: int = 0, shots: int = 1000) -> dict[str, Any]:
    """Pick a model on a validation part, then test only that one on rows that no candidate has seen."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if not 2 <= len(candidates) <= 64 or len(y) < 20:
        raise ValidationError("need 2 to 64 candidates and at least 20 rows")
    order = np.random.default_rng(seed).permutation(len(y))
    a, b = int(0.5 * len(y)), int(0.75 * len(y))
    train, check, test = order[:a], order[a:b], order[b:]
    score = lambda p, part: float(np.mean(np.where(p >= 0, 1, -1) == y[part]))
    start, rows = time.perf_counter(), []
    for k, m in enumerate(candidates):
        f = fit(m, x[train], y[train], steps=steps, seed=seed)
        rows.append({"candidate": k, "model": m.name, "qubits": m.n_qubits, "gates": len(m.turns), "weights": m.n_weights, "validation_accuracy": score(m.predict(x[check], f["weights"]), check),
                     "validation_loss": float(np.mean((m.predict(x[check], f["weights"]) - y[check]) ** 2)), "hardware_circuits": f["hardware_circuits"], "_w": f["weights"]})
    best = min(rows, key=lambda r: (-r["validation_accuracy"], r["validation_loss"], r["gates"]))
    m, w = candidates[best["candidate"]], best["_w"]
    seen = np.concatenate([train, check])
    return {"chosen": best["candidate"], "weights": np.array(w), "candidates": [{k: v for k, v in r.items() if k != "_w"} for r in rows], "test_accuracy": score(m.predict(x[test], w), test),
            "test_accuracy_with_shots": score(m.predict(x[test], w, shots=shots, seed=seed), test), "classical": {k: score(f(x[seen], y[seen], x[test]), test) for k, f in BASELINES.items()},
            "rows": {"train": len(train), "validation": len(check), "test": len(test)}, "shots": shots, "seed": seed, "seconds": time.perf_counter() - start}


__all__ = ["Turn", "Model", "reuploading", "convolutional", "recurrent", "graph_network", "adam", "fit", "experiment", "search_architecture", "BASELINES"]
