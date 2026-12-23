"""Ways to train small circuits, and what they are worth against classical methods with the same budget.

Every study returns the numbers of the classical methods next to its own, for several seeds. All of it is simulation.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from . import autodiff_a28 as ad
from .autodiff_a28 import Var, gradient, minimise, probabilities, quantum, shift_rule
from .errors import ResourceLimitExceeded, ValidationError
from .kernels_a28 import FidelityKernel, feature_map
from .learn_a24 import _GATES, Model, Turn, adam
from .study_a28 import Fit, Net, average_precision, circuit_net, compare, dataset, false_positives_at, kernel_ridge, linear, logistic, mlp, nearest, rbf


def _rng(seed):
    return np.random.default_rng(seed)


def stack(qubits: int, layers: int, *, features: int = 0, local: bool = True) -> Model:
    """Layers of trained rotations and CZ, weights in the order of the layers. Features enter once, before the first layer."""
    turns = [Turn("Ry", (f % qubits,), feature=f) for f in range(features)]
    n = 0
    for _ in range(layers):
        for q in range(qubits):
            turns += [Turn("Ry", (q,), n), Turn("Rx", (q,), n + 1)]
            n += 2
        turns += [Turn("CZ", (q, q + 1)) for q in range(qubits - 1)]
    return Model(f"{layers} layers on {qubits} qubits", qubits, n, features, tuple(turns), (0,) if local else tuple(range(qubits)))


# ------------------------------------------------------------------ shots during training
def shot_training(model: Model, x, y, *, budget: int, adaptive: bool = True, shots: int = 20, rate: float = 0.2, tolerance: float = 1.0, max_steps: int = 500, seed: int = 0) -> dict[str, Any]:
    """Least squares with derivatives from measured shifted circuits, until ``budget`` shots are used.

    With ``adaptive`` the shots per circuit grow whenever the noise of the derivative is larger than ``tolerance`` times its length: few
    shots far from the goal, many near it. Without it every step uses ``shots``.
    """
    x, y, rng = np.atleast_2d(np.asarray(x, dtype=float)), np.asarray(y, dtype=float), _rng(seed)
    if type(budget) is not int or budget < 1 or type(shots) is not int or shots < 1 or not tolerance > 0 or len(x) != len(y):
        raise ValidationError("budget and shots must be positive whole numbers, with one label per row")
    w, used, now, history = _rng(seed).normal(0, 0.5, model.n_weights), 0, shots, []
    _, circuits = shift_rule(model, x[:1], w)
    per_step = lambda s: s * len(x) * (circuits + 1)
    while len(history) < max_steps and used + per_step(now) <= budget:
        out = model.predict(x, w, shots=now, seed=int(rng.integers(1 << 31)))
        slope, _ = shift_rule(model, x, w, shots=now, seed=int(rng.integers(1 << 31)))
        parts = 2 * (out - y)[:, None] * slope
        g = parts.mean(0)
        used += per_step(now)
        # Noise of the mean: each derivative has a variance of about 1 / (2 shots), each output of at most 1 / shots.
        noise = math.sqrt(float((4 * ((out - y) ** 2)[:, None] * 0.5 / now + 4 * slope ** 2 * ((1 - out ** 2) / now)[:, None]).sum()) / len(x) ** 2)
        history.append({"shots": now, "used": used, "noise": noise, "length": float(np.linalg.norm(g))})
        w = w - rate * g
        if adaptive and noise > tolerance * np.linalg.norm(g):
            now = min(now * 2, 100_000)
    return {"weights": w, "loss": float(np.mean((model.predict(x, w) - y) ** 2)), "shots_used": used, "steps": len(history), "history": history, "seed": seed}


# ------------------------------------------------------------------ starting points and depth
def gradient_spread(make: Callable[[int], Model], widths: Sequence[int], *, draws: int = 100, seed: int = 0, start: Callable[[Model, np.random.Generator], np.ndarray] | None = None) -> dict[str, Any]:
    """Variance of the derivative by the first weight over random starts, for each width, next to a classical network of that width.

    ``halving`` is the change of the base-2 logarithm per extra qubit: near 0 trains well, -1 or below is a barren plateau in the making.
    """
    if len(widths) < 2 or draws < 10:
        raise ValidationError("at least two widths and ten draws")
    rng, rows = _rng(seed), []
    start = start or (lambda m, r: r.uniform(-math.pi, math.pi, m.n_weights))
    for n in widths:
        m, net = make(n), mlp(n, n)
        x = np.zeros((1, m.n_features))
        q = [m.gradient(x, start(m, rng), m._z[None])[0] for _ in range(draws)]
        c = [gradient(lambda *p: net.forward(p, np.ones((1, n))).sum(), *[rng.normal(size=s) / math.sqrt(s[0]) for s in net.shapes])[1][0][0, 0] for _ in range(draws)]
        boot = np.var(np.array(q)[rng.integers(draws, size=(500, draws))], axis=1)
        rows.append({"qubits": n, "variance": float(np.var(q)), "interval": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))], "classical_variance": float(np.var(c)), "weights": m.n_weights})
    fit = lambda key: float(np.polyfit([r["qubits"] for r in rows], np.log2([max(r[key], 1e-300) for r in rows]), 1)[0])
    return {"rows": rows, "halving": fit("variance"), "classical_halving": fit("classical_variance"), "draws": draws, "seed": seed}


# ------------------------------------------------------------------ natural gradient
def state_metric(model: Model, x, w) -> np.ndarray:
    """Quantum metric by the weights, averaged over the rows. Weights may be shared by gates and scale features."""
    from dataclasses import replace
    x, w = model._inputs(x, w)
    s, d = model.states(x, w), np.zeros((model.n_weights, len(x), 1 << model.n_qubits), dtype=complex)
    for k, t in enumerate(model.turns):
        if t.bias is None and t.scale is None:
            continue
        if t.gate.startswith("CR"):  # f(a) = 1 + (cos(a/2) - 1) P - i sin(a/2) G, so its derivative is (f(a + pi) - f(a - pi)) / 4
            shifts = ((math.pi, 0.25), (-math.pi, -0.25))
        else:
            shifts = ((math.pi, 0.5),)
        slope = sum(c * replace(model, turns=model.turns[:k] + (replace(t, offset=t.offset + a),) + model.turns[k + 1:]).states(x, w) for a, c in shifts)
        if t.bias is not None:
            d[t.bias] += slope
        if t.scale is not None:
            d[t.scale] += slope * x[:, t.feature, None]
    along = np.einsum("irk,rk->ir", d, s.conj())
    return ((np.einsum("irk,jrk->ij", d.conj(), d) - along.conj() @ along.T) / len(x)).real


def natural_study(model: Model, x, y, *, steps: int = 60, rate: float = 0.2, regularization: float = 0.05, seeds: Sequence[int] = (0, 1, 2), test_fraction: float = 0.4) -> dict[str, Any]:
    """Least squares with the plain gradient, Adam and the natural gradient from the same starts; squared errors on held-out rows.

    ``circuits_per_step`` counts the runs a device needs per row: the metric costs far more circuits than the gradient.
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if len(x) < 10 or len(x) != len(y) or np.abs(y).max() > 1 or steps < 1 or not regularization > 0 or not 0 < test_fraction < 1:
        raise ValidationError("need 10 or more rows, targets from -1 to 1, and positive steps and regularization")
    runs, _shift = [], shift_rule(model, x[:1], np.zeros(model.n_weights))[1]
    for seed in seeds:
        order = _rng(seed).permutation(len(x))
        cut = int(len(x) * (1 - test_fraction))
        a, b = order[:cut], order[cut:]
        start = _rng(seed).normal(0, 0.5, model.n_weights)

        def slope(w):
            e = model.predict(x[a], w) - y[a]
            return float(np.mean(e ** 2)), model.gradient(x[a], w, (2 / len(a)) * e[:, None] * model._z)
        for name in ("plain", "natural", "adam"):
            w, losses = start, []
            if name == "adam":
                w, losses = adam(slope, start, steps=steps, rate=rate / 2)
            else:
                for _ in range(steps):
                    loss, g = slope(w)
                    losses.append(loss)
                    if name == "natural":
                        g = np.linalg.solve(state_metric(model, x[a], w) + regularization * np.eye(len(w)), g) / 4
                    w = w - rate * g
            runs.append({"method": name, "seed": seed, "half_way": losses[len(losses) // 2], "training": slope(w)[0], "test": float(np.mean((model.predict(x[b], w) - y[b]) ** 2))})
        for name, f in (("linear regression", linear()), ("RBF kernel", kernel_ridge(rbf()))):
            g = f(x[a], y[a], seed)
            runs.append({"method": name, "seed": seed, "half_way": math.nan, "training": float(np.mean((g(x[a]) - y[a]) ** 2)), "test": float(np.mean((g(x[b]) - y[b]) ** 2))})
    names = list(dict.fromkeys(r["method"] for r in runs))
    table = {m: {k: float(np.mean([r[k] for r in runs if r["method"] == m])) for k in ("half_way", "training", "test")} for m in names}
    return {"table": table, "runs": runs, "circuits_per_step": {"plain": _shift + 1, "adam": _shift + 1, "natural": _shift + 1 + 2 * model.n_weights * (model.n_weights + 1)}, "steps": steps, "seeds": list(seeds)}


# ------------------------------------------------------------------ growing circuits
def layerwise_study(x, y, *, qubits: int, layers: int = 4, steps: int = 80, rate: float = 0.05, seeds: Sequence[int] = (0, 1, 2)) -> dict[str, Any]:
    """Grow a circuit layer by layer, or train all layers from a random or a small start. Everyone gets the same number of circuit runs.

    A run of a circuit with k layers costs k layers of gates and 2 shifted circuits per trained weight; the budget counts circuits.
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    full = stack(qubits, layers, features=x.shape[1])
    cost = lambda trained: 1 + 2 * trained
    budget, rows = steps * cost(full.n_weights), []

    def train(m, w, free, count):
        def slope(v):
            e = m.predict(x, v) - y
            return np.mean(e ** 2), np.where(free, m.gradient(x, v, (2 / len(y)) * e[:, None] * m._z), 0.0)
        return adam(slope, w, steps=count, rate=rate)
    for seed in seeds:
        rng = _rng(seed)
        for kind in ("random start", "small start", "layer by layer"):
            if kind == "layer by layer":
                w, losses, used = np.zeros(0), [], 0
                for k in range(1, layers + 1):
                    m = stack(qubits, k, features=x.shape[1])
                    w = np.concatenate([w, rng.normal(0, 0.05, 2 * qubits)])
                    free = np.arange(m.n_weights) >= m.n_weights - 2 * qubits
                    if k == 1:
                        variance = _slope_variance(m, x, y, rng, 0.05)
                    count = max(1, int(budget * 0.5 / layers) // cost(2 * qubits))
                    w, part = train(m, w, free, count)
                    losses += part; used += count * cost(2 * qubits)
                count = (budget - used) // cost(full.n_weights)
                w, part = train(full, w, np.ones(len(w), bool), count)
                losses += part; used += count * cost(full.n_weights)
            else:
                spread = math.pi / 2 if kind == "random start" else 0.05
                variance = _slope_variance(full, x, y, rng, spread)
                w, losses = train(full, rng.normal(0, spread, full.n_weights), np.ones(full.n_weights, bool), steps)
                used = steps * cost(full.n_weights)
            rows.append({"start": kind, "seed": seed, "loss": float(np.mean((full.predict(x, w) - y) ** 2)), "first_loss": losses[0], "gradient_variance_at_start": variance, "circuits_per_row": used, "curve": losses[::max(1, len(losses) // 20)]})
    a = np.column_stack([np.ones(len(x)), x])
    linear = float(np.mean((a @ np.linalg.lstsq(a, y, rcond=None)[0] - y) ** 2))
    net = mlp(x.shape[1], max(1, round((full.n_weights - 1) / (x.shape[1] + 2))))
    classical = [minimise(net.loss(x, y, "regression"), net.start(s), steps=steps, rate=rate)[1][-1] for s in seeds]
    return {"runs": rows, "mean_loss": {k: float(np.mean([r["loss"] for r in rows if r["start"] == k])) for k in ("random start", "small start", "layer by layer")}, "budget_circuits_per_row": budget, "classical": {"linear": linear, "network of equal size": float(np.mean(classical))}, "weights": full.n_weights, "seeds": list(seeds)}


def _slope_variance(m, x, y, rng, spread):
    g = [m.gradient(x, w, (2 / len(y)) * (m.predict(x, w) - y)[:, None] * m._z)[0] for w in rng.normal(0, spread, (30, m.n_weights))]
    return float(np.var(g))


# ------------------------------------------------------------------ noise
@dataclass(frozen=True)
class Noise:
    """Depolarizing chance after each gate and readout flips, with the name of the calibration they come from."""

    calibration: str
    one: float
    two: float
    readout: float = 0.0

    def __post_init__(self):
        if not self.calibration or not all(0 <= v <= 1 for v in (self.one, self.two)) or not 0 <= self.readout <= 0.5:
            raise ValidationError("a calibration name, chances from 0 to 1 and readout errors up to 0.5")


class NoisyModel:
    """The same model as density matrices with noise after each gate; exact outputs and derivatives. Up to 5 qubits."""

    def __init__(self, model: Model, noise: Noise):
        if model.n_qubits > 5:
            raise ResourceLimitExceeded("noisy training holds density matrices: at most 5 qubits")
        self.model, self.noise = model, noise
        self.z = model._z * (1 - 2 * noise.readout)

    def _mix(self, r, t):
        """(1-p) rho + p (rest of rho) x identity / 2**k on the qubits of the gate. Its own adjoint."""
        p = self.noise.one if len(t.qubits) == 1 else self.noise.two
        if not p:
            return r
        n, k = self.model.n_qubits, len(t.qubits)
        shape = (len(r),) + (2,) * (2 * n)
        row = [1 + n - 1 - q for q in t.qubits]
        a = r.reshape(shape)
        letters = [chr(97 + j) for j in range(1 + 2 * n)]
        traced = letters.copy()
        for q in row:
            traced[q + n] = traced[q]
        rest = np.einsum("".join(traced) + "->" + "".join(c for j, c in enumerate(letters) if j not in row and j - n not in row), a)
        eye = ",".join(letters[q] + letters[q + n] for q in row)
        mixed = np.einsum("".join(c for j, c in enumerate(letters) if j not in row and j - n not in row) + "," + eye + "->" + "".join(letters), rest, *([np.eye(2) / 2] * k))
        return ((1 - p) * a + p * mixed).reshape(r.shape)

    def _apply(self, r, t, act, angle):
        """U rho U^dagger, through the monomial form of the gates."""
        source, phase, square = act
        d = r.shape[1]
        if angle is None:
            return (phase[:, None] * r[:, source][:, :, source]) * phase.conj()[None, None]
        c, s = np.cos(angle / 2)[:, None, None], np.sin(angle / 2)[:, None, None]
        left = r + (c - 1) * square[None, :, None] * r - 1j * s * phase[None, :, None] * r[:, source]
        # right factor: (left U^dagger) = (U left^dagger)^dagger
        m = left.conj().swapaxes(1, 2)
        m = m + (c - 1) * square[None, :, None] * m - 1j * s * phase[None, :, None] * m[:, source]
        return m.conj().swapaxes(1, 2)

    def _forward(self, x, w):
        m = self.model
        d = 1 << m.n_qubits
        r = np.zeros((len(x), d, d), dtype=complex)
        r[:, 0, 0] = 1
        kept = []
        for t, act in zip(m.turns, m._acts):
            r = self._apply(r, t, act, m._angle(t, x, w) if t.gate in _GATES else None)
            kept.append(r)
            r = self._mix(r, t)
        return r, kept

    def predict(self, x, w, *, shots: int | None = None, seed: int = 0) -> np.ndarray:
        x, w = self.model._inputs(x, w)
        r, _ = self._forward(x, w)
        p = np.clip(np.einsum("ijj->ij", r).real, 0, None)
        if shots is None:
            return p @ self.z
        return self._sampled(p, shots, seed)

    def _sampled(self, p, shots, seed):
        rng, m = _rng(seed), self.model
        out = np.zeros(len(p))
        for k, row in enumerate(p):
            drawn = rng.choice(len(row), shots, p=row / row.sum())
            flips = rng.random((shots, len(m.readout))) < self.noise.readout
            bits = np.array([(drawn >> q & 1) for q in m.readout]).T ^ flips
            out[k] = np.mean(1.0 - 2 * bits)
        return out

    def gradient(self, x, w, factor) -> np.ndarray:
        """Derivative of the sum over rows of factor[row] * output[row] by the weights."""
        m = self.model
        x, w = m._inputs(x, w)
        _, kept = self._forward(x, w)
        o = np.asarray(factor, dtype=float)[:, None, None] * np.diag(self.z).astype(complex)[None]
        g = np.zeros(m.n_weights)
        for t, act, r in zip(reversed(m.turns), reversed(m._acts), reversed(kept)):
            o = self._mix(o, t)
            if t.gate in _GATES:
                source, phase, _ = act
                gr = phase[None, :, None] * r[:, source]  # G rho; the slope is tr(o * -i/2 [G, rho]) = Im tr(o G rho)
                slope = np.einsum("ijk,ikj->i", o, gr).imag
                if t.bias is not None:
                    g[t.bias] += slope.sum()
                if t.scale is not None:
                    g[t.scale] += slope @ x[:, t.feature]
                o = self._apply(o, t, act, -m._angle(t, x, w))
            else:
                o = self._apply(o, t, act, None)  # CZ and CNOT undo themselves
        return g


def noise_aware_study(model: Model, x, y, noise: Noise, *, steps: int = 60, rate: float = 0.1, shots: int = 1000, seeds: Sequence[int] = (0, 1, 2), test_fraction: float = 0.4) -> dict[str, Any]:
    """Train with and without the noise in the loss, then test both on held-out rows with noise, without it, and from shots."""
    x, y, noisy, rows = np.asarray(x, dtype=float), np.asarray(y, dtype=float), NoisyModel(model, noise), []
    if set(np.unique(y)) != {-1.0, 1.0}:
        raise ValidationError("labels must be -1 and 1")
    for seed in seeds:
        order = _rng(seed).permutation(len(y))
        cut = round(len(y) * test_fraction)
        test, train = order[:cut], order[cut:]
        base = logistic()(x[train], (y[train] + 1) / 2, seed)(x[test])
        for kind in ("ideal", "noisy"):
            f = noisy if kind == "noisy" else model

            def slope(w):
                e = f.predict(x[train], w) - y[train]
                g = noisy.gradient(x[train], w, 2 * e / len(e)) if kind == "noisy" else model.gradient(x[train], w, (2 / len(e)) * e[:, None] * model._z)
                return np.mean(e ** 2), g
            w, losses = adam(slope, _rng(seed).normal(0, 0.5, model.n_weights), steps=steps, rate=rate)
            loss = lambda p: float(np.mean((p - y[test]) ** 2))
            rows.append({"trained": kind, "seed": seed, "noisy_loss": loss(noisy.predict(x[test], w)), "ideal_loss": loss(model.predict(x[test], w)), "noisy_accuracy_from_shots": float(np.mean((noisy.predict(x[test], w, shots=shots, seed=seed) >= 0) == (y[test] > 0))),
                         "classical_accuracy": float(np.mean((base >= 0.5) == (y[test] > 0)))})
    keys = ("noisy_loss", "ideal_loss", "noisy_accuracy_from_shots", "classical_accuracy")
    table = {k: {m: {"mean": float(np.mean(v := [r[m] for r in rows if r["trained"] == k])), "standard_error": float(np.std(v, ddof=1) / math.sqrt(len(v))) if len(v) > 1 else math.nan} for m in keys} for k in ("ideal", "noisy")}
    return {"calibration": noise.calibration, "noise": {"one": noise.one, "two": noise.two, "readout": noise.readout}, "table": table, "runs": rows, "shots": shots, "steps": steps, "seeds": list(seeds)}


# ------------------------------------------------------------------ ensembles, embeddings, transfer
def ensemble(net: Callable[[int], Net], members: int, *, steps: int, task: str = "classification", rate: float = 0.08) -> Fit:
    """The mean of ``members`` models with different starts, each trained for ``steps / members`` steps: together the cost of one long training."""
    if members < 1 or steps < members:
        raise ValidationError("at least one member and one step for each")

    def run(x, y, seed):
        fits = [net(k).fit(task=task, steps=steps // members, rate=rate)(x, y, 1000 * seed + k) for k in range(members)]
        f = lambda z: np.mean([g(z) for g in fits], axis=0)
        f.size, f.members = sum(g.size for g in fits), fits
        return f
    return run


def ensemble_study(net: Callable[[int], Net], x, y, *, members: int = 4, steps: int = 80, seeds: Sequence[int] = (0, 1, 2), task: str = "classification") -> dict[str, Any]:
    """Ensemble, one long training, single members and a classical ensemble, all with the same number of training steps in total."""
    single = lambda n: ensemble(n, 1, steps=steps, task=task)
    hidden = lambda k: mlp(np.shape(x)[1], 8)
    r = compare({"ensemble": [("mean", ensemble(net, members, steps=steps, task=task))], "one long training": [("one", single(net))], "one member": [("member", ensemble(net, 1, steps=steps // members, task=task))],
                 "classical ensemble": [("mean", ensemble(hidden, members, steps=steps, task=task))]}, x, y, seeds=seeds, task=task)
    return {**r, "members": members, "steps_in_total": {"ensemble": members * (steps // members), "one long training": steps, "one member": steps // members, "classical ensemble": members * (steps // members)}}


class AmplitudeKernel:
    """Overlap of rows used directly as amplitudes: (a.b)**2 / (|a||b|)**2. Few qubits, many gates to load."""

    def __call__(self, a, b):
        n = lambda v: v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-300)
        return (n(a) @ n(b).T) ** 2


def embeddings(features: int) -> dict[str, dict[str, Any]]:
    """Ways to load a row, with their cost and the kernel they give. Costs are for one circuit, before routing."""
    from .synthesis_a22 import lower_to_cnot, prepare_state
    angle = Model("angle", features, 0, features, tuple(Turn("Ry", (f,), feature=f) for f in range(features)), (0,))
    out = {"angle": (angle, FidelityKernel(angle, [])), "two layers": (feature_map(features), FidelityKernel(feature_map(features)))}
    if features > 1:
        m = feature_map(features, qubits=(features + 1) // 2)
        out["two layers on half the qubits"] = (m, FidelityKernel(m))
    r = {}
    for name, (m, k) in out.items():
        two = sum(len(t.qubits) == 2 for t in m.turns)
        r[name] = {"kernel": k, "qubits": m.n_qubits, "two_qubit_gates": two, "gates": len(m.turns), "model": m}
    size = max(1, math.ceil(math.log2(features)))
    v = np.ones(1 << size)
    v[features:] = 0
    v[:features] += _rng(0).normal(0, 0.1, features)
    low = lower_to_cnot(prepare_state(v / np.linalg.norm(v))[0])
    r["amplitude"] = {"kernel": AmplitudeKernel(), "qubits": size, "two_qubit_gates": low.count_ops().get("CNOT", 0), "gates": sum(low.count_ops().values()), "model": None}
    return r


def embedding_study(x, y, *, seeds: Sequence[int] = (0, 1, 2), ridges: Sequence[float] = (1e-2, 1e-1), max_two_qubit_gates: int | None = None) -> dict[str, Any]:
    """Every embedding gets the same trials. The choice is made with validation rows; the test rows only measure what was chosen."""
    options = embeddings(np.shape(x)[1])
    fits = [e for e in options if max_two_qubit_gates is None or 2 * options[e]["two_qubit_gates"] <= max_two_qubit_gates]
    if not fits:
        raise ValidationError("no embedding fits into the limit")
    trials = [(f"{e}, ridge {r}", kernel_ridge(options[e]["kernel"], r)) for e in fits for r in ridges]
    widths = np.geomspace(0.3, 3, len(fits))
    r = compare({"embedding": trials, "RBF kernel": [(f"width {w:.2f}, ridge {g}", kernel_ridge(rbf(w), g)) for w in widths for g in ridges]}, x, y, seeds=seeds)
    return {**r, "costs": {k: {a: b for a, b in v.items() if a not in ("kernel", "model")} for k, v in options.items()}, "too_large": [e for e in options if e not in fits], "chosen": [q["chosen"] for q in r["runs"] if q["family"] == "embedding"]}


def transfer_study(source: tuple, target: tuple, *, qubits: int = 2, layers: int = 2, steps: int = 80, seeds: Sequence[int] = (0, 1, 2)) -> dict[str, Any]:
    """Keep the first layer of a network trained on a large source set, and train only a head on the small target set.

    Heads: a circuit and a classical network with as many trained numbers. Controls: the same heads on an untrained first layer, and a network from scratch.
    """
    xs, ys = (np.asarray(v, dtype=float) for v in source)
    xt = np.asarray(target[0], dtype=float)
    if xs.shape[1] != xt.shape[1]:
        raise ValidationError("source and target need the same features")
    mean, spread = xs.mean(0), np.where(xs.std(0) == 0, 1, xs.std(0))
    body = mlp(xs.shape[1], qubits)
    base = stack(qubits, layers, features=qubits)
    model = Model("head", qubits, base.n_weights, qubits, base.turns, (0,))
    head = circuit_net(model)
    hidden = max(1, round((head.size - 1) / (qubits + 2)))
    small = mlp(qubits, hidden)
    kept = {}

    def pipeline(net, trained):
        def run(x, y, seed):
            if (seed, trained) not in kept:
                p = body.start(seed)
                kept[seed, trained] = minimise(body.loss((xs - mean) / spread, ys, "classification"), p, steps=200, rate=0.05)[0] if trained else p
            p = kept[seed, trained]
            inner = lambda z: np.tanh((z - mean) / spread @ p[0] + p[1]) * math.pi / 2
            f = net.fit(task="classification", steps=steps, rate=0.08)(inner(x), y, seed)
            g = lambda z: f(inner(z))
            g.size = net.size
            return g
        return run
    r = compare({"circuit head": [("transferred", pipeline(head, True))], "classical head": [("transferred", pipeline(small, True))], "circuit head, untrained body": [("random", pipeline(head, False))], "classical head, untrained body": [("random", pipeline(small, False))],
                 "network from scratch": [("scratch", mlp(xs.shape[1], qubits).fit(task="classification", steps=steps, rate=0.08))]}, xt, target[1], seeds=seeds, scale=False)
    return {**r, "trained_numbers": {"circuit head": head.size, "classical head": small.size, "network from scratch": body.size}, "source_rows": len(xs), "target_rows": len(xt)}


# ------------------------------------------------------------------ rows without labels
def kernel_novelty(kernel: Callable, normal, *, keep: float = 0.95) -> Callable[[np.ndarray], np.ndarray]:
    """Distance of a row from the span of the main directions of the normal rows in the space of the kernel. Larger is stranger."""
    a = np.asarray(normal, dtype=float)
    k = kernel(a, a)
    n = len(a)
    mean = k.mean(0)
    e, v = np.linalg.eigh(k - mean - mean[:, None] + mean.mean())
    e, v = np.maximum(e[::-1], 0), v[:, ::-1]
    count = int(np.searchsorted(np.cumsum(e) / e.sum(), keep) + 1)
    count = min(count, max(1, int((e > 1e-9 * e[0]).sum())))

    def score(z):
        c = kernel(z, a)
        centred = c - c.mean(1, keepdims=True) - mean + mean.mean()
        own = np.array([kernel(r[None], r[None])[0, 0] for r in z]) - 2 * c.mean(1) + mean.mean()
        return own - ((centred @ v[:, :count]) ** 2 / e[:count]).sum(1)
    return score


def isolation_forest(normal, *, trees: int = 100, sample: int = 256, seed: int = 0) -> Callable[[np.ndarray], np.ndarray]:
    """Rows that random cuts separate early are strange (Liu, Ting and Zhou, 2008)."""
    a, rng = np.asarray(normal, dtype=float), _rng(seed)
    size = min(sample, len(a))
    limit = math.ceil(math.log2(max(size, 2)))
    average = lambda n: 0.0 if n < 2 else 1.0 if n == 2 else 2 * (math.log(n - 1) + 0.5772156649015329) - 2 * (n - 1) / n

    def grow(rows, depth):
        spread = np.ptp(rows, axis=0) if len(rows) else np.zeros(a.shape[1])
        if depth >= limit or len(rows) < 2 or not spread.any():
            return depth + average(len(rows))
        f = int(rng.choice(np.flatnonzero(spread)))
        cut = rng.uniform(rows[:, f].min(), rows[:, f].max())
        left = rows[:, f] < cut
        return f, cut, grow(rows[left], depth + 1), grow(rows[~left], depth + 1)
    forest = [grow(a[rng.choice(len(a), size, replace=False)], 0) for _ in range(trees)]

    def depth(node, z, out, where):
        if not isinstance(node, tuple):
            out[where] += node
            return
        f, cut, left, right = node
        side = z[where, f] < cut
        depth(left, z, out, where[side]); depth(right, z, out, where[~side])

    def score(z):
        z = np.asarray(z, dtype=float)
        out = np.zeros(len(z))
        for t in forest:
            depth(t, z, out, np.arange(len(z)))
        return 2 ** (-out / trees / average(size))
    return score


def autoencoder_novelty(normal, *, hidden: int = 4, code: int = 1, steps: int = 400, seed: int = 0) -> Callable[[np.ndarray], np.ndarray]:
    """Error after squeezing a row through ``code`` numbers with a small network trained on the normal rows."""
    a = np.asarray(normal, dtype=float)
    n, rng = a.shape[1], _rng(seed)
    f = lambda p, x: ad.tanh(ad.tanh(Var(x) @ p[0] + p[1]) @ p[2] @ p[3] + p[4]) @ p[5] + p[6]
    p, _ = minimise(lambda *p: ((f(p, a) - a) ** 2).mean(), [rng.normal(0, 0.5, s) for s in ((n, hidden), (hidden,), (hidden, code), (code, hidden), (hidden,), (hidden, n), (n,))], steps=steps, rate=0.03)
    return lambda z: ((f([Var(v) for v in p], np.asarray(z, dtype=float)).value - z) ** 2).sum(1)


def novelty_study(normal, strange, *, kernel: Callable | None = None, seeds: Sequence[int] = (0, 1, 2), recall: float = 0.9) -> dict[str, Any]:
    """Trained on normal rows only; tested on new normal rows and the strange ones. Average precision and false reports at a fixed recall."""
    a, b = np.asarray(normal, dtype=float), np.asarray(strange, dtype=float)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1] or len(a) < 20 or len(b) < 5:
        raise ValidationError("need at least 20 normal and 5 strange rows with the same features")
    rows = []
    for seed in seeds:
        order = _rng(seed).permutation(len(a))
        train, test = a[order[: len(a) // 2]], np.vstack([a[order[len(a) // 2:]], b])
        y = np.r_[np.zeros(len(a) - len(a) // 2), np.ones(len(b))]
        mean, spread = train.mean(0), np.where(train.std(0) == 0, 1, train.std(0))
        s, t = (train - mean) / spread, (test - mean) / spread
        for name, f in (("quantum kernel", kernel_novelty(kernel or FidelityKernel(feature_map(a.shape[1])), s)), ("RBF kernel", kernel_novelty(rbf(1.0), s)), ("isolation forest", isolation_forest(s, seed=seed)), ("autoencoder", autoencoder_novelty(s, seed=seed))):
            v = f(t)
            rows.append({"method": name, "seed": seed, "average_precision": average_precision(y, v), "false_reports": false_positives_at(y, v, recall)})
    names = list(dict.fromkeys(r["method"] for r in rows))
    return {"table": {n: {k: float(np.mean([r[k] for r in rows if r["method"] == n])) for k in ("average_precision", "false_reports")} for n in names}, "runs": rows, "recall": recall, "chance_level": len(b) / (len(b) + len(a) - len(a) // 2), "seeds": list(seeds)}


def kernel_clusters(k, count: int, *, seed: int = 0, starts: int = 10) -> np.ndarray:
    """k-means in the space of a kernel matrix; the best of several starts."""
    k, rng, best = np.asarray(k, dtype=float), _rng(seed), None
    n = len(k)
    if not 2 <= count <= n:
        raise ValidationError("from 2 clusters to one per row")
    for _ in range(starts):
        centre = [int(rng.integers(n))]
        far = np.diag(k) + k[centre[0], centre[0]] - 2 * k[:, centre[0]]
        while len(centre) < count:
            p = np.maximum(far, 0)
            centre.append(int(rng.choice(n, p=p / p.sum()) if p.sum() > 0 else rng.integers(n)))
            far = np.minimum(far, np.diag(k) + k[centre[-1], centre[-1]] - 2 * k[:, centre[-1]])
        label = np.argmin([np.diag(k) + k[c, c] - 2 * k[:, c] for c in centre], axis=0)
        for _ in range(100):
            member = np.eye(count)[label]
            size = np.maximum(member.sum(0), 1e-300)
            d = np.diag(k)[:, None] - 2 * k @ member / size + np.einsum("ic,ij,jc->c", member, k, member) / size ** 2
            d[:, member.sum(0) == 0] = np.inf
            new = d.argmin(1)
            if (new == label).all():
                break
            label = new
        cost = float(d[np.arange(n), label].sum())
        if best is None or cost < best[0] - 1e-12:
            best = cost, label
    return best[1]


def adjusted_rand(a, b) -> float:
    """Agreement of two groupings, 1 if equal and 0 on average for random ones."""
    a, b = np.unique(a, return_inverse=True)[1], np.unique(b, return_inverse=True)[1]
    t = np.zeros((a.max() + 1, b.max() + 1))
    np.add.at(t, (a, b), 1)
    pairs = lambda v: float((v * (v - 1) / 2).sum())
    x, y, both, every = pairs(t.sum(1)), pairs(t.sum(0)), pairs(t), len(a) * (len(a) - 1) / 2
    mean = x * y / every
    return 1.0 if (x + y) / 2 == mean else (both - mean) / ((x + y) / 2 - mean)


def silhouette(x, label) -> float:
    """How much nearer rows are to their own group than to the next one, from -1 to 1."""
    x, label = np.asarray(x, dtype=float), np.asarray(label)
    d = np.sqrt(((x[:, None] - x[None]) ** 2).sum(-1))
    names, out = np.unique(label), []
    if len(names) < 2:
        return 0.0
    for i in range(len(x)):
        own = label == label[i]
        if own.sum() == 1:
            out.append(0.0)
            continue
        a, b = d[i, own].sum() / (own.sum() - 1), min(d[i, label == c].mean() for c in names if c != label[i])
        out.append((b - a) / max(a, b, 1e-300))
    return float(np.mean(out))


def cluster_study(x, count: int, *, truth=None, kernel: Callable | None = None, seeds: Sequence[int] = (0, 1, 2, 3, 4), starts: int = 1) -> dict[str, Any]:
    """Groups by a quantum kernel, an RBF kernel and plain distances. ``stability`` is the mean agreement between seeds; each seed also leaves out a tenth of the rows."""
    x = np.asarray(x, dtype=float)
    z = (x - x.mean(0)) / np.where(x.std(0) == 0, 1, x.std(0))
    methods = {"quantum kernel": kernel or FidelityKernel(feature_map(x.shape[1])), "RBF kernel": rbf(0.5), "k-means": lambda a, b: a @ b.T}
    out = {}
    for name, f in methods.items():
        start, labels = time.perf_counter(), []
        k = f(z, z)
        for s in seeds:
            keep = np.sort(_rng(s).permutation(len(x))[: max(count, math.ceil(0.9 * len(x)))])
            labels.append((keep, kernel_clusters(k[np.ix_(keep, keep)], count, seed=s, starts=starts)))
        agree = []
        for i in range(len(seeds)):
            for j in range(i):
                both, a, b = np.intersect1d(labels[i][0], labels[j][0], return_indices=True)
                agree.append(adjusted_rand(labels[i][1][a], labels[j][1][b]))
        out[name] = {"stability": float(np.mean(agree)), "silhouette": float(np.mean([silhouette(z[a], b) for a, b in labels])), "agreement_with_truth": None if truth is None else float(np.mean([adjusted_rand(np.asarray(truth)[a], b) for a, b in labels])),
                     "kernel_entries": len(x) ** 2, "seconds": time.perf_counter() - start}
    return {"table": out, "clusters": count, "starts": starts, "seeds": list(seeds)}


# ------------------------------------------------------------------ energies
def neural_energy(spins: int, field: float, *, hidden: int | None = None, steps: int = 300, rate: float = 0.03, samples: int = 2000, seed: int = 0) -> dict[str, Any]:
    """A small network as the wave function of the Ising chain in a transverse field: H = -sum Z Z - field * sum X, open ends.

    Trained on the exact energy over all states, then measured on fresh Metropolis samples that training never saw. Next to it: the exact
    ground energy, the best product state and a circuit (``stack``) trained in the same way. No sign problem arises for this chain.
    """
    if not 2 <= spins <= 10 or not field >= 0:
        raise ValidationError("2 to 10 spins and a field of at least 0")
    index = np.arange(1 << spins)
    z = np.array([1.0 - 2 * (index >> q & 1) for q in range(spins)]).T
    diagonal = -(z[:, 1:] * z[:, :-1]).sum(1)
    net = mlp(spins, hidden or 2 * spins)

    def energy(*p):
        a = ad.exp(net.forward(p, z) - net.forward(p, z).value.max())
        flips = sum(a * a[index ^ 1 << q] for q in range(spins))
        return ((a * a * diagonal).sum() - field * flips.sum()) / (a * a).sum()
    start = net.start(seed)
    p, losses = minimise(energy, start, steps=steps, rate=rate)
    log = net.forward([Var(v) for v in p], z).value
    local = diagonal - field * sum(np.exp(log[index ^ 1 << q] - log) for q in range(spins))
    rng = _rng(seed + 1)
    walkers = rng.integers(1 << spins, size=100)
    drawn = []
    for sweep in range(20 + max(1, samples // 100) * 3):
        for q in range(spins):
            new = walkers ^ 1 << q
            walkers = np.where(rng.random(100) < np.exp(np.minimum(0, 2 * (log[new] - log[walkers]))), new, walkers)
        if sweep >= 20 and (sweep - 20) % 3 == 2:
            drawn.append(local[walkers])
    drawn = np.array(drawn)
    h = np.diag(diagonal).astype(float)
    for q in range(spins):
        h[index, index ^ 1 << q] -= field
    a = np.linspace(0, math.pi / 2, 20001)  # each spin turned by the same angle from Z towards X
    product = float((-(spins - 1) * np.cos(a) ** 2 - field * spins * np.sin(a)).min())
    circuit = _circuit_energy(spins, field, diagonal, index, steps, rate, seed)
    return {"energy": losses[-1] if losses else float(energy(*map(Var, p)).value), "sampled_energy": float(drawn.mean()), "sampling_error": float(drawn.mean(0).std(ddof=1) / math.sqrt(drawn.shape[1])), "exact": float(np.linalg.eigvalsh(h)[0]), "product_state": product, "circuit": circuit, "parameters": net.size,
            "gradient": lambda: ad.check_gradient(energy, *start), "steps": steps, "seed": seed, "weights": p}


def _circuit_energy(n, field, diagonal, index, steps, rate, seed):
    m = stack(n, 3)
    x = np.zeros((1, 0))

    def slope(w):
        s = m.states(x, w)
        hs = diagonal * s - field * sum(s[:, index ^ 1 << q] for q in range(n))
        return float(np.vdot(s, hs).real), ad.pullback(m, x, w, hs, final=s)[0]
    w, losses = adam(slope, _rng(seed).normal(0, 0.3, m.n_weights), steps=steps, rate=rate)
    return {"energy": slope(w)[0], "weights": m.n_weights}


# ------------------------------------------------------------------ drawing new samples
def autoregressive(samples, bits: int, *, decay: float = 1e-2) -> np.ndarray:
    """Classical baseline for bit strings: each bit by logistic regression on the bits before it. Returns all probabilities."""
    k = np.asarray(samples)
    b = np.array([(k >> q & 1) for q in range(bits)], dtype=float).T
    index = np.arange(1 << bits)
    every = np.array([(index >> q & 1) for q in range(bits)], dtype=float).T
    p = np.ones(1 << bits)
    for q in range(bits):
        one = np.full(len(index), np.clip(b[:, q].mean(), 1e-3, 1 - 1e-3)) if q == 0 or np.ptp(b[:, q]) == 0 else logistic(decay)(b[:, :q], b[:, q], 0)(every[:, :q])
        p *= np.where(every[:, q] == 1, one, 1 - one)
    return p


def generator_study(samples, held_out, bits: int, *, kind: str = "adversarial", steps: int = 150, seeds: Sequence[int] = (0, 1, 2), draws: int = 1000) -> dict[str, Any]:
    """Experimental. A circuit that draws bit strings, trained against a judge (``adversarial``), by likelihood (``born``) or as a thermal state (``boltzmann``).

    Reports the distance of drawn samples to held-out ones, their diversity and the spread over seeds, next to classical generators and to the noise of the data.
    At most 6 bits and 1000 steps.
    """
    from .generative_a24 import BoltzmannMachine, _counts, adversarial_generator, brick, w_probability
    if kind not in ("adversarial", "born", "boltzmann") or not 2 <= bits <= 6 or not 1 <= steps <= 1000 or not seeds:
        raise ValidationError("kind 'adversarial', 'born' or 'boltzmann', 2 to 6 bits and up to 1000 steps")
    train, test = _counts(samples, bits), _counts(held_out, bits)
    distance = lambda p, q: float(np.abs(p - q).sum() / 2)
    entropy = lambda p: float(-(p[p > 0] * np.log2(p[p > 0])).sum())

    def result(p, seed):
        p = np.maximum(p, 0) / np.maximum(p, 0).sum()
        drawn = _rng(seed + 100).multinomial(draws, p) / draws
        return {"seed": seed, "distance": distance(drawn, test), "diversity": entropy(drawn), "different": int((drawn > 0).sum()), "outside_data": float(drawn[(train + test) == 0].sum())}

    def quantum_one(seed):
        if kind == "adversarial":
            r = adversarial_generator(samples, bits, steps=steps, seed=seed)
            return w_probability(r["model"], r["weights"]), r["model"].n_weights
        if kind == "boltzmann":
            m = BoltzmannMachine(bits)
            w, _ = adam(lambda v: m.loss_and_gradient(v, train), _rng(seed).normal(0, 0.1, len(m.terms)), steps=steps, rate=0.1)
            return m.probabilities(w), len(w)
        m = brick(bits, 3)
        [w], _ = minimise(lambda w: -(ad.log(probabilities(m, np.zeros((1, 0)), w)[0] + 1e-6) * train).sum(), [_rng(seed).normal(0, 0.3, m.n_weights)], steps=steps, rate=0.05)
        return w_probability(m, w), m.n_weights
    ones = [(np.asarray(samples) >> q & 1).mean() for q in range(bits)]
    index = np.arange(1 << bits)
    independent = np.prod([np.where(index >> q & 1, ones[q], 1 - ones[q]) for q in range(bits)], axis=0)
    machine = BoltzmannMachine(bits, quantum=False)
    cw, _ = adam(lambda v: machine.loss_and_gradient(v, train), np.zeros(len(machine.terms)), steps=300, rate=0.1)
    fits = [quantum_one(s) for s in seeds]
    runs = {"circuit": [result(p, s) for (p, _), s in zip(fits, seeds)]}
    for name, p in (("independent bits", independent), ("autoregressive", autoregressive(samples, bits)), ("classical Boltzmann machine", machine.probabilities(cw)), ("the training data", train)):
        runs[name] = [result(p, s) for s in seeds]
    table = {n: {**{k: float(np.mean([r[k] for r in v])) for k in ("distance", "diversity", "different", "outside_data")}, "distance_spread": float(np.std([r["distance"] for r in v], ddof=1)) if len(seeds) > 1 else math.nan} for n, v in runs.items()}
    return {"kind": kind, "table": table, "runs": runs, "held_out_diversity": entropy(test), "parameters": {"circuit": fits[0][1], "autoregressive": bits * (bits + 1) // 2, "classical Boltzmann machine": len(cw)}, "draws": draws, "steps": steps, "seeds": list(seeds), "status": "experimental; simulation without noise"}


def tempered_samples(weights, units: int, count: int, *, seed: int = 0, chains: int = 8, sweeps: int = 5) -> np.ndarray:
    """Samples of a classical Boltzmann machine by Gibbs steps on copies at several temperatures that exchange places. The strong classical sampler."""
    w, rng = np.asarray(weights, dtype=float), _rng(seed)
    if w.shape != (units * (units + 1) // 2,):
        raise ValidationError("weights: one per unit and one per pair")
    field, pair, k = w[:units], np.zeros((units, units)), units
    for a in range(units):
        for b in range(a + 1, units):
            pair[a, b] = pair[b, a] = w[k]
            k += 1
    beta = np.linspace(0.1, 1, chains)
    s = rng.choice([-1.0, 1.0], (count, chains, units))
    energy = lambda s: s @ field + 0.5 * np.einsum("...i,ij,...j->...", s, pair, s)
    for _ in range(20 * sweeps):
        for q in range(units):
            up = 1 / (1 + np.exp(-2 * beta * (field[q] + s @ pair[q])))
            s[:, :, q] = np.where(rng.random((count, chains)) < up, 1.0, -1.0)
        e = energy(s)
        for c in range(chains - 1):
            swap = rng.random(count) < np.exp(np.minimum(0, (beta[c + 1] - beta[c]) * (e[:, c] - e[:, c + 1])))
            s[swap, c], s[swap, c + 1] = s[swap, c + 1].copy(), s[swap, c].copy()
            e[swap, c], e[swap, c + 1] = e[swap, c + 1].copy(), e[swap, c].copy()
    return ((s[:, -1] < 0) @ (1 << np.arange(units))).astype(int)


# ------------------------------------------------------------------ decisions, compression
def policy_study(task, *, steps: Sequence[int] = (5, 10, 20, 40), episodes: int = 20, length: int = 20, seeds: Sequence[int] = (0, 1, 2), goal: float = 0.9) -> dict[str, Any]:
    """A circuit as policy, a table policy and Q-learning after the same numbers of episodes; spread over seeds, and the episodes needed for ``goal``.

    The goal is a share of the way from the random to the best policy.
    """
    from .generative_a24 import learn_policy
    ns, na = task.reward.shape
    curve = {"circuit": [], "table policy": [], "Q-learning": []}

    def q_learning(total, seed):
        rng, q = _rng(seed), np.zeros((ns, na))
        seen = np.zeros((ns, na))
        for e in range(total):
            s, explore = task.start, max(0.05, 1 - e / max(1, 0.7 * total))
            for _ in range(length):
                a = int(rng.integers(na)) if rng.random() < explore else int(q[s].argmax())
                t = int(rng.choice(ns, p=task.move[s, a]))
                seen[s, a] += 1
                q[s, a] += (task.reward[s, a] + task.discount * q[t].max() - q[s, a]) / seen[s, a] ** 0.6
                s = t
        return task.value(np.eye(na)[q.argmax(1)])
    for n in steps:
        r = learn_policy(task, steps=n, episodes=episodes, length=length, seeds=seeds)
        curve["circuit"].append(r["values"]["quantum"]); curve["table policy"].append(r["values"]["table"])
        curve["Q-learning"].append([q_learning(n * episodes, s) for s in seeds])
    best, chance = task.best(), task.value(np.full((ns, na), 1 / na))
    limit = chance + goal * (best - chance)
    out = {}
    for name, v in curve.items():
        mean = np.mean(v, axis=1)
        hit = [n * episodes for n, m in zip(steps, mean) if m >= limit]
        out[name] = {"value": mean.tolist(), "variance": np.var(v, axis=1, ddof=1).tolist(), "episodes_to_goal": hit[0] if hit else None}
    return {"table": out, "episodes": [n * episodes for n in steps], "best": best, "random": chance, "goal": limit, "seeds": list(seeds)}


def compression_study(states, latents: Sequence[int], *, steps: int = 150, seeds: Sequence[int] = (0, 1, 2)) -> list[dict[str, Any]]:
    """A quantum autoencoder and the best classical projection at the same size: fidelity on held-out states, what is stored and what it costs."""
    from .generative_a24 import autoencoder
    rows = []
    n = round(math.log2(np.shape(states)[1]))
    for k in latents:
        r = [autoencoder(states, k, steps=steps, seed=s) for s in seeds]
        m = r[0]["model"]
        rows.append({"latent_qubits": k, "fidelity": float(np.mean([v["fidelity"]["test"] for v in r])), "spread": float(np.std([v["fidelity"]["test"] for v in r], ddof=1)) if len(seeds) > 1 else math.nan, "classical_projection": float(np.mean([v["classical_projection_test"] for v in r])),
                     "numbers_per_state": {"circuit": 0, "projection": 2 << k}, "numbers_shared": {"circuit": m.n_weights, "projection": 2 << (n + k)}, "gates": len(m.turns), "training_circuits": steps * r[0]["rows"][0] * (1 + 2 * m.n_weights), "qubits": n})
    return rows


__all__ = ["state_metric", "natural_study", "stack", "shot_training", "gradient_spread", "layerwise_study", "Noise", "NoisyModel", "noise_aware_study", "ensemble", "ensemble_study", "AmplitudeKernel", "embeddings", "embedding_study", "transfer_study", "kernel_novelty", "isolation_forest", "autoencoder_novelty", "novelty_study",
           "kernel_clusters", "adjusted_rand", "silhouette", "cluster_study", "neural_energy", "autoregressive", "generator_study", "tempered_samples", "policy_study", "compression_study"]
