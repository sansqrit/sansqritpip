"""Fair comparisons: the same rows, the same number of trials, and test rows that are used once.

A candidate is a function ``fit(x, y, seed)`` that returns ``predict(x)``. Families of candidates (one quantum, some classical)
go into ``compare``: for every seed it splits the rows, scales the features with numbers from the training part only, picks one
candidate of each family by its validation score, and then looks at the test part once. All trials are kept in the result.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from . import autodiff_a28 as ad
from .autodiff_a28 import Var, minimise, quantum
from .errors import ResourceLimitExceeded, ValidationError
from .learn_a24 import Model

Fit = Callable[[np.ndarray, np.ndarray, int], Callable[[np.ndarray], np.ndarray]]


# ------------------------------------------------------------------ metrics
def _pair(y, p):
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    if y.ndim != 1 or y.shape != p.shape or not len(y) or not np.isfinite(p).all() or not np.isfinite(y).all():
        raise ValidationError("need one finite prediction per label")
    return y, p


def _positive(y):
    if not np.isin(y, (0, 1)).all():
        raise ValidationError("labels must be 0 and 1")
    return y == 1


def auc(y, score) -> float:
    """Chance that a positive row gets a higher score than a negative one; ties count half."""
    from scipy.stats import rankdata
    y, s = _pair(y, score)
    pos = _positive(y)
    a, b = int(pos.sum()), int((~pos).sum())
    return float((rankdata(s)[pos].sum() - a * (a + 1) / 2) / (a * b)) if a and b else math.nan


def average_precision(y, score) -> float:
    """Area under the precision-recall steps, with equal scores taken together."""
    y, s = _pair(y, score)
    pos = _positive(y)
    if not pos.any():
        return math.nan
    order = np.argsort(-s, kind="stable")
    last = np.append(np.flatnonzero(np.diff(s[order])), len(s) - 1)
    hits = np.cumsum(pos[order])[last]
    return float(np.sum(np.diff(np.append(0, hits)) * hits / (last + 1)) / pos.sum())


def false_positives_at(y, score, recall: float = 0.9) -> float:
    """Share of negative rows that are reported when the threshold finds at least ``recall`` of the positive ones."""
    y, s = _pair(y, score)
    pos = _positive(y)
    if not pos.any() or pos.all() or not 0 < recall <= 1:
        raise ValidationError("need both labels and a recall above 0 and up to 1")
    limit = np.sort(s[pos])[::-1][math.ceil(recall * pos.sum() - 1e-12) - 1]
    return float(np.mean(s[~pos] >= limit))


def calibration_error(y, probability, *, bins: int = 10) -> float:
    """Mean gap between the predicted probability and the observed frequency, over equal bins."""
    y, p = _pair(y, probability)
    _positive(y)
    k = np.clip((p * bins).astype(int), 0, bins - 1)
    return float(sum(abs(p[k == b].sum() - y[k == b].sum()) for b in range(bins)) / len(y))


def classification_metrics(y, probability) -> dict[str, float]:
    y, p = _pair(y, probability)
    pos = _positive(y)
    if p.min() < -1e-9 or p.max() > 1 + 1e-9:
        raise ValidationError("probabilities must lie between 0 and 1")
    p = np.clip(p, 0, 1)
    said = p >= 0.5
    hit = int((said & pos).sum())
    q = np.clip(p, 1e-12, 1 - 1e-12)
    return {"accuracy": float(np.mean(said == pos)), "f1": 2 * hit / (said.sum() + pos.sum()) if said.sum() + pos.sum() else 0.0, "auc": auc(y, p), "brier": float(np.mean((p - y) ** 2)), "log_loss": float(-np.mean(np.where(pos, np.log(q), np.log(1 - q)))),
            "calibration_error": calibration_error(y, p)}


def regression_metrics(y, prediction) -> dict[str, float]:
    y, p = _pair(y, prediction)
    spread = np.sum((y - y.mean()) ** 2)
    return {"rmse": float(np.sqrt(np.mean((y - p) ** 2))), "mae": float(np.mean(np.abs(y - p))), "r2": float(1 - np.sum((y - p) ** 2) / spread) if spread else math.nan}


# ------------------------------------------------------------------ networks
class Net:
    """Trained arrays and a function from rows to one number per row. Everything classical here runs through the same optimiser as the circuits."""

    def __init__(self, name: str, shapes: Sequence[tuple], forward: Callable[[list[Var], np.ndarray], Var], *, spread: float = 0.5, kind: str = "classical"):
        self.name, self.shapes, self.forward, self.spread, self.kind = name, [tuple(s) for s in shapes], forward, spread, kind
        self.size = sum(math.prod(s) for s in self.shapes)

    def start(self, seed: int) -> list[np.ndarray]:
        rng = np.random.default_rng(seed)
        return [rng.normal(0, self.spread, s) for s in self.shapes]

    def loss(self, x, y, task: str) -> Callable[..., Var]:
        if task == "classification":
            return lambda *p: _logistic(self.forward(p, x), y)
        return lambda *p: ((self.forward(p, x) - y) ** 2).mean()

    def fit(self, *, task: str, steps: int = 150, rate: float = 0.05, decay: float = 0.0) -> Fit:
        def run(x, y, seed):
            p, losses = minimise(self.loss(x, y, task), self.start(seed), steps=steps, rate=rate, decay=decay)
            return self.predictor(p, task, losses)
        return run

    def predictor(self, p, task: str, losses=()):
        def predict(x):
            out = self.forward([Var(v) for v in p], x).value
            return 0.5 * (1 + np.tanh(out / 2)) if task == "classification" else out
        predict.parameters, predict.losses, predict.size = p, list(losses), self.size
        return predict


def _logistic(out: Var, y) -> Var:
    return (ad.softplus(out) - out * y).mean()


def circuit_net(model: Model, *, readout: Sequence[int] | None = None) -> Net:
    """Mean <Z> of the readout qubits, with a trained slope and offset: a variational classifier (VQC) or regressor (VQR)."""
    q = model.readout if readout is None else tuple(readout)

    def forward(p, x):
        return quantum(model, x, p[0], qubits=q).mean(1) * (3 * (1 + p[1][0])) + p[1][1]
    return Net(model.name, [(model.n_weights,), (2,)], forward, kind="quantum")


def hybrid_net(features: int, model: Model) -> Net:
    """Classical layer, circuit, classical layer; trained together."""
    def forward(p, x):
        inner = ad.tanh(ad._var(x) @ p[0] + p[1]) * math.pi
        return (quantum(model, inner, p[2]) @ p[3])[:, 0] + p[4][0]
    return Net(f"hybrid network with {model.name}", [(features, model.n_features), (model.n_features,), (model.n_weights,), (model.n_qubits, 1), (1,)], forward, kind="quantum")


def mlp(features: int, hidden: int = 8) -> Net:
    return Net(f"network with {hidden} hidden units", [(features, hidden), (hidden,), (hidden, 1), (1,)], lambda p, x: (ad.tanh(ad._var(x) @ p[0] + p[1]) @ p[2])[:, 0] + p[3][0])


def conv_net(length: int, *, width: int = 3, channels: int = 3) -> Net:
    """One convolution over neighbours, then the mean over places: the classical counterpart of ``learn_a24.convolutional``."""
    index = (np.arange(length)[:, None] + np.arange(width)) % length
    return Net(f"convolutional network with {channels} channels", [(width, channels), (channels,), (channels, 1), (1,)], lambda p, x: (ad.tanh(ad._var(x)[:, index] @ p[0] + p[1]).mean(1) @ p[2])[:, 0] + p[3][0])


def recurrent_net(steps: int, hidden: int = 4) -> Net:
    """Elman network: one value of the sequence at a time."""
    def forward(p, x):
        x = ad._var(x)
        h = Var(np.zeros((x.shape[0], hidden)))
        for t in range(steps):
            h = ad.tanh(x[:, t:t + 1] @ p[0] + h @ p[1] + p[2])
        return (h @ p[3])[:, 0] + p[4][0]
    return Net(f"recurrent network with {hidden} units", [(1, hidden), (hidden, hidden), (hidden,), (hidden, 1), (1,)], forward)


def _edges(nodes: int):
    pairs = [(a, b) for a in range(nodes) for b in range(a + 1, nodes)]
    where = np.zeros((nodes, nodes), dtype=int)
    for k, (a, b) in enumerate(pairs):
        where[a, b] = where[b, a] = k
    return pairs, where


def graph_net(nodes: int, *, hidden: int = 4, layers: int = 2) -> Net:
    """Message passing: every node adds up its neighbours. Same input format as ``learn_a24.graph_network``."""
    _, where = _edges(nodes)
    off = 1 - np.eye(nodes)

    def forward(p, x):
        x = ad._var(x)
        links = x[:, nodes:][:, where] * off
        h = ad.tanh(x[:, :nodes].reshape(-1, nodes, 1) @ p[0] + p[1])
        for k in range(layers):
            a, b, c = p[2 + 3 * k:5 + 3 * k]
            h = ad.tanh(h @ a + links @ h @ b + c)
        return (h.mean(1) @ p[-2])[:, 0] + p[-1][0]
    return Net(f"graph neural network with {hidden} units", [(1, hidden), (hidden,)] + [(hidden, hidden), (hidden, hidden), (hidden,)] * layers + [(hidden, 1), (1,)], forward)


def tensor_net(features: int, *, bond: int = 3) -> Net:
    """A chain of tensors (matrix product state) on [cos, sin] of each feature. A classical calculation inspired by quantum states."""
    def forward(p, x):
        x = ad._var(x)
        waves = ad.stack([ad.cos(x * (math.pi / 4)), ad.sin(x * (math.pi / 4))], 2)
        v = Var(np.eye(1, bond)[None] * np.ones((x.shape[0], 1, 1)))
        for f in range(features):
            site = p[0][f] + np.stack([np.eye(bond), np.zeros((bond, bond))])  # starts near the identity, so long chains neither vanish nor explode
            v = v @ (waves[:, f:f + 1, :] @ site.reshape(2, bond * bond)).reshape(-1, bond, bond)
        return (v @ p[1])[:, 0, 0] + p[2][0]
    return Net(f"tensor network with bond {bond} (classical)", [(features, 2, bond, bond), (bond, 1), (1,)], forward, spread=0.2)


# ------------------------------------------------------------------ classical methods without gradients
def linear(ridge: float = 1e-2) -> Fit:
    """Ridge regression; for labels 0 and 1 it is clipped to a probability."""
    def run(x, y, seed):
        a = np.column_stack([np.ones(len(x)), x])
        w = np.linalg.solve(a.T @ a + ridge * len(x) * np.diag([0.0] + [1.0] * x.shape[1]), a.T @ y)
        return _maybe_probability(lambda z: np.column_stack([np.ones(len(z)), z]) @ w, y)
    return run


def logistic(decay: float = 1e-2) -> Fit:
    """Logistic regression, solved to the optimum by Newton steps."""
    def run(x, y, seed):
        a, w = np.column_stack([np.ones(len(x)), x]), np.zeros(x.shape[1] + 1)
        r = decay * len(x) * np.diag([1e-6] + [1.0] * x.shape[1])
        for _ in range(100):
            p = 0.5 * (1 + np.tanh(a @ w / 2))
            step = np.linalg.solve((a.T * (p * (1 - p) + 1e-9)) @ a + r, a.T @ (p - y) + r @ w)
            w = w - step
            if np.abs(step).max() < 1e-10:
                break
        return lambda z: 0.5 * (1 + np.tanh(np.column_stack([np.ones(len(z)), z]) @ w / 2))
    return run


def kernel_ridge(kernel: Callable[..., np.ndarray], ridge: float = 1e-2) -> Fit:
    """Kernel ridge regression. ``kernel(a, b)`` gives the matrix; an object with ``fit(x, y, seed)`` is trained first, on the training rows."""
    def run(x, y, seed):
        k = kernel.fit(x, y, seed) if hasattr(kernel, "fit") else kernel
        m = k(x, x)
        c = np.linalg.solve(m + ridge * np.trace(m) / len(x) * np.eye(len(x)), y - y.mean())
        return _maybe_probability(lambda z: k(z, x) @ c + y.mean(), y)
    return run


def rbf(width: float = 1.0) -> Callable:
    return lambda a, b: np.exp(-np.maximum(0, (a ** 2).sum(1)[:, None] + (b ** 2).sum(1)[None] - 2 * a @ b.T) / (2 * width ** 2 * a.shape[1]))


def nearest(k: int = 5) -> Fit:
    def run(x, y, seed):
        return lambda z: y[np.argsort(((z[:, None] - x[None]) ** 2).sum(-1), axis=1, kind="stable")[:, :k]].mean(1)
    return run


def _maybe_probability(f, y):
    return (lambda z: np.clip(f(z), 0, 1)) if np.isin(y, (0, 1)).all() else f


def constant(x, y, seed):
    """Always the training mean: every useful method must be better."""
    return lambda z: np.full(len(z), float(np.mean(y)))


def classical_families(features: int, task: str = "classification", *, trials: int = 4, steps: int = 150) -> dict[str, list[tuple[str, Fit]]]:
    """Common classical methods with ``trials`` settings each."""
    if not 1 <= trials <= 8:
        raise ValidationError("1 to 8 trials")
    grid = [10.0 ** e for e in (-2, -1, -3, 0, -4, 1, -5, 2)]
    shapes = [(1.0, 1e-2), (0.5, 1e-2), (2.0, 1e-3), (1.0, 1e-1), (0.3, 1e-1), (3.0, 1e-4), (0.5, 1e-3), (2.0, 1e-1)]
    nets = [(8, 0.0), (4, 0.0), (8, 0.1), (16, 0.0), (16, 0.1), (4, 0.1), (8, 0.5), (16, 0.5)]
    first = {"logistic regression": [(f"decay {g}", logistic(g)) for g in grid[:trials]]} if task == "classification" else {"linear ridge regression": [(f"ridge {g}", linear(g)) for g in grid[:trials]]}
    return {**first, "RBF kernel": [(f"width {w}, ridge {r}", kernel_ridge(rbf(w), r)) for w, r in shapes[:trials]],
            "small network": [(f"{h} units, decay {d}", mlp(features, h).fit(task=task, steps=steps, decay=d)) for h, d in nets[:trials]]}


# ------------------------------------------------------------------ comparison
def split(n: int, seed: int, *, y=None, groups=None, time_order: bool = False, validation: float = 0.25, test: float = 0.25) -> dict[str, np.ndarray]:
    """Rows for training, validation and test. With ``y`` in equal shares per label, with ``groups`` never the same group twice, in time order the test is last."""
    if type(n) is not int or n < 8 or validation <= 0 or test <= 0 or validation + test >= 0.9:
        raise ValidationError("at least 8 rows, and shares that leave a training part")
    rng = np.random.default_rng(seed)
    cut = lambda k: (max(1, round(k * test)), max(1, round(k * validation)))
    if time_order:
        a, b = cut(n)
        parts = [np.arange(n)[n - a:], np.arange(n)[n - a - b:n - a], np.arange(n)[:n - a - b]]
    elif groups is not None:
        groups = np.asarray(groups)
        names = rng.permutation(np.unique(groups))
        if len(groups) != n or len(names) < 3:
            raise ValidationError("need one group per row and at least three groups")
        a, b = cut(len(names))
        parts = [np.flatnonzero(np.isin(groups, g)) for g in (names[:a], names[a:a + b], names[a + b:])]
    else:
        parts = [[], [], []]
        for label in (np.unique(y) if y is not None else [None]):
            rows = rng.permutation(n if label is None else np.flatnonzero(np.asarray(y) == label))
            a, b = cut(len(rows))
            for part, piece in zip(parts, (rows[:a], rows[a:a + b], rows[a + b:])):
                part.extend(piece.tolist())
        parts = [np.sort(np.array(p, dtype=int)) for p in parts]
    if any(not len(p) for p in parts):
        raise ValidationError("too few rows for this split")
    return dict(zip(("test", "validation", "train"), parts))


def compare(families: Mapping[str, Sequence[tuple[str, Fit]]], x, y, *, task: str = "classification", metric: str | None = None, seeds: Sequence[int] = (0, 1, 2), groups=None, time_order: bool = False, scale: bool = True, equal_trials: bool = True,
            quantum_family: str | None = None) -> dict[str, Any]:
    """Choose one candidate per family on validation rows and test it once, for each seed. The first family is compared with the best other one.

    Classification uses labels 0 and 1. ``metric`` decides on validation and in the verdict (default: AUC or RMSE).
    With ``time_order`` the rows are a series: training is always earlier than the test, and each seed tests the next tenth of the series.
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.ndim != 2 or y.shape != (len(x),) or not np.isfinite(x).all() or not np.isfinite(y).all() or task not in ("classification", "regression") or len(families) < 2 or not seeds:
        raise ValidationError("need finite rows, one label each, a task, seeds and at least two families")
    if task == "classification":
        _positive(y)
    if len(x) > 5000:
        raise ResourceLimitExceeded("at most 5000 rows")
    metric = metric or ("auc" if task == "classification" else "rmse")
    counts = {k: len(v) for k, v in families.items()}
    if not all(counts.values()) or equal_trials and len(set(counts.values())) > 1:
        raise ValidationError(f"every family needs the same number of trials, got {counts}")
    measure = classification_metrics if task == "classification" else regression_metrics
    if metric not in measure(np.array([0.0, 1.0]), np.array([0.2, 0.7])):
        raise ValidationError(f"unknown metric {metric}")
    better = 1 if metric in ("accuracy", "f1", "auc", "r2") else -1
    first = quantum_family or next(iter(families))
    if first not in families:
        raise ValidationError(f"no family {first}")
    runs = []
    for k, seed in enumerate(seeds):
        # In time order every further seed looks at a later part: the tests follow each other and never overlap.
        used = len(x) - (len(seeds) - 1 - k) * max(1, round(len(x) * 0.1)) if time_order else len(x)
        part = split(used, seed, y=y if task == "classification" and groups is None and not time_order else None, groups=groups, time_order=time_order, **({"test": 0.1 * len(x) / used, "validation": 0.15} if time_order else {}))
        a = part["train"]
        mean, spread = (x[a].mean(0), x[a].std(0)) if scale else (0.0, 1.0)
        z = (x - mean) / np.where(spread == 0, 1, spread)
        for family, candidates in families.items():
            trials, best = [], None
            for label, fit in candidates:
                start = time.perf_counter()
                f = fit(z[a], y[a], seed)
                seconds = time.perf_counter() - start
                value = measure(y[part["validation"]], f(z[part["validation"]]))[metric]
                trials.append({"candidate": label, "validation": value, "fit_seconds": seconds, "parameters": getattr(f, "size", None)})
                if not math.isnan(value) and (best is None or better * value > better * best[0]):
                    best = value, label, f
            if best is None:
                raise ValidationError(f"{family} has no usable candidate; the validation part needs both labels")
            start = time.perf_counter()
            p = best[2](z[part["test"]])
            runs.append({"seed": seed, "family": family, "chosen": best[1], "trials": trials, "test": measure(y[part["test"]], p), "predict_seconds": time.perf_counter() - start, "rows": {k: len(v) for k, v in part.items()},
                         "test_rows": hashlib.sha256(part["test"].astype("<i8").tobytes()).hexdigest()[:16]})
    names = list(families)
    table = {f: {k: float(np.mean([r["test"][k] for r in runs if r["family"] == f])) for k in runs[0]["test"]} for f in names}
    spread = {f: float(np.std([r["test"][metric] for r in runs if r["family"] == f], ddof=1)) if len(seeds) > 1 else math.nan for f in names}
    others = [f for f in names if f != first]
    rival = max(others, key=lambda f: better * table[f][metric])
    gaps = np.array([better * (r["test"][metric] - s["test"][metric]) for r in runs if r["family"] == first for s in runs if s["family"] == rival and s["seed"] == r["seed"]])
    low, high = _interval(gaps)
    # The history holds everything that must be the same when the study is repeated; times are left out.
    history = [{k: ([{a: b for a, b in t.items() if a != "fit_seconds"} for t in v] if k == "trials" else v) for k, v in r.items() if k != "predict_seconds"} for r in runs]
    return {"task": task, "metric": metric, "table": table, "spread": spread, "compared": first, "best_other": rival, "gain": float(gaps.mean()), "gain_interval": [low, high],
            "verdict": f"{first} better on this data" if low > 0 else f"{rival} better on this data" if high < 0 else "no clear difference", "runs": runs, "seeds": list(seeds), "trials_per_family": counts,
            "history_sha256": hashlib.sha256(json.dumps(history, sort_keys=True).encode()).hexdigest(), "scope": "classical simulation on this data set; not evidence of a quantum advantage"}


def _interval(gaps) -> tuple[float, float]:
    """95 percent interval of the mean over seeds (Student). The splits share rows, so it is rather too narrow than too wide."""
    from scipy.stats import t
    n = len(gaps)
    if n < 2:
        return -math.inf, math.inf
    half = float(t.ppf(0.975, n - 1) * gaps.std(ddof=1) / math.sqrt(n))
    return float(gaps.mean() - half), float(gaps.mean() + half)


# ------------------------------------------------------------------ data with a known answer
def dataset(kind: str, rows: int = 120, *, seed: int = 0, noise: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
    """Synthetic data. ``moons``, ``rings``, ``linear``, ``bars`` (8 places), ``graphs`` (5 nodes; label: has a triangle), ``waves`` (forecast), ``curve`` (regression)."""
    if not 8 <= rows <= 100_000 or noise < 0:
        raise ValidationError("8 to 100000 rows and noise of at least 0")
    rng = np.random.default_rng(seed)
    y = np.arange(rows) % 2
    if kind == "moons":
        a = rng.uniform(0, math.pi, rows)
        x = np.column_stack([np.where(y, 1 - np.cos(a), np.cos(a)), np.where(y, 0.5 - np.sin(a), np.sin(a))])
    elif kind == "rings":
        a, r = rng.uniform(0, 2 * math.pi, rows), np.where(y, 1.0, 0.45)
        x = np.column_stack([r * np.cos(a), r * np.sin(a)])
    elif kind == "linear":
        x = rng.normal(size=(rows, 3))
        y = (x @ [1.0, -2.0, 0.5] + noise * rng.normal(size=rows) > 0).astype(int)
        return x, y.astype(float)
    elif kind == "bars":  # one block of three neighbours, or three single places
        x = np.zeros((rows, 8))
        for k in range(rows):
            s = rng.integers(8)
            x[k, (s + (np.arange(3) if y[k] else np.array([0, 2, 5]))) % 8] = 1
    elif kind == "graphs":
        pairs, _ = _edges(5)
        x, found = [], [0, 0]
        while len(x) < rows:
            e = rng.random(10) < 0.4
            m = np.zeros((5, 5))
            for on, (a, b) in zip(e, pairs):
                m[a, b] = m[b, a] = on
            label = int(np.trace(m @ m @ m) > 0)
            if found[label] < (rows + 1 - label) // 2:
                found[label] += 1
                x.append(np.concatenate([m.sum(0) / 4, e, [label]]))
        x = np.array(x)
        return x[:, :-1], x[:, -1]
    elif kind == "waves":
        t = np.arange(rows + 6)
        v = np.sin(t / 3) + 0.5 * np.sin(t / 1.7 + 1) + noise * rng.normal(size=len(t))
        return np.stack([v[k:k + 6] for k in range(rows)]), v[6:]
    elif kind == "curve":
        x = rng.uniform(-1, 1, (rows, 2))
        return x, np.sin(3 * x[:, 0]) * x[:, 1] + noise * rng.normal(size=rows)
    else:
        raise ValidationError(f"unknown data set {kind}")
    return x + noise * rng.normal(size=x.shape), y.astype(float)


__all__ = ["auc", "average_precision", "false_positives_at", "calibration_error", "classification_metrics", "regression_metrics", "Net", "circuit_net", "hybrid_net", "mlp", "conv_net", "recurrent_net", "graph_net", "tensor_net", "linear", "logistic", "kernel_ridge",
           "rbf", "nearest", "constant", "classical_families", "split", "compare", "dataset"]
