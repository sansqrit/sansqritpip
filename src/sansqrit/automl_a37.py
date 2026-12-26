"""Learning with one call: rows in, a tested model out, and the classical methods that it had to beat.

``AutoQML`` tries circuits, quantum kernels and classical methods with the same number of trials, picks one by a fixed rule and scores it
once on rows that nothing else has seen. It often picks a classical method, and then says so. ``embed`` loads rows into circuits,
``kernel_errors`` says what an approximate kernel costs in accuracy, ``benchmark`` reports losses as plainly as wins, and
``same_in_all_frameworks`` trains one circuit in every installed framework and compares the results.
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from .errors import ResourceLimitExceeded, SansqritRuntimeError, ValidationError
from .kernels_a28 import FidelityKernel, LandmarkKernel, RepairedKernel, feature_map
from .learn_a24 import Model, reuploading
from .modelops_a28 import choose_model
from .quantum.circuit_ir import CircuitIR
from .study_a28 import circuit_net, classical_families, classification_metrics, compare, kernel_ridge, rbf, regression_metrics
from .train_a28 import AmplitudeKernel

__all__ = ["AutoQML", "BasisKernel", "Embedding", "benchmark", "embed", "encoding_study", "kernel_errors", "same_in_all_frameworks"]


# ------------------------------------------------------------------ loading rows
@dataclass(frozen=True)
class Embedding:
    """One circuit per row. ``lost`` says what the state no longer knows about the row: its length, or what rounding took away."""

    kind: str
    qubits: int
    circuits: tuple[CircuitIR, ...]
    lost: np.ndarray
    report: dict[str, Any] = field(default_factory=dict)


def _finite(rows) -> np.ndarray:
    try:
        x = np.asarray(rows, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValidationError("rows must be numbers, with as many in each row") from exc
    if x.ndim != 2 or not x.size or not np.isfinite(x).all():
        raise ValidationError("need a table with two axes, rows and features, of finite numbers")
    if len(x) > 10_000:
        raise ResourceLimitExceeded("at most 10000 rows at once")
    return x


def _levels(x, bits, low, high):
    if type(bits) is not int or not 1 <= bits <= 16 or not low < high:
        raise ValidationError("1 to 16 bits per feature and a range from low to high")
    if x.min() < low or x.max() > high:
        raise ValidationError(f"a value is outside {low} to {high}; give the range of your data")
    top = (1 << bits) - 1
    return np.rint((x - low) / (high - low) * top).astype(int), top


def embed(rows, kind: str = "angle", *, bits: int = 1, low: float = 0.0, high: float = 1.0, layers: int = 1, weights=None) -> Embedding:
    """Rows as circuits.

    ``angle``: feature k turns qubit k by that angle. ``amplitude``: the row, filled up with zeros and divided by its length, is the
    state; entry k belongs to basis state k. ``basis``: every feature is rounded to ``bits`` bits between ``low`` and ``high``,
    feature 0 on the lowest qubits. ``reupload``: the features enter again in each of the ``layers`` of a trained circuit.
    """
    x = _finite(rows)
    n, d = x.shape
    if kind == "angle" or kind == "reupload":
        if d > (20 if kind == "angle" else 10):
            raise ResourceLimitExceeded("one qubit for each feature: at most 20 features as angles and 10 for a trained circuit")
        if kind == "angle":
            out = []
            for r in x:
                c = CircuitIR(d, name="angles")
                for q, v in enumerate(r):
                    c.append("Ry", [q], [float(v)])
                out.append(c)
        else:
            m = reuploading(d, qubits=d, layers=layers)
            w = np.ones(m.n_weights) if weights is None else np.asarray(weights, dtype=float)
            out = [m.circuit(r, w) for r in x]
        lost, qubits = np.zeros(n), d
        more = {"note": "angles repeat after 4 pi; scale the features first", "weights": 0 if kind == "angle" else m.n_weights}
    elif kind == "amplitude":
        from .synthesis_a22 import prepare_state
        qubits = max(1, math.ceil(math.log2(d)))
        if qubits > 12:
            raise ResourceLimitExceeded("at most 4096 features as amplitudes")
        lost = np.linalg.norm(x, axis=1)
        if not (lost > 1e-150).all():
            raise ValidationError(f"row {int(np.argmin(lost))} is zero and has no direction, so it cannot be a state")
        full = np.zeros((n, 1 << qubits))
        full[:, :d] = x / lost[:, None]
        out = [prepare_state(v / np.linalg.norm(v))[0] for v in full]
        more = {"filled_with_zeros": (1 << qubits) - d, "note": "the length of a row is not in the state; it is returned as lost"}
    elif kind == "basis":
        if d * bits > 60:
            raise ResourceLimitExceeded("at most 60 qubits")
        level, top = _levels(x, bits, low, high)
        qubits, out = d * bits, []
        for r in level:
            c = CircuitIR(qubits, name="bits")
            for f, v in enumerate(r):
                for b in range(bits):
                    if v >> b & 1:
                        c.x(f * bits + b)
            out.append(c)
        lost = np.abs(low + level / top * (high - low) - x).max(1)
        more = {"note": "rows that round to the same bits give the same state, all others are orthogonal"}
    else:
        raise ValidationError("kind is angle, amplitude, basis or reupload")
    from .synthesis_a22 import lower_to_cnot
    low_level = lower_to_cnot(out[0]).count_ops() if kind != "basis" else out[0].count_ops()
    return Embedding(kind, qubits, tuple(out), lost, {"rows": n, "features": d, "gates_of_first": int(sum(low_level.values())), "cnot_of_first": int(low_level.get("CNOT", 0)), **more})


class BasisKernel:
    """Overlap of rows as bits: 1 if they round to the same bits, otherwise 0."""

    def __init__(self, bits: int = 1, low: float = -3.0, high: float = 3.0):
        self.bits, self.low, self.high = bits, low, high
        _levels(np.array([[low]]), bits, low, high)

    def __call__(self, a, b):
        a, b = (_levels(np.clip(v, self.low, self.high), self.bits, self.low, self.high)[0] for v in (a, b))
        return (a[:, None] == b[None]).all(2).astype(float)


def encoding_study(x, y, *, task: str = "classification", seeds: Sequence[int] = (0, 1, 2), ridge: float = 1e-2) -> dict[str, Any]:
    """Angles, bits, amplitudes and repeated angles with equal trials. Validation rows choose the way of loading; test rows judge the choice."""
    x = np.asarray(x, dtype=float)
    d = x.shape[1]
    if d > 8:
        raise ResourceLimitExceeded("at most 8 features")
    once, twice = (lambda s: feature_map(d, layers=s))(1), feature_map(d, layers=2)
    ways = {"angle": [(f"angle, scale {s}", kernel_ridge(FidelityKernel(once, np.full(once.n_weights, s)), ridge)) for s in (0.5, 1.0)],
            "basis": [(f"basis, {b} bits", kernel_ridge(BasisKernel(b), ridge)) for b in (1, 2)],
            "amplitude": [(f"amplitude, ridge {r}", kernel_ridge(AmplitudeKernel(), r)) for r in (ridge, 10 * ridge)],
            "repeated angles": [(f"repeated, scale {s}", kernel_ridge(FidelityKernel(twice, np.full(twice.n_weights, s)), ridge)) for s in (0.5, 1.0)]}
    all_ways = [t for v in ways.values() for t in v]
    # One comparison for each way by itself, and one in which the way is chosen by the data, against an equal number of classical trials.
    single = compare({**ways, "RBF kernel": [(f"width {w}", kernel_ridge(rbf(w), ridge)) for w in (0.5, 1.0)]}, x, y, task=task, seeds=seeds)
    chosen = compare({"chosen by the data": all_ways, "RBF kernel": [(f"width {w:.2f}", kernel_ridge(rbf(w), ridge)) for w in np.geomspace(0.3, 3, len(all_ways))]}, x, y, task=task, seeds=seeds)
    cost = {}
    for k, v in {"angle": {}, "basis": {"bits": 2, "low": -1e3, "high": 1e3}, "amplitude": {}, "repeated angles": None}.items():
        if v is None:
            cost[k] = {"qubits": twice.n_qubits, "two_qubit_gates": sum(len(t.qubits) == 2 for t in twice.turns)}
        else:
            e = embed(np.ones((1, d)) + 0.1 * np.arange(d), k, **v)
            cost[k] = {"qubits": e.qubits, "two_qubit_gates": e.report["cnot_of_first"]}
    return {"table": single["table"], "metric": single["metric"], "chosen": [r["chosen"] for r in chosen["runs"] if r["family"] == "chosen by the data"], "adaptive": chosen["table"], "cost": cost, "verdict": chosen["verdict"], "seeds": list(seeds), "runs": single["runs"] + chosen["runs"]}


# ------------------------------------------------------------------ kernels
def kernel_errors(model: Model, x, y, *, shots: Sequence[int] = (100, 1000, 10_000), landmarks: Sequence[int] = (5, 10, 20), ridge: float = 1e-2, seeds: Sequence[int] = (0, 1, 2)) -> dict[str, Any]:
    """Exact kernel against measured and shortened ones: error of the matrix, smallest eigenvalue, and how much predictions on held-out rows change.

    A measured kernel has negative eigenvalues, and a small ``ridge`` then makes predictions useless although every entry is nearly right.
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.ndim != 2 or y.shape != (len(x),) or not 10 <= len(x) <= 1000 or not seeds:
        raise ValidationError("need 10 to 1000 rows with one target each")
    cut, w = int(0.7 * len(x)), np.ones(model.n_weights)
    exact, out = FidelityKernel(model, w), []

    def answer(k, k_test, t):
        return k_test @ np.linalg.solve(k + ridge * np.eye(len(k)), t - t.mean()) + t.mean()
    for s in seeds:
        order = np.random.default_rng(s).permutation(len(x))
        a, b = order[:cut], order[cut:]
        k, kt = exact(x[a], x[a]), exact(x[b], x[a])
        best = answer(k, kt, y[a])
        rows = [("exact", None, k, kt, 0, cut * (cut - 1) // 2)]
        for n in shots:
            raw = FidelityKernel(model, w, shots=n, seed=s)
            fixed = RepairedKernel(raw).fit(x[a], y[a], s)
            rows += [(way, n, f(x[a], x[a]), f(x[b], x[a]), n, cut * (cut - 1) // 2) for way, f in (("measured", raw), ("measured and repaired", fixed))]
        for m in landmarks:
            f = LandmarkKernel(exact, m).fit(x[a], None, s)
            rows.append(("landmarks", m, f(x[a], x[a]), f(x[b], x[a]), 0, cut * m))
        for way, size, u, v, n, pairs in rows:
            low = float(np.linalg.eigvalsh((u + u.T) / 2)[0])
            p = answer(u, v, y[a])
            out.append({"way": way, "size": size, "seed": s, "largest_error": float(np.abs(u - k).max()), "relative_error": float(np.linalg.norm(u - k) / np.linalg.norm(k)), "smallest_eigenvalue": low, "prediction_change": float(np.sqrt(np.mean((p - best) ** 2))),
                        "test_error": float(np.sqrt(np.mean((p - y[b]) ** 2))), "pairs": pairs, "shots": n * pairs})
    names = list(dict.fromkeys((r["way"], r["size"]) for r in out))
    table = [{"way": w, "size": z, **{k: float(np.mean([r[k] for r in out if (r["way"], r["size"]) == (w, z)])) for k in ("largest_error", "relative_error", "smallest_eigenvalue", "prediction_change", "test_error", "pairs", "shots")}} for w, z in names]
    return {"table": table, "runs": out, "seeds": list(seeds), "rows": len(x)}


# ------------------------------------------------------------------ one call
class AutoQML:
    """``AutoQML().fit(x, y).predict(rows)``. ``report`` has every trial, the reasons, and the score on the rows that were kept back."""

    def __init__(self, task: str = "classification", *, max_qubits: int = 4, trials: int = 3, steps: int = 100, seeds: Sequence[int] = (0, 1, 2), kept_back: float = 0.2, metric: str | None = None):
        if task not in ("classification", "regression") or type(max_qubits) is not int or not 1 <= max_qubits <= 8 or not 1 <= trials <= 4 or len(seeds) < 2 or not 0.05 <= kept_back <= 0.5:
            raise ValidationError("a task, 1 to 8 qubits, 1 to 4 trials, two or more seeds, and 5% to 50% of the rows kept back")
        self.task, self.max_qubits, self.trials, self.steps, self.seeds, self.kept_back = task, max_qubits, trials, steps, tuple(seeds), kept_back
        self.metric = metric or ("auc" if task == "classification" else "rmse")
        self.report: dict[str, Any] = {}
        self._f = None

    def _families(self, d: int):
        q = min(self.max_qubits, max(d, 1))
        shapes = [(q, 2), (max(1, q - 1), 3), (q, 1), (max(1, q - 1), 1)][:self.trials]
        maps = [(1, 1.0), (2, 0.5), (2, 1.0), (1, 0.5)][:self.trials]
        kernels = []
        for layers, scale in maps:
            m = feature_map(d, qubits=q, layers=layers)
            kernels.append((f"{q} qubits, {layers} layers, scale {scale}", kernel_ridge(FidelityKernel(m, np.full(m.n_weights, scale)), 1e-2)))
        circuits = [(f"{a} qubits, {b} layers", circuit_net(reuploading(d, qubits=a, layers=b)).fit(task=self.task, steps=self.steps)) for a, b in shapes]
        return {"trained circuit": circuits, "quantum kernel": kernels, **classical_families(d, self.task, trials=self.trials, steps=self.steps)}, {"trained circuit": q, "quantum kernel": q}

    def fit(self, x, y) -> "AutoQML":
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        if x.ndim != 2 or y.shape != (len(x),) or len(x) < 40 or not np.isfinite(x).all() or not np.isfinite(y).all() or self.task == "classification" and set(np.unique(y)) != {0.0, 1.0}:
            raise ValidationError("need 40 or more finite rows with one target each; classes are 0 and 1, both present")
        if x.shape[1] > 10 or len(x) > 2000:
            raise ResourceLimitExceeded("at most 10 features and 2000 rows; use modelops_a28.Reducer for more features")
        rng = np.random.default_rng([len(x), 37])
        last = []
        for part in ([np.flatnonzero(y == c) for c in (0, 1)] if self.task == "classification" else [np.arange(len(x))]):
            last.append(rng.permutation(part)[:max(1, round(self.kept_back * len(part)))])
        last = np.sort(np.concatenate(last))
        seen = np.setdiff1d(np.arange(len(x)), last)
        families, qubits = self._families(x.shape[1])
        result = compare(families, x[seen], y[seen], task=self.task, metric=self.metric, seeds=self.seeds)
        choice = choose_model([result], metric=self.metric, qubits=qubits)
        name = choice["chosen"]
        label = Counter(r["chosen"] for r in result["runs"] if r["family"] == name).most_common(1)[0][0]
        self.mean_, spread = x[seen].mean(0), x[seen].std(0)
        self.spread_ = np.where(spread == 0, 1.0, spread)
        self._f = dict(families[name])[label]((x[seen] - self.mean_) / self.spread_, y[seen], self.seeds[0])
        measure = classification_metrics if self.task == "classification" else regression_metrics
        score = measure(y[last], self.predict(x[last]))
        base = measure(y[last], np.full(len(last), y[seen].mean()))
        self.report = {"family": name, "settings": label, "quantum": name in qubits, "reason": choice["reason"], "refused": choice["refused"], "score": score, "constant_answer": base, "rows": {"seen": len(seen), "kept_back": len(last)}, "kept_back_rows": last.tolist(),
                       "metric": self.metric, "table": result["table"], "spread": result["spread"], "trials_per_family": result["trials_per_family"], "runs": result["runs"], "seeds": list(self.seeds), "scope": "circuits are simulated; not evidence of a quantum advantage"}
        return self

    def predict(self, x) -> np.ndarray:
        """Chance of class 1, or the predicted number."""
        if self._f is None:
            raise SansqritRuntimeError("call fit first")
        x = np.atleast_2d(np.asarray(x, dtype=float))
        if x.shape[1:] != self.mean_.shape or not np.isfinite(x).all():
            raise ValidationError(f"need rows of {len(self.mean_)} finite numbers")
        p = np.asarray(self._f((x - self.mean_) / self.spread_), dtype=float)
        return np.clip(p, 0, 1) if self.task == "classification" else p

    def summary(self) -> str:
        if not self.report:
            raise SansqritRuntimeError("call fit first")
        r = self.report
        lines = [f"Chosen: {r['family']} ({r['settings']}); {r['reason']}.", f"{r['metric']} on {r['rows']['kept_back']} rows kept back: {r['score'][r['metric']]:.3f}. Always the same answer: {r['constant_answer'][r['metric']]:.3f}."]
        return "\n".join(lines + [f"Not taken: {k}: {v}." for k, v in r["refused"].items()])


# ------------------------------------------------------------------ wins and losses
def benchmark(data: Mapping[str, tuple[Any, Any]], *, task: str = "classification", max_qubits: int = 4, trials: int = 3, steps: int = 100, seeds: Sequence[int] = (0, 1, 2)) -> dict[str, Any]:
    """Quantum methods against the best classical one on every data set, with all losses in the report. Fewer than three seeds are refused."""
    if len(seeds) < 3 or len(set(seeds)) != len(seeds):
        raise ValidationError("three or more different seeds: one lucky split proves nothing")
    if not data:
        raise ValidationError("need at least one data set")
    rows = []
    for name, (x, y) in data.items():
        x = np.asarray(x, dtype=float)
        families, quantum = AutoQML(task, max_qubits=max_qubits, trials=trials, steps=steps)._families(x.shape[1])
        classical = {k: v for k, v in families.items() if k not in quantum}
        for q in quantum:
            r = compare({q: families[q], **classical}, x, y, task=task, seeds=seeds)
            outcome = "win" if r["gain_interval"][0] > 0 else "loss" if r["gain_interval"][1] < 0 else "no clear difference"
            rows.append({"data": name, "method": q, "value": r["table"][q][r["metric"]], "best_classical": r["best_other"], "classical_value": r["table"][r["best_other"]][r["metric"]], "gain": r["gain"], "interval": r["gain_interval"], "outcome": outcome, "metric": r["metric"], "history_sha256": r["history_sha256"]})
    count = Counter(r["outcome"] for r in rows)
    text = [f"{r['method']} on {r['data']}: {r['outcome']} ({r['metric']} {r['value']:.3f}, {r['best_classical']} {r['classical_value']:.3f}, difference {r['gain']:+.3f} from {r['interval'][0]:+.3f} to {r['interval'][1]:+.3f})" for r in sorted(rows, key=lambda r: r["gain"])]
    return {"rows": rows, "wins": count["win"], "losses": count["loss"], "no_clear_difference": count["no clear difference"], "text": "\n".join(text), "seeds": list(seeds), "trials_per_method": trials, "scope": "simulated circuits on these data sets"}


# ------------------------------------------------------------------ other frameworks
def same_in_all_frameworks(model: Model, x, y, *, steps: int = 5, rate: float = 0.2, seed: int = 0, only: Sequence[str] | None = None) -> dict[str, Any]:
    """Least squares with plain gradient steps in NumPy, PyTorch, JAX and PennyLane, from the same start.

    Returns weights, outputs and the largest difference to NumPy for each. Frameworks that are not installed are named with the reason,
    never left out in silence.
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    start = np.random.default_rng(seed).normal(0, 0.5, model.n_weights)
    model._inputs(x, start)
    if y.shape != (len(x),) or type(steps) is not int or steps < 1:
        raise ValidationError("need one target per row and a positive number of steps")

    def with_numpy():
        w = start.copy()
        for _ in range(steps):
            e = model.predict(x, w) - y
            w = w - rate * model.gradient(x, w, (2 / len(y)) * e[:, None] * model._z)
        return w, model.predict(x, w)

    def with_torch():
        import torch

        from .torch_a28 import QuantumLayer
        layer = QuantumLayer(model, qubits=model.readout, weights=start, dtype=torch.float64)
        opt, a, b = torch.optim.SGD(layer.parameters(), lr=rate), torch.tensor(x, dtype=torch.float64), torch.tensor(y, dtype=torch.float64)
        f = lambda m: m(a).mean(1)
        for _ in range(steps):
            opt.zero_grad()
            ((f(layer) - b) ** 2).mean().backward()
            opt.step()
        again = QuantumLayer(model, qubits=model.readout, dtype=torch.float64)  # through the file format of PyTorch, as a user would move it
        again.load_state_dict(layer.state_dict())
        return np.concatenate([p.detach().numpy().ravel() for p in again.parameters()]), f(again).detach().numpy()

    def with_jax():
        import jax

        jax.config.update("jax_enable_x64", True)
        from .jax_a28 import jax_model
        f = jax_model(model, qubits=model.readout)
        out = lambda w: f(w, x).mean(1)
        slope, w = jax.grad(lambda w: ((out(w) - y) ** 2).mean()), start
        for _ in range(steps):
            w = w - rate * slope(w)
        return np.asarray(w), np.asarray(out(w))

    def with_pennylane():
        import pennylane as qml
        from pennylane import numpy as pnp

        from .families_a28 import to_pennylane
        f, w = to_pennylane(model), pnp.array(start, requires_grad=True)
        out = lambda w: pnp.stack([f(w, pnp.array(r, requires_grad=False)) for r in x])
        slope = qml.grad(lambda w: pnp.mean((out(w) - y) ** 2))
        for _ in range(steps):
            w = w - rate * slope(w)
        return np.asarray(w), np.asarray(out(w))
    ways = {"numpy": with_numpy, "torch": with_torch, "jax": with_jax, "pennylane": with_pennylane}
    if only is not None and not set(only) <= set(ways):
        raise ValidationError(f"frameworks are {', '.join(ways)}")
    base, out, missing = with_numpy(), {}, {}
    for name, f in ways.items():
        if only is not None and name not in only:
            continue
        try:
            w, p = f()
        except (ImportError, NotImplementedError) as exc:
            missing[name] = str(exc)
            continue
        out[name] = {"weights": w, "outputs": p, "difference": float(max(np.abs(w - base[0]).max(initial=0), np.abs(p - base[1]).max()))}
    return {"frameworks": out, "missing": missing, "largest_difference": max(v["difference"] for v in out.values()) if out else math.nan, "steps": steps}
