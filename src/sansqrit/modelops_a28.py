"""From a table to a model in use: checks of the data, portable models, a log of experiments, releases, serving and monitoring.

A local library on files: no server, no accounts. Names of people are taken as given; ``governance_a25`` has sign-in and audit.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import threading
import time
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping, Sequence

import numpy as np

from .autodiff_a28 import Var, gradient, quantum
from .errors import SecurityError, ValidationError
from .kernels_a28 import FidelityKernel
from .learn_a24 import Model, Turn
from .study_a28 import Net, classification_metrics, compare, regression_metrics, split

FORMAT = 1


def _json(x: Any) -> str:
    return json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _sha(x: Any) -> str:
    return hashlib.sha256((x if isinstance(x, bytes) else _json(x).encode())).hexdigest()


def _write(path: Path, text: str) -> None:
    """The file is complete or not there."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp, path)


# ------------------------------------------------------------------ task and data
@dataclass(frozen=True)
class MLTask:
    """What is predicted from what. ``forbidden`` names columns that are only known after the event."""

    kind: str
    features: tuple[str, ...]
    target: str
    group: str | None = None
    time: str | None = None
    forbidden: tuple[str, ...] = ()

    def __post_init__(self):
        object.__setattr__(self, "features", tuple(self.features))
        object.__setattr__(self, "forbidden", tuple(self.forbidden))
        if self.kind not in ("classification", "regression") or not self.features or len(set(self.features)) != len(self.features) or not self.target:
            raise ValidationError("a task needs a kind, different features and a target")
        for name in (self.target, self.group, self.time, *self.forbidden):
            if name in self.features:
                raise ValidationError(f"{name!r} must not be a feature: it is the target, a group, a time or known only later")

    def arrays(self, rows: Sequence[Mapping[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
        """Checked numbers. Refuses missing columns, text, wrong labels, and features that give the answer away."""
        if len(rows) < 8:
            raise ValidationError("at least 8 rows")
        for name in (*self.features, self.target, *filter(None, (self.group, self.time))):
            for k, r in enumerate(rows):
                if name not in r:
                    raise ValidationError(f"row {k} has no column {name!r}")
        out = []
        for name in (*self.features, self.target):
            v = [r[name] for r in rows]
            if any(isinstance(x, (str, bytes)) or x is None or not isinstance(x, (int, float, np.integer, np.floating, np.bool_)) or not math.isfinite(x) for x in v):
                raise ValidationError(f"column {name!r} needs a finite number in every row")
            out.append(np.array(v, dtype=float))
        y = out.pop()
        if self.kind == "classification" and set(np.unique(y)) != {0.0, 1.0}:
            raise ValidationError(f"{self.target!r} needs the labels 0 and 1, and both of them")
        if self.kind == "regression" and np.ptp(y) == 0:
            raise ValidationError(f"{self.target!r} never changes")
        for name, v in zip(self.features, out):
            if _gives_away(v, y, self.kind):
                raise ValidationError(f"{name!r} determines {self.target!r} in every row; it looks like the answer itself. Remove it from the features")
        return np.array(out).T, y

    def split(self, rows: Sequence[Mapping[str, Any]], *, seed: int = 0) -> dict[str, np.ndarray]:
        """Row numbers without overlap: by time if there is one, whole groups if there are any, else equal shares of labels."""
        _, y = self.arrays(rows)
        if self.time:
            order = np.array(sorted(range(len(rows)), key=lambda k: rows[k][self.time]))
            parts = {k: order[v] for k, v in split(len(rows), seed, time_order=True).items()}
            # Rows of the same moment stay together, in the later part.
            t = lambda k: rows[k][self.time]
            first = {p: t(parts[p][0]) for p in ("validation", "test")}
            out = {"train": [k for k in order if t(k) < first["validation"]], "validation": [k for k in order if first["validation"] <= t(k) < first["test"]], "test": [k for k in order if t(k) >= first["test"]]}
            if any(not v for v in out.values()):
                raise ValidationError("too few different times for a split")
            return {k: np.array(v) for k, v in out.items()}
        if self.group:
            return split(len(rows), seed, groups=[str(r[self.group]) for r in rows])
        return split(len(rows), seed, y=y if self.kind == "classification" else None)


def _gives_away(v, y, kind) -> bool:
    if np.ptp(v) == 0:
        return False
    if kind == "classification":  # one threshold, or one value per label
        a, b = v[y == 0], v[y == 1]
        return bool(len(np.unique(v)) == 2 and (np.ptp(a) == 0 and np.ptp(b) == 0))
    c = np.corrcoef(v, y)[0, 1]
    return bool(abs(c) > 1 - 1e-9)


def data_quality(rows: Sequence[Mapping[str, Any]], columns: Sequence[str], *, uncertainty: Mapping[str, str] | None = None, min_coverage: float = 0.95, target: str | None = None) -> dict[str, Any]:
    """Missing and unusual values, repeated rows, constant columns, shares of labels and measured uncertainty. Raises if too much is missing.

    ``uncertainty`` maps a column to the column that holds its standard error; ``reliability`` is the share of the spread that is not noise.
    """
    if not rows or not columns or not 0 <= min_coverage <= 1:
        raise ValidationError("need rows, columns and a coverage from 0 to 1")
    number = lambda x: isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, bool) and math.isfinite(x)
    report: dict[str, Any] = {}
    for c in columns:
        v = np.array([r[c] for r in rows if number(r.get(c))], dtype=float)
        info: dict[str, Any] = {"coverage": len(v) / len(rows), "constant": bool(len(v) and np.ptp(v) == 0)}
        if len(v):
            middle = np.median(v)
            spread = 1.4826 * np.median(np.abs(v - middle))
            info |= {"mean": float(v.mean()), "deviation": float(v.std()), "outliers": int((np.abs(v - middle) > 5 * spread).sum()) if spread > 0 else 0}
        e = (uncertainty or {}).get(c)
        if e:
            both = [(r[c], r[e]) for r in rows if number(r.get(c)) and number(r.get(e)) and r[e] >= 0]
            info["uncertainty_coverage"] = len(both) / len(rows)
            if both and np.var([a for a, _ in both]) > 0:
                info["reliability"] = float(max(0.0, 1 - np.mean([b * b for _, b in both]) / np.var([a for a, _ in both])))
        report[c] = info
    whole = [_json([r.get(c) if number(r.get(c)) else str(r.get(c)) for c in columns]) for r in rows]
    out = {"rows": len(rows), "columns": report, "complete_rows": sum(all(number(r.get(c)) for c in columns) for r in rows) / len(rows), "repeated_rows": len(whole) - len(set(whole)), "min_coverage": min_coverage}
    if target:
        labels = [str(r.get(target)) for r in rows]
        out["labels"] = {k: labels.count(k) for k in sorted(set(labels))}
        seen: dict[str, set] = {}
        for w, t in zip(whole, labels):
            seen.setdefault(w, set()).add(t)
        out["contradicting_rows"] = sum(len(v) > 1 for v in seen.values())
    low = {c: round(i["coverage"], 4) for c, i in report.items() if i["coverage"] < min_coverage}
    if low:
        raise ValidationError(f"coverage below {min_coverage}: {low}")
    return out


class Reducer:
    """Fewer features: principal components, or the ones most related to the target. Learns from training rows only."""

    def __init__(self, count: int, method: str = "components"):
        if type(count) is not int or count < 1 or method not in ("components", "selection"):
            raise ValidationError("a positive count, 'components' or 'selection'")
        self.count, self.method = count, method

    def fit(self, x, y) -> "Reducer":
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        if self.count > x.shape[1]:
            raise ValidationError(f"only {x.shape[1]} features")
        self.mean = x.mean(0)
        c = x - self.mean
        if self.method == "components":
            _, s, v = np.linalg.svd(c, full_matrices=False)
            sign = np.sign(v[np.arange(len(v)), np.abs(v).argmax(1)])  # the same signs on every computer
            self.matrix, self.kept = (v * sign[:, None])[:self.count].T, float((s[:self.count] ** 2).sum() / max((s ** 2).sum(), 1e-300))
        else:
            r = np.abs(c.T @ (y - y.mean())) / np.maximum(np.linalg.norm(c, axis=0) * np.linalg.norm(y - y.mean()), 1e-300)
            pick = np.sort(np.argsort(-r, kind="stable")[:self.count])
            self.matrix, self.kept = np.eye(x.shape[1])[:, pick], pick.tolist()
        return self

    def __call__(self, x) -> np.ndarray:
        return (np.asarray(x, dtype=float) - self.mean) @ self.matrix


def reduction_study(make: Callable[[int], Sequence[tuple[str, Callable]]], x, y, counts: Sequence[int], *, task: str = "classification", method: str = "components", seeds: Sequence[int] = (0, 1, 2)) -> list[dict[str, Any]]:
    """The same split and the same number of trials for each number of features. ``make(count)`` gives the candidates (label, fit).

    The first count is the reference for the loss of quality. Angle encoding is assumed: one qubit per feature.
    """
    rows, base = [], None

    def reduced(fit, count):
        def run(a, b, seed):
            r = Reducer(count, method).fit(a, b)
            f = fit(r(a), b, seed)
            return lambda z: f(r(z))
        return run
    for count in counts:
        r = compare({"model": [(n, reduced(f, count)) for n, f in make(count)], "mean": [(n, _mean) for n, _ in make(count)]}, x, y, task=task, seeds=seeds)
        value, spread = r["table"]["model"][r["metric"]], r["spread"]["model"]
        base = value if base is None else base
        rows.append({"features": count, "qubits": count, "metric": r["metric"], "value": value, "spread": spread, "change": value - base, "qubits_saved": counts[0] - count, "trials": r["trials_per_family"]["model"], "test_rows": [q["test_rows"] for q in r["runs"] if q["family"] == "model"]})
    return rows


def _mean(x, y, seed):
    return lambda z: np.full(len(z), float(np.mean(y)))


def resource_audit(model: Model, *, train_rows: int, predict_rows: int, steps: int, shots: int, raw_features: int | None = None, method: str = "variational") -> dict[str, Any]:
    """Everything that training and predicting costs on a device: circuits, state preparations, measured shots, gates, and the classical arithmetic.

    ``variational`` counts the shift rule at every step, ``kernel`` all pairs of rows. Queue and transfer times are not part of it.
    """
    for v in (train_rows, predict_rows, steps, shots):
        if type(v) is not int or v < 0:
            raise ValidationError("counts must be whole numbers of at least 0")
    raw = model.n_features if raw_features is None else raw_features
    shifts = sum(4 if t.gate.startswith("CR") else 2 for t in model.turns if t.bias is not None or t.scale is not None)
    two = sum(len(t.qubits) == 2 for t in model.turns)
    angles = sum(1 + (t.bias is not None) + 2 * (t.scale is not None) for t in model.turns if t.gate not in ("CZ", "CNOT"))
    if method == "variational":
        training, predicting, gates, pairs = steps * train_rows * (1 + shifts), predict_rows, (len(model.turns), two), 0
        solve = steps * (4 * model.n_weights + 2 * train_rows)
    elif method == "kernel":
        training, predicting, gates, pairs = train_rows * (train_rows - 1) // 2, predict_rows * train_rows, (2 * len(model.turns), 2 * two), 1
        solve = train_rows ** 3 // 3 + predict_rows * train_rows
    else:
        raise ValidationError("method must be 'variational' or 'kernel'")
    circuits = training + predicting
    return {"method": method, "qubits": model.n_qubits, "circuits": {"training": training, "prediction": predicting}, "preparations": circuits * shots, "measured_qubits": circuits * shots * model.n_qubits, "shots": circuits * shots,
            "gates_per_circuit": {"all": gates[0], "two_qubit": gates[1]}, "gates_run": circuits * shots * gates[0], "feature_uploads_per_circuit": (1 + pairs) * sum(t.feature is not None for t in model.turns),
            "classical_operations": {"scaling": 2 * (train_rows + predict_rows) * raw, "reduction": 0 if raw == model.n_features else 2 * (train_rows + predict_rows) * raw * model.n_features, "angles": circuits * (1 + pairs) * angles, "update_or_solution": solve},
            "classical_logistic_regression_for_comparison": 20 * train_rows * raw * raw + predict_rows * raw, "scope": "before routing and without error mitigation"}


# ------------------------------------------------------------------ portable models
class Predictor:
    """A trained model as plain data: ``circuit`` (variational), ``kernel`` or ``linear``, with its scaling. Saves to one JSON text."""

    def __init__(self, kind: str, task: str, data: Mapping[str, Any], mean, spread):
        if kind not in ("circuit", "kernel", "linear") or task not in ("classification", "regression"):
            raise ValidationError("unknown kind of model or task")
        self.kind, self.task, self.data = kind, task, {k: np.asarray(v, dtype=float) if k in ("weights", "head", "rows", "dual", "offset") else v for k, v in data.items()}
        self.mean, self.spread = np.asarray(mean, dtype=float), np.asarray(spread, dtype=float)
        if self.mean.ndim != 1 or self.mean.shape != self.spread.shape or not np.isfinite(self.mean).all() or not (self.spread > 0).all() or any(isinstance(v, np.ndarray) and not np.isfinite(v).all() for v in self.data.values()):
            raise ValidationError("the numbers of the model are not usable")

    @classmethod
    def train(cls, model: Model | None, x, y, *, task: str = "classification", kind: str = "circuit", steps: int = 100, rate: float = 0.08, ridge: float = 1e-2, seed: int = 0) -> "Predictor":
        from .study_a28 import circuit_net, linear
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        mean, spread = x.mean(0), x.std(0)
        spread = np.where(spread == 0, 1.0, spread)
        z = (x - mean) / spread
        if kind == "circuit":
            f = circuit_net(model).fit(task=task, steps=steps, rate=rate)(z, y, seed)
            return cls(kind, task, {"model": model, "weights": f.parameters[0], "head": f.parameters[1]}, mean, spread)
        if kind == "kernel":
            w = np.ones(model.n_weights)
            k = FidelityKernel(model, w)(z)
            return cls(kind, task, {"model": model, "weights": w, "rows": z, "dual": np.linalg.solve(k + ridge * np.eye(len(z)), y - y.mean()), "offset": [y.mean()]}, mean, spread)
        p = linear(ridge)(z, y, seed)
        at = p(np.vstack([np.zeros(x.shape[1]), np.eye(x.shape[1])])) if task == "regression" else None
        if at is None:
            a = np.column_stack([np.ones(len(z)), z])
            at = np.linalg.solve(a.T @ a + ridge * len(z) * np.diag([0.0] + [1.0] * z.shape[1]), a.T @ y)
            return cls("linear", task, {"weights": at[1:], "offset": at[:1]}, mean, spread)
        return cls("linear", task, {"weights": at[1:] - at[0], "offset": at[:1]}, mean, spread)

    def predict(self, x) -> np.ndarray:
        x = np.atleast_2d(np.asarray(x, dtype=float))
        if x.shape[1:] != self.mean.shape or not np.isfinite(x).all():
            raise ValidationError(f"need rows of {len(self.mean)} finite numbers")
        z, d = (x - self.mean) / self.spread, self.data
        if self.kind == "circuit":
            m = d["model"]
            out = quantum(m, z, d["weights"], qubits=m.readout).value.mean(1) * 3 * (1 + d["head"][0]) + d["head"][1]
            return 0.5 * (1 + np.tanh(out / 2)) if self.task == "classification" else out
        out = FidelityKernel(d["model"], d["weights"])(z, d["rows"]) @ d["dual"] + d["offset"][0] if self.kind == "kernel" else z @ d["weights"] + d["offset"][0]
        return np.clip(out, 0, 1) if self.task == "classification" else out

    __call__ = predict

    def to_json(self, *, extras: Sequence[str] = (), notes: str = "") -> str:
        """With the versions of everything it needs, a few inputs with their outputs, and a digest over all of it."""
        d = {k: _model(v) if isinstance(v, Model) else v.tolist() for k, v in self.data.items()}
        probe = self.mean + self.spread * np.random.default_rng(0).normal(size=(5, len(self.mean)))
        body = {"format": FORMAT, "kind": self.kind, "task": self.task, "data": d, "mean": self.mean.tolist(), "spread": self.spread.tolist(), "needs": {e: metadata.version(e) for e in ("numpy", *extras)}, "made_with": {"sansqrit": _version(), "python": platform.python_version()},
                "probe": {"inputs": probe.tolist(), "outputs": self.predict(probe).tolist()}, "notes": notes}
        return _json({**body, "sha256": _sha(body)})

    @classmethod
    def from_json(cls, text: str, *, tolerance: float = 1e-9) -> "Predictor":
        """Refuses changed files, other formats, missing packages and models that no longer give the recorded outputs."""
        try:
            m = json.loads(text)
            digest = m.pop("sha256")
        except (ValueError, KeyError, AttributeError, TypeError, RecursionError) as exc:
            raise ValidationError("this is not a model file") from exc
        if m.get("format") != FORMAT:
            raise ValidationError(f"format {m.get('format')!r} is not supported; this version reads format {FORMAT}")
        if _sha(m) != digest:
            raise SecurityError("the model file was changed after it was written")
        try:
            missing = []
            for name, version in m["needs"].items():
                try:
                    metadata.version(name)
                except metadata.PackageNotFoundError:
                    missing.append(f"{name}=={version}")
            if missing:
                raise ValidationError(f"this model needs packages that are not installed: pip install {' '.join(missing)}")
            p = cls(m["kind"], m["task"], {k: _unmodel(v) if k == "model" else v for k, v in m["data"].items()}, m["mean"], m["spread"])
            out = p.predict(m["probe"]["inputs"])
            want = np.array(m["probe"]["outputs"])
        except (KeyError, TypeError, IndexError, AttributeError) as exc:
            raise ValidationError("the model file is incomplete") from exc
        if out.shape != want.shape or np.abs(out - want).max() > tolerance:
            raise ValidationError("the model does not give the outputs recorded in its file; a package changed its behaviour")
        return p


def _version() -> str:
    from . import __version__
    return __version__


def _model(m: Model) -> dict[str, Any]:
    return {"name": m.name, "n_qubits": m.n_qubits, "n_weights": m.n_weights, "n_features": m.n_features, "readout": list(m.readout), "turns": [[t.gate, list(t.qubits), t.bias, t.scale, t.feature, t.offset] for t in m.turns]}


def _unmodel(d: Mapping[str, Any]) -> Model:
    return Model(d["name"], d["n_qubits"], d["n_weights"], d["n_features"], tuple(Turn(g, tuple(q), b, s, f, o) for g, q, b, s, f, o in d["turns"]), tuple(d["readout"]))


# ------------------------------------------------------------------ experiments
class ExperimentLog:
    """One JSON line per run: settings, seed, digest of the data, versions and results. ``repeat`` runs it again and compares."""

    def __init__(self, path):
        self.path = Path(path)
        self._lock = threading.Lock()

    def run(self, name: str, f: Callable[..., Mapping[str, float]], settings: Mapping[str, Any], *, seed: int, data: Sequence[np.ndarray] = ()) -> dict[str, Any]:
        """Calls ``f(seed=seed, **settings)``, which returns named numbers. A failed run is recorded too."""
        start, error, results = time.time(), None, {}
        try:
            results = {k: float(v) for k, v in f(seed=seed, **settings).items()}
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"[:500]
        entry = {"name": name, "settings": json.loads(_json(settings)), "seed": seed, "data": _data(data), "versions": {"sansqrit": _version(), "numpy": np.__version__, "python": platform.python_version()}, "results": results, "error": error, "started": start, "seconds": time.time() - start}
        with self._lock:
            entry["id"] = len(self.entries()) + 1
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8", newline="\n") as out:
                out.write(json.dumps(entry, sort_keys=True) + "\n")
        if error:
            raise ValidationError(f"run {entry['id']} failed and was recorded: {error}")
        return entry

    def entries(self) -> list[dict[str, Any]]:
        if not self.path.is_file():
            return []
        lines = self.path.read_text(encoding="utf-8").splitlines()
        out = []
        for k, line in enumerate(lines):
            try:
                out.append(json.loads(line))
            except ValueError:
                if k + 1 < len(lines):  # only the last line can be cut off by a crash
                    raise ValidationError(f"line {k + 1} of the log is damaged") from None
        return out

    def repeat(self, id: int, f: Callable[..., Mapping[str, float]], *, data: Sequence[np.ndarray] = (), seeds: Sequence[int] = (), tolerance: float = 1e-9) -> dict[str, Any]:
        """The same seed must give the same numbers within ``tolerance``. With new ``seeds``, the recorded value must be a plausible draw from them."""
        e = next((e for e in self.entries() if e["id"] == id), None)
        if e is None or e["error"]:
            raise ValidationError(f"no finished run {id}")
        if _data(data) != e["data"]:
            raise ValidationError("these are not the data of that run")
        again = {k: float(v) for k, v in f(seed=e["seed"], **e["settings"]).items()}
        gaps = {k: abs(again.get(k, math.inf) - v) for k, v in e["results"].items()}
        out = {"id": id, "same_seed_gap": gaps, "reproduced": all(g <= tolerance for g in gaps.values())}
        if len(seeds):
            if len(seeds) < 3 or e["seed"] in seeds:
                raise ValidationError("at least three seeds that differ from the recorded one")
            from scipy.stats import t
            others = [f(seed=s, **e["settings"]) for s in seeds]
            limit = float(t.ppf(0.995, len(seeds) - 1)) * math.sqrt(1 + 1 / len(seeds))
            out["new_seeds"] = {k: {"mean": float(np.mean(v := [o[k] for o in others])), "deviation": float(np.std(v, ddof=1)), "consistent": bool(abs(e["results"][k] - np.mean(v)) <= limit * np.std(v, ddof=1) + tolerance)} for k in e["results"]}
        return out


def _data(arrays) -> str:
    h = hashlib.sha256()
    for a in arrays:
        a = np.asarray(a, dtype="<f8")
        h.update(repr(a.shape).encode() + a.tobytes())
    return h.hexdigest()


# ------------------------------------------------------------------ validation and choice
def group_report(y, probability, groups, *, smallest: int = 20, limits: Mapping[str, float] | None = None) -> dict[str, Any]:
    """Counts and quality per group and the largest gaps between groups. ``limits`` gives the largest gap allowed; above it an error is raised.

    Gaps: ``selection`` (share predicted 1), ``recall``, ``false_positive_rate``, ``calibration`` (mean prediction minus share of 1). Groups with fewer
    rows than ``smallest`` are counted but not compared. Which gap matters is a decision about people, not a calculation.
    """
    y, p, g = np.asarray(y, dtype=float), np.asarray(probability, dtype=float), np.asarray([str(v) for v in groups])
    if not len(y) == len(p) == len(g):
        raise ValidationError("need one prediction and one group per label")
    classification_metrics(y, p)
    said, table, notes = p >= 0.5, {}, []
    share = lambda a, b: float(np.mean(a[b])) if b.any() else None
    for name in sorted(set(g)):
        k = g == name
        table[name] = {"rows": int(k.sum()), "positive": int(y[k].sum()), "selection": share(said, k), "recall": share(said, k & (y == 1)), "false_positive_rate": share(said, k & (y == 0)), "calibration": float(p[k].mean() - y[k].mean()), "accuracy": float(np.mean(said[k] == (y[k] == 1)))}
        if k.sum() < smallest:
            notes.append(f"group {name!r} has only {int(k.sum())} rows and is not compared")
    big = {k: v for k, v in table.items() if v["rows"] >= smallest}
    gaps = {}
    for m in ("selection", "recall", "false_positive_rate", "calibration"):
        v = [r[m] for r in big.values() if r[m] is not None]
        gaps[m] = float(max(v) - min(v)) if len(v) > 1 else None
    out = {"groups": table, "gaps": gaps, "notes": notes, "rows": len(y)}
    unknown = set(limits or ()) - set(gaps)
    if unknown:
        raise ValidationError(f"unknown limits {sorted(unknown)}")
    broken = {m: gaps[m] for m, limit in (limits or {}).items() if gaps[m] is None or gaps[m] > limit}
    if broken:
        raise ValidationError(f"the model is refused: gaps between groups {broken} exceed {dict(limits)} or could not be measured")
    return out


def choose_model(evidence: Sequence[Mapping[str, Any]], *, metric: str, minimum: float | None = None, max_qubits: int | None = None, qubits: Mapping[str, int] | None = None, wanted: Sequence[str] = ()) -> dict[str, Any]:
    """Pick a family from finished comparisons (results of ``study_a28.compare``) and give the reason for every one not taken.

    Families without evidence are named and never chosen. A family must beat the simplest one by more than the spread over seeds, else the simplest wins.
    """
    rows: dict[str, dict[str, Any]] = {}
    for e in evidence:
        if not {"table", "history_sha256", "runs", "seeds"} <= set(e) or metric not in next(iter(e["table"].values())):
            raise ValidationError("evidence must be results of compare that contain this metric")
        history = [{k: ([{a: b for a, b in t.items() if a != "fit_seconds"} for t in v] if k == "trials" else v) for k, v in r.items() if k != "predict_seconds"} for r in e["runs"]]
        if hashlib.sha256(json.dumps(history, sort_keys=True).encode()).hexdigest() != e["history_sha256"]:
            raise SecurityError("an evidence record was changed")
        for f in e["table"]:
            v = [r["test"][metric] for r in e["runs"] if r["family"] == f]
            size = [t["parameters"] or 0 for r in e["runs"] if r["family"] == f for t in r["trials"]]
            new = {"value": float(np.mean(v)), "spread": float(np.std(v, ddof=1)) if len(v) > 1 else math.inf, "seeds": len(v), "size": max(size), "evidence": e["history_sha256"]}
            if f in rows and {r["test_rows"] for r in e["runs"]} != rows[f]["_rows"]:
                raise ValidationError(f"{f} was measured on different test rows; these numbers cannot be compared")
            rows[f] = {**new, "_rows": {r["test_rows"] for r in e["runs"]}}
    if len({frozenset(r["_rows"]) for r in rows.values()}) != 1:
        raise ValidationError("the families were measured on different test rows; these numbers cannot be compared")
    sign = 1 if metric in ("accuracy", "f1", "auc", "r2") else -1
    refused = {f: "no comparison was run for it" for f in wanted if f not in rows}
    left = {}
    for f, r in rows.items():
        q = (qubits or {}).get(f, 0)
        if minimum is not None and sign * r["value"] < sign * minimum:
            refused[f] = f"{metric} {r['value']:.3f} does not reach {minimum}"
        elif max_qubits is not None and q > max_qubits:
            refused[f] = f"needs {q} qubits, {max_qubits} are allowed"
        elif r["seeds"] < 2:
            refused[f] = "measured with one seed only"
        else:
            left[f] = r
    if not left:
        return {"chosen": None, "refused": refused, "reason": "no family passed"}
    best = max(left, key=lambda f: sign * left[f]["value"])
    margin = left[best]["spread"]
    close = [f for f, r in left.items() if sign * (left[best]["value"] - r["value"]) <= margin]
    chosen = min(close, key=lambda f: ((qubits or {}).get(f, 0), left[f]["size"], f))
    for f, r in left.items():
        if f != chosen:
            refused[f] = f"{metric} {r['value']:.3f} against {left[chosen]['value']:.3f}" + (f"; within the spread of {margin:.3f}, so the simpler one is taken" if f in close else "")
    return {"chosen": chosen, "value": left[chosen]["value"], "refused": refused, "evidence": left[chosen]["evidence"], "reason": "best value" if chosen == best else f"simplest within the spread of the best ({best})"}


class PilotGate:
    """Written conditions first, results later. The conditions get a digest before anything is measured and cannot be changed afterwards."""

    def __init__(self, path):
        self.path = Path(path)

    def write(self, *, family: str, metric: str, minimum: float, min_gain: float, seeds: Sequence[int], families: Sequence[str], trials: int, by: str) -> str:
        if self.path.exists():
            raise ValidationError("the conditions are already written; use a new file for new conditions")
        if len(seeds) < 5 or len(set(seeds)) != len(seeds) or trials < 3 or len(set(families) - {family}) < 2 or not by.strip() or not all(map(math.isfinite, (minimum, min_gain))):
            raise ValidationError("a gate needs 5 different seeds, 3 trials per family, two classical families, limits and a name")
        d = {"family": family, "metric": metric, "minimum": minimum, "min_gain": min_gain, "seeds": list(seeds), "families": sorted(families), "trials": trials, "by": by, "written": time.time()}
        _write(self.path, _json({**d, "sha256": _sha(d)}))
        return _sha(d)

    def judge(self, result: Mapping[str, Any], repeated: Mapping[str, Any]) -> dict[str, Any]:
        """``repeated`` is the same study run again by someone else; both must have the same history."""
        d = json.loads(self.path.read_text(encoding="utf-8"))
        if d.pop("sha256") != _sha(d):
            raise SecurityError("the written conditions were changed")
        sign = 1 if d["metric"] in ("accuracy", "f1", "auc", "r2") else -1
        checks = {"same families": sorted(result["table"]) == d["families"], "same seeds": result["seeds"] == d["seeds"], "enough trials": min(result["trials_per_family"].values()) >= d["trials"], "same metric": result["metric"] == d["metric"], "compared family": result["compared"] == d["family"],
                  "repeated with the same history": result["history_sha256"] == repeated.get("history_sha256")}
        if all(checks.values()):
            v = result["table"][d["family"]][d["metric"]]
            checks |= {f"{d['metric']} reaches {d['minimum']}": sign * v >= sign * d["minimum"], f"gain over {result['best_other']} is at least {d['min_gain']}": result["gain"] >= d["min_gain"], "gain is above zero with its interval": result["gain_interval"][0] > 0}
        return {"passed": all(checks.values()), "checks": checks, "failed": [k for k, v in checks.items() if not v], "scope": "technical gate; whether a pilot is worth its price is a separate decision"}


# ------------------------------------------------------------------ releases
class ModelRegistry:
    """Versions of models on disk. One version is active; another may run in its shadow; every change needs a name and a reason.

    Files are never changed, and the pointer to the active version is replaced in one step, so a crash leaves the old or the new state.
    """

    def __init__(self, folder):
        self.folder = Path(folder)
        self._lock = threading.Lock()

    def _state(self) -> dict[str, Any]:
        p = self.folder / "state.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {"active": None, "shadow": None, "history": [], "versions": {}}

    def add(self, version: str, predictor: Predictor, *, evidence: Mapping[str, Any], by: str) -> str:
        if not version or not all(c.isalnum() or c in "._-" for c in version) or version.startswith(".") or not by.strip() or not evidence:
            raise ValidationError("a version of letters, digits, dots and dashes, a name and evidence are needed")
        text = predictor.to_json()
        with self._lock:
            s = self._state()
            if version in s["versions"]:
                raise ValidationError(f"version {version} exists; versions are never replaced")
            _write(self.folder / f"{version}.model.json", text)
            s["versions"][version] = {"sha256": _sha(text.encode()), "evidence": json.loads(_json(evidence)), "by": by, "added": time.time()}
            _write(self.folder / "state.json", _json(s))
        return s["versions"][version]["sha256"]

    def load(self, version: str) -> Predictor:
        s = self._state()
        if version not in s["versions"]:
            raise ValidationError(f"no version {version!r}")
        text = (self.folder / f"{version}.model.json").read_text(encoding="utf-8")
        if _sha(text.encode()) != s["versions"][version]["sha256"]:
            raise SecurityError(f"the file of version {version} was changed")
        return Predictor.from_json(text)

    def _change(self, what: str, version: str | None, by: str, reason: str) -> dict[str, Any]:
        if not by.strip() or not reason.strip():
            raise ValidationError("a name and a reason are needed")
        if version is not None:
            self.load(version)  # it must exist, be unchanged and still give its recorded outputs
        with self._lock:
            s = self._state()
            if what == "shadow":
                if version is not None and version == s["active"]:
                    raise ValidationError("this version is already active")
                s["shadow"] = version
            else:
                if what == "promote" and version != s["shadow"]:
                    raise ValidationError("only the version in the shadow can become active")
                s["active"], s["shadow"] = version, None
            s["history"].append({"what": what, "version": version, "by": by, "reason": reason, "at": time.time()})
            _write(self.folder / "state.json", _json(s))
        return self.status()

    def shadow(self, version: str | None, *, by: str, reason: str) -> dict[str, Any]:
        return self._change("shadow", version, by, reason)

    def promote(self, version: str, *, by: str, reason: str) -> dict[str, Any]:
        added = self._state()["versions"].get(version, {}).get("by")
        if added == by:
            raise SecurityError("the person who added a version cannot also release it")
        return self._change("promote", version, by, reason)

    def rollback(self, *, by: str, reason: str) -> dict[str, Any]:
        """Back to the version that was active before, exactly as it was."""
        s = self._state()
        line: list[str] = []
        for h in s["history"]:
            if h["what"] == "promote":
                line.append(h["version"])
            elif h["what"] == "rollback":
                line.pop()
        if len(line) < 2:
            raise ValidationError("there is no earlier version")
        return self._change("rollback", line[-2], by, reason)

    def status(self) -> dict[str, Any]:
        return self._state()

    def serve(self, x, write: Callable[[np.ndarray], Any] | None = None) -> dict[str, Any]:
        """Predict with the active version; only this result reaches ``write``. The shadow's result is compared and returned as a difference."""
        s = self._state()
        if s["active"] is None:
            raise ValidationError("no version is active")
        out = self.load(s["active"]).predict(x)
        r: dict[str, Any] = {"version": s["active"], "values": out, "shadow": None}
        if s["shadow"]:
            try:
                other = self.load(s["shadow"]).predict(x)
                r["shadow"] = {"version": s["shadow"], "largest_difference": float(np.abs(other - out).max()), "changed_decisions": int(((other >= 0.5) != (out >= 0.5)).sum())}
            except Exception as exc:  # a broken shadow must not touch the answer
                r["shadow"] = {"version": s["shadow"], "error": f"{type(exc).__name__}: {exc}"}
        if write is not None:
            write(out)
        return r


# ------------------------------------------------------------------ serving and drift
def serve_stream(batches: Iterable[Any], main: Callable[[Any], Any], fallback: Callable[[Any], Any], *, deadline: float) -> Iterator[dict[str, Any]]:
    """One answer per batch in time: the main model's, or the fallback's if the main one is late or fails. ``method`` says which one it was.

    The main model runs in one worker thread. Python cannot stop it, so while a late call is still running the next batches go to the fallback at once.
    """
    if not deadline > 0:
        raise ValidationError("the deadline must be positive")
    from concurrent.futures import ThreadPoolExecutor
    from concurrent.futures import TimeoutError as Late
    pool, busy = ThreadPoolExecutor(1), None
    try:
        for k, batch in enumerate(batches):
            start, why = time.perf_counter(), None
            reserve = time.perf_counter()
            safe = fallback(batch)  # first, so that an answer exists whatever happens
            reserve = time.perf_counter() - reserve
            value = safe
            if busy is not None and not busy.done():
                why = "the main model is still busy with an earlier batch"
            else:
                busy = pool.submit(main, batch)
                try:
                    value = busy.result(timeout=max(0.0, deadline - reserve))
                except Late:
                    why = "the main model was late"
                except Exception as exc:
                    why = f"the main model failed: {type(exc).__name__}"
            seconds = time.perf_counter() - start
            yield {"batch": k, "values": value, "method": "main" if why is None else "fallback", "reason": why, "seconds": seconds, "in_time": seconds <= deadline + 0.05}
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


class DriftMonitor:
    """Compares windows of new rows with the training rows: every feature and the predictions (Kolmogorov-Smirnov), and the error once labels arrive.

    ``false_alarms`` is the chance of any alarm per window without drift, shared over all tests (Bonferroni).
    """

    def __init__(self, rows, predictions, *, errors=None, names: Sequence[str] | None = None, false_alarms: float = 0.01):
        self.rows, self.predictions = np.asarray(rows, dtype=float), np.asarray(predictions, dtype=float)
        self.errors = None if errors is None else np.asarray(errors, dtype=float)
        if self.rows.ndim != 2 or len(self.rows) < 20 or len(self.rows) != len(self.predictions) or not 0 < false_alarms < 1:
            raise ValidationError("need at least 20 reference rows, one prediction each, and a rate between 0 and 1")
        self.names = list(names) if names else [f"feature {k}" for k in range(self.rows.shape[1])]
        self.false_alarms, self.windows = false_alarms, 0

    def check(self, rows, predictions, *, errors=None) -> dict[str, Any]:
        from scipy.stats import ks_2samp, mannwhitneyu
        rows, predictions = np.asarray(rows, dtype=float), np.asarray(predictions, dtype=float)
        if rows.ndim != 2 or rows.shape[1] != self.rows.shape[1] or len(rows) != len(predictions) or len(rows) < 10:
            raise ValidationError("a window needs at least 10 rows with the same features")
        self.windows += 1
        tests = {n: ks_2samp(self.rows[:, k], rows[:, k]) for k, n in enumerate(self.names)}
        tests["predictions"] = ks_2samp(self.predictions, predictions)
        table = {n: {"distance": float(t.statistic), "p": float(t.pvalue)} for n, t in tests.items()}
        if errors is not None:
            if self.errors is None:
                raise ValidationError("the reference has no errors")
            t = mannwhitneyu(np.asarray(errors, dtype=float), self.errors, alternative="greater")
            table["error"] = {"increase": float(np.mean(errors) - self.errors.mean()), "p": float(t.pvalue)}
        limit = self.false_alarms / len(table)
        changed = [n for n, t in table.items() if t["p"] < limit]
        return {"window": self.windows, "alarm": bool(changed), "changed": changed, "tests": table, "limit": limit, "advice": "retrain or go back" if "error" in changed else "look at the source of the data" if changed else "none"}


# ------------------------------------------------------------------ privacy
class PrivacyGate:
    """Decides what may leave this computer. Angles made from a sensitive value are as sensitive as the value: they can be turned back."""

    def __init__(self, sensitive: Sequence[str], approved: Mapping[str, Sequence[str]]):
        """``approved`` maps a provider to the sensitive columns it may get (usually none)."""
        self.sensitive, self.approved, self.log = set(sensitive), {k: set(v) for k, v in approved.items()}, []
        if any(v - self.sensitive for v in self.approved.values()):
            raise ValidationError("approvals name columns that are not listed as sensitive")

    def circuits(self, model: Model, w, rows: Sequence[Mapping[str, Any]], features: Sequence[str], *, provider: str) -> list[Any]:
        """Circuits for a provider, or an error before anything is made. The log holds names and counts, never values."""
        bad = sorted(set(features) & self.sensitive - self.approved.get(provider, set())) if provider != "local" else []
        if provider != "local" and provider not in self.approved or bad:
            self.log.append({"provider": provider, "rows": len(rows), "allowed": False, "columns": list(features)})
            raise SecurityError(f"provider {provider!r} is not approved" if provider not in self.approved else f"{provider!r} may not get {bad}")
        x = np.array([[float(r[f]) for f in features] for r in rows])
        used = {t.feature for t in model.turns if t.feature is not None}
        out = [model.circuit(row, w) for row in x]
        self.log.append({"provider": provider, "rows": len(rows), "allowed": True, "columns": [f for k, f in enumerate(features) if k in used]})
        return out


def private_fit(net: Net, x, y, *, task: str = "classification", noise: float, clip: float = 1.0, steps: int = 50, rate: float = 0.1, delta: float = 1e-5, seed: int | None = None) -> dict[str, Any]:
    """Training that hides whether any single row was used: clipped derivatives per row plus random noise.

    The result has the guarantee (epsilon, delta) for adding or removing one row, from zero-concentrated privacy: every step costs 1 / (2 noise**2).
    It covers this training only, not the choice of settings or the scaling of the features. Give no ``seed`` in real use: a known seed removes the protection.
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if not noise > 0 or not clip > 0 or not 0 < delta < 1 or not 1 <= steps <= 10_000 or len(x) != len(y):
        raise ValidationError("noise, clip and delta must be positive and there must be one label per row")
    rng, p = np.random.default_rng(seed), net.start(0)
    for _ in range(steps):
        total = [np.zeros_like(v) for v in p]
        for k in range(len(x)):
            _, g = gradient(net.loss(x[k:k + 1], y[k:k + 1], task), *p)
            size = math.sqrt(sum(float((v ** 2).sum()) for v in g))
            for t, v in zip(total, g):
                t += v * min(1.0, clip / max(size, 1e-300))
        p = [v - rate * (t + rng.normal(0, noise * clip, v.shape)) / len(x) for v, t in zip(p, total)]
    rho = steps / (2 * noise ** 2)
    return {"predict": net.predictor(p, task), "parameters": p, "epsilon": rho + 2 * math.sqrt(rho * math.log(1 / delta)), "delta": delta, "steps": steps, "seeded": seed is not None}


__all__ = ["MLTask", "data_quality", "Reducer", "reduction_study", "resource_audit", "Predictor", "ExperimentLog", "group_report", "choose_model", "PilotGate", "ModelRegistry", "serve_stream", "DriftMonitor", "PrivacyGate", "private_fit"]
