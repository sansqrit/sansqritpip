"""Circuits that are built for a task: grown gate by gate, made smaller after training, or searched for with equal budgets.

All three learn a number from -1 to 1 by least squares. Every study keeps the rows for testing apart until the end, repeats
everything for several seeds, counts the circuits that a device would have to run, and trains classical methods on the same rows.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, replace
from typing import Any, Mapping, Sequence

import numpy as np

from .autodiff_a28 import minimise
from .errors import ResourceLimitExceeded, ValidationError, VerificationError
from .learn_a24 import BASELINES, Model, Turn, adam, reuploading

__all__ = ["cancel_pairs", "gate_pool", "grow", "growth_study", "prune", "prune_study", "rebuild", "search_circuits", "search_study"]


def _rows(x, y, least=20):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.ndim != 2 or y.shape != (len(x),) or len(x) < least or not np.isfinite(x).all() or not np.isfinite(y).all() or np.abs(y).max() > 1:
        raise ValidationError(f"need {least} or more finite rows with one target from -1 to 1 each")
    if len(x) > 5000 or x.shape[1] > 40:
        raise ResourceLimitExceeded("at most 5000 rows and 40 features")
    return x, y


def _parts(n: int, seed: int):
    order = np.random.default_rng([seed, 37]).permutation(n)
    a, b = int(0.5 * n), int(0.75 * n)
    return order[:a], order[a:b], order[b:]


def _error(model, w, x, y) -> float:
    return float(np.mean((model.predict(x, w) - y) ** 2))


def _circuits(model: Model) -> int:
    """Circuits per row for the output and all derivatives: two for each trained rotation, four for each controlled one."""
    return 1 + 2 * sum((t.bias is not None or t.scale is not None) * (2 if t.gate.startswith("CR") else 1) for t in model.turns)


def _train(model, w, x, y, steps, rate):
    def slope(v):
        e = model.predict(x, v) - y
        return np.mean(e ** 2), model.gradient(x, v, (2 / len(y)) * e[:, None] * model._z)
    return adam(slope, w, steps=steps, rate=rate)[0] if steps and model.n_weights else np.array(w, dtype=float)


# ------------------------------------------------------------------ growing
def gate_pool(qubits: int, features: int) -> list[Turn]:
    """Gates to choose from: rotations by a trained angle or by a trained multiple of a feature, and rotations of two qubits."""
    out = [Turn(g, (q,), 0) for q in range(qubits) for g in ("Rx", "Ry", "Rz")]
    out += [Turn(g, (q,), scale=0, feature=f) for f in range(features) for q in range(qubits) for g in ("Rx", "Ry", "Rz")]
    for a in range(qubits):
        for b in range(a + 1, qubits):
            out += [Turn("RXX", (a, b), 0), Turn("RYY", (a, b), 0), Turn("CRy", (a, b), 0), Turn("CRy", (b, a), 0)]
    return out


def _insert(model: Model, t: Turn, k: int) -> Model:
    n = model.n_weights
    t = replace(t, bias=None if t.bias is None else n, scale=None if t.scale is None else n)
    return replace(model, turns=(*model.turns[:k], t, *model.turns[k:]), n_weights=n + 1)


_TRIALS = (-1.6, -0.5, 0.5, 1.6)


def grow(x, y, *, qubits: int = 3, max_gates: int = 16, steps: int = 30, rate: float = 0.1, patience: int = 3, tolerance: float = 1e-4, candidates: int = 200, choose: str = "best", seed: int = 0, check=None) -> dict[str, Any]:
    """Start with no gates and put in the one from ``gate_pool`` that lowers the error most, then train all weights again.

    A candidate is a gate, a place in the circuit and one of four angles; up to ``candidates`` of them are drawn for each step. Angles
    away from zero are needed because useful gates often have no slope there.
    The circuit with the smallest error on the rows of ``check`` (or a third of the rows) is returned, so growing too far does no harm.
    ``choose="random"`` adds random gates instead; it is the control for the choice.
    """
    x, y = _rows(x, y)
    if not 1 <= qubits <= 8 or not 1 <= max_gates <= 100 or not 1 <= steps <= 5000 or patience < 1 or not 1 <= candidates <= 100_000 or choose not in ("best", "random"):
        raise ValidationError("1 to 8 qubits, 1 to 100 gates, positive steps and patience, and best or random as choice")
    rng = np.random.default_rng(seed)
    if check is None:
        order = rng.permutation(len(x))
        cut = len(x) // 3
        xc, yc, x, y = x[order[:cut]], y[order[:cut]], x[order[cut:]], y[order[cut:]]
    else:
        xc, yc = _rows(*check, least=1)
    m, w, pool = Model("grown circuit", qubits, 0, x.shape[1], (), (0,)), np.zeros(0), gate_pool(qubits, x.shape[1])
    history, circuits = [{"gate": None, "training": _error(m, w, x, y), "validation": _error(m, w, xc, yc), "circuits": 0}], 0
    best = history[0]["validation"], m, w
    waited = 0
    while len(m.turns) < max_gates and waited < patience:
        places = len(pool) * (len(m.turns) + 1) * len(_TRIALS)
        tried = rng.choice(places, min(candidates, places) if choose == "best" else 1, replace=False)
        options = [(pool[c % len(pool)], c // len(pool) % (len(m.turns) + 1), _TRIALS[c // len(pool) // (len(m.turns) + 1)]) for c in map(int, tried)]
        if choose == "best":
            scores = [_error(_insert(m, g, k), np.append(w, a), x, y) for g, k, a in options]
            circuits += len(scores) * len(x)
            options = [options[int(np.argmin(scores))]]
        (g, k, a), = options
        m, w = _insert(m, g, k), np.append(w, a)
        w = _train(m, w, x, y, steps, rate)
        circuits += steps * len(x) * _circuits(m)
        now = (_error(m, w, x, y), _error(m, w, xc, yc))
        history.append({"gate": g.gate, "place": k, "qubits": list(g.qubits), "feature": g.feature, "training": now[0], "validation": now[1], "circuits": circuits})
        if now[1] < best[0] - tolerance:
            best, waited = (now[1], m, w), 0
        else:
            waited += 1
    return {"model": best[1], "weights": best[2], "history": history, "circuits": circuits, "stopped": "no better for a while" if waited >= patience else "largest number of gates", "choose": choose, "seed": seed}


def _network(x, y, z, numbers, steps, seed, rate=0.05):
    """A classical network with about as many trained numbers, trained with as many steps."""
    from .study_a28 import mlp
    net = mlp(x.shape[1], max(1, round((numbers - 1) / (x.shape[1] + 2))))
    mean, spread = x.mean(0), np.where(x.std(0) == 0, 1, x.std(0))
    p, _ = minimise(net.loss((x - mean) / spread, y, "regression"), net.start(seed), steps=steps, rate=rate)
    return net.predictor(p, "regression")((z - mean) / spread), net.size


def _summary(runs, seeds, extra):
    names = list(dict.fromkeys(r["method"] for r in runs))
    mean = {n: {k: float(np.mean([r[k] for r in runs if r["method"] == n])) for k in ("test_error", "accuracy", "gates", "two_qubit_gates", "numbers", "circuits")} for n in names}
    return {"table": mean, "spread": {n: float(np.std([r["test_error"] for r in runs if r["method"] == n])) for n in names}, "runs": runs, "seeds": list(seeds), **extra, "scope": "noise-free simulation on this data set; not evidence of a quantum advantage"}


def _result(method, seed, p, y, *, gates=0, two=0, numbers=0, circuits=0, **more):
    return {"method": method, "seed": seed, "test_error": float(np.mean((p - y) ** 2)), "accuracy": float(np.mean((p >= 0) == (y >= 0))), "gates": gates, "two_qubit_gates": two, "numbers": numbers, "circuits": circuits, **more}


def _of(method, seed, m, w, x, y, circuits, **more):
    return _result(method, seed, m.predict(x, w), y, gates=len(m.turns), two=sum(len(t.qubits) == 2 for t in m.turns), numbers=m.n_weights, circuits=circuits, **more)


def _classical(x, y, z, truth, numbers, steps, seed):
    out = [_result(k, seed, np.asarray(f(x, y, z)), truth, numbers=len(x) if "kernel" in k else x.shape[1] + 1) for k, f in BASELINES.items()]
    p, size = _network(x, y, z, numbers, steps, seed)
    return [*out, _result("network of equal size", seed, p, truth, numbers=size)]


def growth_study(x, y, *, qubits: int = 3, max_gates: int = 16, steps: int = 30, seeds: Sequence[int] = (0, 1, 2)) -> dict[str, Any]:
    """Grown circuits against random growth, a fixed layered circuit with at least as many weights and the same number of circuit runs, and classical methods."""
    x, y = _rows(x, y)
    runs = []
    for seed in seeds:
        a, b, c = _parts(len(x), seed)
        g = grow(x[a], y[a], qubits=qubits, max_gates=max_gates, steps=steps, seed=seed, check=(x[b], y[b]))
        r = grow(x[a], y[a], qubits=qubits, max_gates=max_gates, steps=steps, seed=seed, check=(x[b], y[b]), choose="random", patience=max_gates)
        layers = 1
        while (fixed := reuploading(x.shape[1], qubits=qubits, layers=layers)).n_weights < g["model"].n_weights and layers < 10:
            layers += 1
        count = max(1, g["circuits"] // (len(a) * _circuits(fixed)))
        w = _train(fixed, np.random.default_rng(seed).normal(0, 0.5, fixed.n_weights), x[a], y[a], count, 0.1)
        runs += [_of("grown", seed, g["model"], g["weights"], x[c], y[c], g["circuits"], history=g["history"]), _of("random growth", seed, r["model"], r["weights"], x[c], y[c], r["circuits"]),
                 _of("fixed layers", seed, fixed, w, x[c], y[c], count * len(a) * _circuits(fixed))]
        both = np.concatenate([a, b])
        runs += _classical(x[both], y[both], x[c], y[c], g["model"].n_weights, 300, seed)
    return _summary(runs, seeds, {"steps_per_gate": steps, "qubits": qubits})


# ------------------------------------------------------------------ making smaller
def cancel_pairs(model: Model) -> Model:
    """Remove two equal CZ or CNOT gates if nothing on their qubits lies between them. The state stays exactly the same."""
    turns = list(model.turns)
    k = 0
    while k < len(turns):
        t = turns[k]
        if t.gate in ("CZ", "CNOT"):
            for j in range(k + 1, len(turns)):
                u = turns[j]
                if u.gate == t.gate and (u.qubits == t.qubits or t.gate == "CZ" and set(u.qubits) == set(t.qubits)):
                    del turns[j], turns[k]
                    k = -1
                    break
                if set(u.qubits) & set(t.qubits):
                    break
            if k == -1:
                k = 0
                continue
        k += 1
    return replace(model, turns=tuple(turns))


def _without(model: Model, w, k: int) -> tuple[Model, np.ndarray]:
    """The circuit without gate k, and only the weights that are still used."""
    m = cancel_pairs(replace(model, turns=model.turns[:k] + model.turns[k + 1:]))
    used = sorted({i for t in m.turns for i in (t.bias, t.scale) if i is not None})
    new = {old: i for i, old in enumerate(used)}
    turns = tuple(replace(t, bias=None if t.bias is None else new[t.bias], scale=None if t.scale is None else new[t.scale]) for t in m.turns)
    return replace(m, turns=turns, n_weights=len(used)), np.asarray(w, dtype=float)[used]


def prune(model: Model, w, x, y, *, allowed: float = 0.01, steps: int = 20, rate: float = 0.05, max_removed: int | None = None, choose: str = "least", seed: int = 0) -> dict[str, Any]:
    """Remove the gate whose absence hurts least, train a little, and go on while the error stays within ``allowed`` of the start.

    CZ and CNOT gates are candidates too. ``choose="random"`` removes random gates without looking at the limit: the control.
    """
    x, y = _rows(x, y, least=2)
    if allowed < 0 or steps < 0 or choose not in ("least", "random") or choose == "random" and max_removed is None:
        raise ValidationError("a limit of at least 0, and for random removal the number of gates to remove")
    model._inputs(x, w)
    rng, m, w, circuits = np.random.default_rng(seed), model, np.array(w, dtype=float), 0
    start = _error(m, w, x, y)
    history = []
    while m.turns and (max_removed is None or len(model.turns) - len(m.turns) < max_removed):
        if choose == "random":
            k = int(rng.integers(len(m.turns)))
        else:
            scores = [_error(*_without(m, w, k), x, y) for k in range(len(m.turns))]
            circuits += len(scores) * len(x)
            k = int(np.argmin(scores))
        t = m.turns[k]
        small, v = _without(m, w, k)
        v = _train(small, v, x, y, steps, rate)
        circuits += steps * len(x) * _circuits(small)
        now = _error(small, v, x, y)
        if choose == "least" and now > start + allowed:
            break
        m, w = small, v
        history.append({"removed": t.gate, "qubits": list(t.qubits), "gates": len(m.turns), "weights": m.n_weights, "error": now})
    return {"model": replace(m, name=f"{model.name}, smaller"), "weights": w, "error": [start, _error(m, w, x, y)], "gates": [len(model.turns), len(m.turns)], "history": history, "circuits": circuits,
            "two_qubit_gates": [sum(len(t.qubits) == 2 for t in q.turns) for q in (model, m)], "allowed": allowed, "seed": seed}


def _prune_network(net, p, x, y, keep: int, steps: int):
    """The usual classical way: the numbers of smallest size become zero and stay zero."""
    size = np.concatenate([np.abs(v).ravel() for v in p])
    limit = np.sort(size)[-keep] if 0 < keep < len(size) else 0.0
    masks = [np.abs(v) >= limit for v in p]
    loss = net.loss(x, y, "regression")
    q, _ = minimise(lambda *v: loss(*(a * b for a, b in zip(v, masks))), p, steps=steps, rate=0.03)
    return net.predictor([a * b for a, b in zip(q, masks)], "regression"), int(sum(b.sum() for b in masks))


def prune_study(model: Model, x, y, *, allowed: float = 0.02, steps: int = 80, seeds: Sequence[int] = (0, 1, 2)) -> dict[str, Any]:
    """Held-out error before and after, for random removal of as many gates, and for a classical network made smaller by the same share."""
    from .study_a28 import mlp
    x, y = _rows(x, y)
    runs = []
    for seed in seeds:
        a, b, c = _parts(len(x), seed)
        a = np.concatenate([a, b])
        w = _train(model, np.random.default_rng(seed).normal(0, 0.5, model.n_weights), x[a], y[a], steps, 0.1)
        p = prune(model, w, x[a], y[a], allowed=allowed)
        r = prune(model, w, x[a], y[a], choose="random", max_removed=p["gates"][0] - p["gates"][1], seed=seed)
        cost = steps * len(a) * _circuits(model)
        runs += [_of("trained", seed, model, w, x[c], y[c], cost), _of("made smaller", seed, p["model"], p["weights"], x[c], y[c], cost + p["circuits"]), _of("random removal", seed, r["model"], r["weights"], x[c], y[c], cost + r["circuits"])]
        net = mlp(x.shape[1], max(1, round((model.n_weights - 1) / (x.shape[1] + 2))))
        mean, spread = x[a].mean(0), np.where(x[a].std(0) == 0, 1, x[a].std(0))
        z, t = (x[a] - mean) / spread, (x[c] - mean) / spread
        q, _ = minimise(net.loss(z, y[a], "regression"), net.start(seed), steps=300, rate=0.05)
        keep = max(1, round(net.size * p["model"].n_weights / model.n_weights))
        f, left = _prune_network(net, q, z, y[a], keep, 100)
        runs += [_result("network", seed, net.predictor(q, "regression")(t), y[c], numbers=net.size), _result("network, smaller", seed, f(t), y[c], numbers=left)]
        runs += [_result(k, seed, np.asarray(g(x[a], y[a], x[c])), y[c]) for k, g in BASELINES.items()]
    return _summary(runs, seeds, {"allowed": allowed, "steps": steps})


# ------------------------------------------------------------------ searching
def _id(turns: Sequence[Turn]) -> str:
    return hashlib.sha256(json.dumps([asdict(t) for t in turns], sort_keys=True).encode()).hexdigest()[:16]


def _numbered(turns: Sequence[Turn]) -> tuple[tuple[Turn, ...], int]:
    out, n = [], 0
    for t in turns:
        if t.bias is not None or t.scale is not None:
            t = replace(t, bias=None if t.bias is None else n, scale=None if t.scale is None else n)
            n += 1
        out.append(t)
    return tuple(out), n


def _changed(turns, pool, rng, limits) -> tuple[list[Turn], str]:
    turns, ways = list(turns), []
    if len(turns) < limits[1]:
        ways.append("add")
    if len(turns) > limits[0]:
        ways.append("remove")
    ways += ["replace", "swap"] if len(turns) > 1 else ["replace"]
    way = str(rng.choice(ways))
    k = int(rng.integers(len(turns) + (way == "add")))
    if way == "add":
        turns.insert(k, pool[rng.integers(len(pool))])
    elif way == "remove":
        del turns[k]
    elif way == "replace":
        turns[k] = pool[rng.integers(len(pool))]
    else:
        j = int(rng.integers(len(turns)))
        turns[k], turns[j] = turns[j], turns[k]
    return turns, f"{way} at {k}"


def search_circuits(x, y, *, method: str = "evolution", qubits: int = 3, trials: int = 24, steps: int = 40, rate: float = 0.1, gates: tuple[int, int] = (4, 16), seed: int = 0) -> dict[str, Any]:
    """Look for a circuit (``evolution`` or ``random``) or a small network (``classical``). Every trial gets the same rows and the same number of training steps.

    Trials are compared on validation rows. The best one is tested once on rows that no trial has seen. Every trial is recorded with its
    gates, weights, seed, parent and change, so that ``rebuild`` can make it again and check its number.
    """
    x, y = _rows(x, y)
    if method not in ("evolution", "random", "classical") or not 2 <= trials <= 1000 or not 1 <= steps <= 5000 or not 1 <= gates[0] <= gates[1] <= 100 or not 1 <= qubits <= 8:
        raise ValidationError("evolution, random or classical; 2 to 1000 trials; positive steps; 1 to 8 qubits; and a range of gates")
    a, b, c = _parts(len(x), seed)
    rng, records, pool = np.random.default_rng([seed, trials]), [], gate_pool(qubits, x.shape[1])
    mean, spread = x[a].mean(0), np.where(x[a].std(0) == 0, 1, x[a].std(0))
    for k in range(trials):
        if method == "classical":
            from .study_a28 import mlp
            hidden, pace = int(rng.integers(1, 13)), float(rng.choice([0.02, 0.05, 0.1]))
            net = mlp(x.shape[1], hidden)
            p, _ = minimise(net.loss((x[a] - mean) / spread, y[a], "regression"), net.start(k), steps=steps, rate=pace)
            f = net.predictor(p, "regression")
            fail = [float(np.mean((f((x[q] - mean) / spread) - y[q]) ** 2)) for q in (a, b)]
            records.append({"id": hashlib.sha256(f"{hidden} {pace}".encode()).hexdigest()[:16], "trial": k, "parent": None, "change": None, "hidden": hidden, "rate": pace, "numbers": net.size, "gates": 0, "two_qubit_gates": 0, "circuits": 0,
                            "seed": k, "steps": steps, "training": fail[0], "validation": fail[1], "weights": [v.tolist() for v in p]})
            continue
        parent = change = None
        if method == "evolution" and k >= max(2, trials // 3):
            some = rng.choice(len(records), min(4, len(records)), replace=False)
            up = min((records[i] for i in some), key=lambda r: r["validation"])
            parent = up["trial"]
            turns, change = _changed([Turn(**{**t, "qubits": tuple(t["qubits"])}) for t in up["turns"]], pool, rng, gates)
        else:
            turns = [pool[i] for i in rng.integers(len(pool), size=int(rng.integers(gates[0], gates[1] + 1)))]
        turns, n = _numbered(turns)
        m = Model("searched circuit", qubits, n, x.shape[1], turns, (0,))
        w = _train(m, np.random.default_rng(k).normal(0, 0.5, n), x[a], y[a], steps, rate)
        records.append({"id": _id(turns), "trial": k, "parent": parent, "change": change, "turns": [{**asdict(t), "qubits": list(t.qubits)} for t in turns], "numbers": n, "gates": len(turns), "two_qubit_gates": sum(len(t.qubits) == 2 for t in turns),
                        "circuits": steps * len(a) * _circuits(m), "seed": k, "steps": steps, "training": _error(m, w, x[a], y[a]), "validation": _error(m, w, x[b], y[b]), "weights": w.tolist()})
    best = min(records, key=lambda r: (r["validation"], r["gates"], r["trial"]))
    if method == "classical":
        p = net_predict(best, x.shape[1])((x[c] - mean) / spread)
    else:
        m, w = rebuild(best, features=x.shape[1], qubits=qubits)
        p = m.predict(x[c], w)
    line, at = [best["trial"]], best
    while at["parent"] is not None:
        at = records[at["parent"]]
        line.append(at["trial"])
    return {"method": method, "best": best, "line": line[::-1], "trials": records, "test_error": float(np.mean((p - y[c]) ** 2)), "accuracy": float(np.mean((p >= 0) == (y[c] >= 0))), "circuits": sum(r["circuits"] for r in records),
            "budget": {"trials": trials, "steps": steps, "training_rows": len(a)}, "rows": {"train": len(a), "validation": len(b), "test": len(c)}, "seed": seed, "qubits": qubits, "features": x.shape[1],
            "history_sha256": hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()}


def net_predict(record: Mapping[str, Any], features: int):
    """The network of a classical trial."""
    from .study_a28 import mlp
    return mlp(features, record["hidden"]).predictor([np.array(v) for v in record["weights"]], "regression")


def rebuild(record: Mapping[str, Any], *, features: int, qubits: int, check: tuple | None = None) -> tuple[Model, np.ndarray]:
    """Circuit and weights of a recorded trial. A record whose gates do not fit its id is refused; ``check`` holds (x, y) with the recorded training error."""
    try:
        turns = tuple(Turn(**{**t, "qubits": tuple(t["qubits"])}) for t in record["turns"])
        w, name = np.array(record["weights"], dtype=float), record["id"]
        m = Model("searched circuit", qubits, len(w), features, turns, (0,))
    except (KeyError, TypeError, ValueError) as exc:
        raise ValidationError("this is not a record of a searched circuit") from exc
    if _id(turns) != name:
        raise VerificationError("the gates do not belong to this id")
    if check is not None and abs(_error(m, w, *(np.asarray(v, dtype=float) for v in check)) - record["training"]) > 1e-9:
        raise VerificationError("these weights do not give the recorded error on these rows")
    return m, w


def search_study(x, y, *, qubits: int = 3, trials: int = 24, steps: int = 40, seeds: Sequence[int] = (0, 1, 2)) -> dict[str, Any]:
    """Evolution, random circuits and classical networks with equal numbers of trials, steps and rows, and two classical methods without a search."""
    x, y = _rows(x, y)
    runs = []
    for seed in seeds:
        for method in ("evolution", "random", "classical"):
            r = search_circuits(x, y, method=method, qubits=qubits, trials=trials, steps=steps, seed=seed)
            q = r["best"]
            runs.append({"method": method, "seed": seed, "test_error": r["test_error"], "accuracy": r["accuracy"], "validation": q["validation"], "gates": q["gates"], "two_qubit_gates": q["two_qubit_gates"], "numbers": q["numbers"], "circuits": r["circuits"], "id": q["id"], "line": r["line"], "history_sha256": r["history_sha256"]})
        a, b, c = _parts(len(x), seed)
        a = np.concatenate([a, b])
        runs += [_result(k, seed, np.asarray(f(x[a], y[a], x[c])), y[c]) for k, f in BASELINES.items()]
    return _summary(runs, seeds, {"budget": {"trials": trials, "steps": steps}})

