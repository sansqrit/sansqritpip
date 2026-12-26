"""What makes a state, a measurement or a channel useful: contextuality, discord and the capacities of a one-qubit channel.

Values are in bits. Capacities come with a lower and an upper limit, or say that they are only a lower limit. For estimates from counts see
``fraction_from_counts``, ``capacity_from_counts`` and ``tomography_a34.with_bootstrap``.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from itertools import product
from typing import Any

import numpy as np
from scipy.optimize import linprog, minimize
from scipy.sparse import csr_matrix

from .errors import ResourceLimitExceeded, ValidationError
from .quantum.information import choi_to_kraus, density, kraus_to_choi
from .tomography_a34 import process_tomography

_PAULI = (np.array([[0, 1], [1, 0]], complex), np.array([[0, -1j], [1j, 0]]), np.diag([1.0 + 0j, -1]))
Model = Mapping[tuple[str, ...], Mapping[tuple[int, ...], float]]


# ------------------------------------------------------------------ contextuality
def _table(model: Model) -> tuple[list[tuple[int, int]], np.ndarray, csr_matrix, list[str]]:
    contexts = list(model)
    names = sorted({a for c in contexts for a in c})
    if not contexts or any(len(set(c)) != len(c) for c in contexts):
        raise ValidationError("contexts are rows of different measurements")
    if len(names) > 16:
        raise ResourceLimitExceeded("at most 16 measurements; every joint assignment is listed")
    every = np.array(list(product((0, 1), repeat=len(names))))
    rows, values, r, c = [], [], [], []
    for k, context in enumerate(contexts):
        total = sum(model[context].values())
        if abs(total - 1) > 1e-6 or min(model[context].values()) < -1e-9:
            raise ValidationError("the chances of a context add up to 1")
        at = [names.index(a) for a in context]
        for out in product((0, 1), repeat=len(context)):
            hit = np.flatnonzero((every[:, at] == out).all(axis=1))
            r += [len(rows)] * len(hit)
            c += hit.tolist()
            rows.append((k, int("".join(map(str, out)), 2)))
            values.append(max(0.0, float(model[context].get(out, 0.0))))
    return rows, np.array(values), csr_matrix((np.ones(len(r)), (r, c)), shape=(len(rows), len(every))), names


def contextual_fraction(model: Model) -> dict[str, Any]:
    """The part of a table of chances that no assignment of fixed results to all measurements can explain: 0 for a classical table, 1 at most.

    ``model`` maps contexts (measurements done together, results 0 and 1) to chances of results. ``test`` is the inequality that shows it: numbers for
    every result whose weighted sum is at least 1 for all classical tables, and 1 minus the fraction here (Abramsky, Barbosa, Mansfield 2017)."""
    rows, v, m, names = _table(model)
    r = linprog(-np.ones(m.shape[1]), A_ub=m, b_ub=v, bounds=(0, None), method="highs")
    if not r.success:
        raise ValidationError(f"the solver stopped: {r.message}")
    weights = np.maximum(-r.ineqlin.marginals, 0)
    contexts = list(model)
    test: dict = {}
    for (k, out), w in zip(rows, weights):
        test.setdefault(contexts[k], {})[tuple(int(b) for b in format(out, f"0{len(contexts[k])}b"))] = float(w)
    return {"fraction": float(min(1.0, max(0.0, 1 + r.fun))), "test": test, "measurements": names}


def table_of(state: Any, measurements: Mapping[str, Any], contexts: Sequence[Sequence[str]]) -> dict[tuple[str, ...], dict[tuple[int, ...], float]]:
    """Chances from a state and observables with the values +1 (result 0) and -1 (result 1). Observables of one context have to commute."""
    rho = density(state) if len(np.shape(state)) == 1 and len(state).bit_count() == 1 else np.asarray(state, complex)
    if rho.ndim == 1:
        rho = np.outer(rho, rho.conj())
    d, ops = len(rho), {k: np.asarray(a, complex) for k, a in measurements.items()}
    if abs(np.trace(rho) - 1) > 1e-9 or np.linalg.eigvalsh(rho)[0] < -1e-9 or any(a.shape != (d, d) or not np.allclose(a @ a, np.eye(d)) or not np.allclose(a, a.conj().T) for a in ops.values()):
        raise ValidationError("a state and observables with the values +1 and -1 are needed")
    out = {}
    for c in contexts:
        if any(not np.allclose(ops[a] @ ops[b], ops[b] @ ops[a]) for a in c for b in c):
            raise ValidationError(f"{', '.join(c)} cannot be measured together")
        out[tuple(c)] = {}
        for bits in product((0, 1), repeat=len(c)):
            p = np.eye(d, dtype=complex)
            for a, b in zip(c, bits):
                p = p @ (np.eye(d) + (1 - 2 * b) * ops[a]) / 2
            out[tuple(c)][bits] = float(np.trace(p @ rho).real)
    return out


def fraction_from_counts(model: Model, shots: int, *, seed: int = 0) -> dict[str, Any]:
    """Contextual fraction from ``shots`` results per context, drawn from the table.

    The fraction of raw counts is never too small on average, and clearly too large for tables near the classical ones, because noise looks contextual. Therefore one half of the counts chooses the test and the other half
    evaluates it: ``at_least`` is an unbiased lower limit of the true fraction, with its standard error."""
    if shots < 4:
        raise ValidationError("at least 4 shots per context")
    rng = np.random.default_rng(seed)

    def draw(n):
        out = {}
        for c, p in model.items():
            keys = list(p)
            q = np.maximum([p[k] for k in keys], 0)
            out[c] = dict(zip(keys, (rng.multinomial(n, q / q.sum()) / n).tolist()))
        return out
    one, two = draw(shots // 2), draw(shots - shots // 2)
    test = contextual_fraction(one)["test"]
    total = variance = 0.0
    for c, w in test.items():
        keys = list(two[c])
        f, a = np.array([two[c][k] for k in keys]), np.array([w.get(k, 0.0) for k in keys])
        total += f @ a
        variance += (f @ a**2 - (f @ a) ** 2) / (shots - shots // 2)
    return {"at_least": float(1 - total), "error": math.sqrt(max(variance, 0.0)), "raw": contextual_fraction(one)["fraction"], "exact": contextual_fraction(model)["fraction"], "shots": shots * len(model), "contexts": len(model)}


def pentagon() -> tuple[np.ndarray, dict[str, np.ndarray], list[tuple[str, str]]]:
    """The smallest contextual system: five measurements of one three-level system, neighbours can be measured together (Klyachko and others 2008)."""
    c = math.cos(math.pi / 5) / (1 + math.cos(math.pi / 5))
    ops = {}
    for k in range(5):
        a = 4 * math.pi * k / 5
        v = np.array([math.sqrt(1 - c) * math.cos(a), math.sqrt(1 - c) * math.sin(a), math.sqrt(c)])
        ops[f"A{k}"] = np.eye(3) - 2 * np.outer(v, v)
    return np.array([0.0, 0.0, 1.0]), ops, [(f"A{k}", f"A{(k + 1) % 5}") for k in range(5)]


def magic_square() -> tuple[dict[str, np.ndarray], list[tuple[str, str, str]]]:
    """Nine measurements of two qubits whose results cannot be fixed in advance, for any state (Mermin and Peres)."""
    x, y, z = _PAULI
    i = np.eye(2)
    square = [["ZI", "IZ", "ZZ"], ["IX", "XI", "XX"], ["ZX", "XZ", "YY"]]
    one = {"I": i, "X": x, "Y": y, "Z": z}
    return {w: np.kron(one[w[0]], one[w[1]]) for row in square for w in row}, [tuple(r) for r in square] + [tuple(c) for c in zip(*square)]


# ------------------------------------------------------------------ discord
def _entropy(p: np.ndarray) -> float:
    p = p[p > 1e-15]
    return float(-p @ np.log2(p))


def discord(state: Any) -> dict[str, float]:
    """Quantum discord of two qubits when the second one (the last factor) is measured, over all measurements with two results.

    ``correlation`` is the mutual information, ``classical`` the part that such a measurement can reach."""
    r = density(state)
    if r.shape != (4, 4):
        raise ValidationError("two qubits are needed")
    t = r.reshape(2, 2, 2, 2)
    a, b = np.trace(t, axis1=1, axis2=3), np.trace(t, axis1=0, axis2=2)
    s_a, s_b, s_ab = (_entropy(np.linalg.eigvalsh(m)) for m in (a, b, r))
    parts = np.array([np.einsum("ajbk,kj->ab", t, p) for p in _PAULI])

    def rest(angles):
        n = np.array([math.sin(angles[0]) * math.cos(angles[1]), math.sin(angles[0]) * math.sin(angles[1]), math.cos(angles[0])])
        out = 0.0
        for sign in (1, -1):
            m = (a + sign * np.tensordot(n, parts, axes=1)) / 2
            p = float(np.trace(m).real)
            if p > 1e-12:
                out += p * _entropy(np.maximum(np.linalg.eigvalsh(m / p), 0))
        return out
    grid = sorted(((rest(g), g) for g in product(np.linspace(0, math.pi / 2, 13), np.linspace(0, 2 * math.pi, 24, endpoint=False))), key=lambda x: x[0])
    best = min(minimize(rest, g, method="Nelder-Mead", options={"xatol": 1e-7, "fatol": 1e-12, "maxiter": 2000}).fun for _, g in grid[:4])
    total, classical = s_a + s_b - s_ab, s_a - best
    return {"discord": max(0.0, total - classical), "classical": classical, "correlation": total}


# ------------------------------------------------------------------ capacities
def _channel(kraus: Sequence[Any]) -> list[np.ndarray]:
    ks = [np.asarray(k, complex) for k in kraus]
    kraus_to_choi(ks)
    if any(k.shape != (2, 2) for k in ks):
        raise ValidationError("a channel of one qubit is needed")
    return choi_to_kraus(kraus_to_choi(ks))  # as few operators as possible


def _bloch(n: np.ndarray) -> np.ndarray:
    return (np.eye(2) + np.tensordot(n, np.array(_PAULI), axes=1)) / 2


def _log2(m: np.ndarray) -> np.ndarray:
    w, v = np.linalg.eigh(m)
    return (v * np.log2(np.maximum(w, 1e-300))) @ v.conj().T


def classical_capacity(kraus: Sequence[Any], *, gap: float = 1e-6) -> dict[str, Any]:
    """Bits per use for signals of single qubits, not entangled over several uses (Holevo capacity), between ``value`` and ``at_most``.

    Finds the ensemble step by step: the upper limit is the largest distance of any signal from the mean output; that signal is then added."""
    ks = _channel(kraus)
    k = np.arange(60) + 0.5
    polar, turn = np.arccos(1 - 2 * k / 60), math.pi * (1 + 5**0.5) * k
    signals = [*np.stack([np.sin(polar) * np.cos(turn), np.sin(polar) * np.sin(turn), np.cos(polar)], axis=1), *np.eye(3), *-np.eye(3)]
    send = lambda n: sum(a @ _bloch(n) @ a.conj().T for a in ks)
    outputs = [send(n) for n in signals]
    own = [-_entropy(np.linalg.eigvalsh(o)) for o in outputs]
    p = np.full(len(signals), 1 / len(signals))
    low = high = 0.0
    for _ in range(60):
        arr, s = np.array(outputs), np.array(own)
        for _ in range(3000):
            log = _log2(np.tensordot(p, arr, axes=1))
            far = s - np.einsum("kij,ji->k", arr, log).real
            low = float(p @ far)
            if far.max() - low < gap / 10:
                break
            p = p * np.exp2(far - far.max())
            p /= p.sum()

        def distance(x):
            n = np.array([math.sin(x[0]) * math.cos(x[1]), math.sin(x[0]) * math.sin(x[1]), math.cos(x[0])])
            o = send(n)
            return -(-_entropy(np.linalg.eigvalsh(o)) - float(np.trace(o @ log).real)), n
        starts = [signals[j] for j in np.argsort(-far)[:3]]
        found = []
        for n in starts:
            r = minimize(lambda x: distance(x)[0], [math.acos(max(-1, min(1, n[2]))), math.atan2(n[1], n[0])], method="Nelder-Mead", options={"xatol": 1e-8, "fatol": 1e-13})
            found.append((-r.fun, distance(r.x)[1]))
        high, n = max(found, key=lambda x: x[0])
        high = max(high, float(far.max()))
        if high - low < gap:
            break
        keep = p > 1e-9
        signals, outputs, own, p = ([x for x, y in zip(z, keep) if y] for z in (signals, outputs, own, p.tolist()))
        signals, outputs = [*signals, n], [*outputs, send(n)]
        own = [*own, -_entropy(np.linalg.eigvalsh(outputs[-1]))]
        p = np.array([*(0.9 * np.array(p) / sum(p)), 0.1])
    return {"value": low, "at_most": high, "signals": [(float(w), n) for w, n in zip(p, signals) if w > 1e-4]}


def _best(function: Callable[[np.ndarray], float]) -> tuple[float, np.ndarray]:
    """Maximum over all states of a qubit."""
    inside = lambda x: x / math.sqrt(1 + x @ x)
    best = None
    for start in ([0, 0, 0.1], [0.1, 0, 0], [0, 0.1, 0], [0, 0, 1.0], [0, 0, -1.0], [1.0, 0, 0], [0, 1.0, 0]):
        r = minimize(lambda x: -function(inside(x)), start, method="Nelder-Mead", options={"xatol": 1e-9, "fatol": 1e-13, "maxiter": 4000})
        if best is None or -r.fun > best[0]:
            best = -r.fun, inside(r.x)
    return best


def _balance(ks: list[np.ndarray], n: np.ndarray) -> tuple[float, float, float]:
    rho = _bloch(n)
    out = sum(a @ rho @ a.conj().T for a in ks)
    lost = np.array([[np.trace(a @ rho @ b.conj().T) for b in ks] for a in ks])
    return tuple(_entropy(np.maximum(np.linalg.eigvalsh(m), 0)) for m in (rho, out, lost))


def quantum_capacity(kraus: Sequence[Any]) -> dict[str, Any]:
    """Qubits per use that can be sent without errors: the largest coherent information of one use.

    ``exact`` is true for channels with one or two Kraus operators, where more uses together cannot do better (Wolf and Perez-Garcia 2007). Otherwise the value is a lower limit."""
    ks = _channel(kraus)
    value, n = _best(lambda x: (lambda s: s[1] - s[2])(_balance(ks, x)))
    return {"value": max(0.0, value), "exact": len(ks) <= 2, "input": n}


def assisted_capacity(kraus: Sequence[Any]) -> dict[str, Any]:
    """Classical bits per use when sender and receiver share as many entangled pairs as they like. Exact: the function has a single maximum. Half of it is the number of qubits."""
    ks = _channel(kraus)
    value, n = _best(lambda x: (lambda s: s[0] + s[1] - s[2])(_balance(ks, x)))
    return {"value": value, "exact": True, "input": n, "pairs_per_use": _balance(ks, n)[0]}


def capacity_from_counts(kraus: Sequence[Any], shots: int, *, kind: str = "quantum", repeats: int = 40, seed: int = 0) -> dict[str, Any]:
    """A capacity of a channel that is only known from process tomography, with a 95% range from repeating the experiment with the estimate."""
    f = {"classical": lambda k: classical_capacity(k, gap=1e-4)["value"], "quantum": lambda k: quantum_capacity(k)["value"], "assisted": lambda k: assisted_capacity(k)["value"]}.get(kind)
    if f is None or repeats < 10:
        raise ValidationError("kind is 'classical', 'quantum' or 'assisted'; at least 10 repetitions")
    got = choi_to_kraus(process_tomography(kraus, shots=shots, seed=seed)["choi"])
    value = f(got)
    again = [f(choi_to_kraus(process_tomography(got, shots=shots, seed=seed + 1 + k)["choi"])) for k in range(repeats)]
    low, high = np.quantile(again, [0.025, 0.975])
    return {"value": value, "interval": (max(0.0, 2 * value - float(high)), 2 * value - float(low)), "exact": f(kraus), "shift": float(np.mean(again) - value), "shots": shots}


__all__ = ["contextual_fraction", "table_of", "fraction_from_counts", "pentagon", "magic_square", "discord", "classical_capacity", "quantum_capacity", "assisted_capacity", "capacity_from_counts"]
