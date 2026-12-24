"""What a trained circuit can reach before it is trained: expressibility, entanglement and slopes, and whether these numbers say anything about learning.

Expressibility is the distance (Kullback-Leibler, in nats) between the overlaps of random states of the circuit and those of
random states of the whole space; 0 is best. A finite sample never gives 0, so every result has the ``floor`` that truly random
states would show with the same number of pairs.
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

from .errors import ResourceLimitExceeded, ValidationError
from .learn_a24 import BASELINES, Model, fit

__all__ = ["describe", "diagnose", "entangling", "expressibility", "haar_divergence", "meyer_wallach", "quality_study"]


def _random_states(model: Model, count: int, rng, row=None) -> np.ndarray:
    """States for random weights from -pi to pi, and random features of the same size if no row is given."""
    out = np.empty((count, 1 << model.n_qubits), dtype=complex)
    for k in range(count):
        x = rng.uniform(-math.pi, math.pi, model.n_features) if row is None else np.asarray(row, dtype=float)
        out[k] = model.states(x[None], rng.uniform(-math.pi, math.pi, model.n_weights))[0]
    return out


def haar_divergence(overlaps, dimension: int, *, bins: int = 75) -> float:
    """Distance between measured overlaps |<a|b>|**2 and those of random states of ``dimension`` numbers, over equal bins."""
    f = np.asarray(overlaps, dtype=float)
    if f.ndim != 1 or not len(f) or not np.isfinite(f).all() or f.min() < -1e-9 or f.max() > 1 + 1e-9 or dimension < 2 or type(bins) is not int or not 2 <= bins <= 10_000:
        raise ValidationError("need overlaps from 0 to 1, a dimension of at least 2 and 2 to 10000 bins")
    p = np.histogram(np.clip(f, 0, 1), bins, (0, 1))[0] / len(f)
    # Random states have an overlap above u with the chance (1 - u)^(dimension - 1). Logarithms, because these numbers get tiny.
    up = np.log1p(-np.arange(bins) / bins) * (dimension - 1)
    ratio = np.append((dimension - 1) * np.log1p(-1 / (bins - np.arange(bins - 1))), -np.inf)
    log_q = up + np.log(-np.expm1(ratio))
    used = p > 0
    return float((p[used] * (np.log(p[used]) - log_q[used])).sum())


def _pairs(pairs, shots, limit=1_000_000):
    if type(pairs) is not int or not 20 <= pairs <= limit or shots is not None and (type(shots) is not int or shots < 1):
        raise ValidationError(f"20 to {limit} pairs, and a positive number of shots or none")


def expressibility(model: Model, *, pairs: int = 2000, bins: int = 75, row=None, shots: int | None = None, seed: int = 0) -> dict[str, Any]:
    """Distance of the circuit's states from random states. ``shots`` measures every overlap with that many runs, which adds noise of its own."""
    _pairs(pairs, shots, 100_000)
    rng, d = np.random.default_rng(seed), 1 << model.n_qubits
    a, b = _random_states(model, pairs, rng, row), _random_states(model, pairs, rng, row)
    f = np.clip(np.abs((a.conj() * b).sum(1)) ** 2, 0, 1)
    if shots is not None:
        f = rng.binomial(shots, f) / shots
    # The same calculation for states that are random for certain: overlaps with density (d - 1)(1 - F)^(d - 2).
    truly = 1 - rng.random((20, pairs)) ** (1 / (d - 1))
    if shots is not None:
        truly = rng.binomial(shots, truly) / shots
    floor = [haar_divergence(t, d, bins=bins) for t in truly]
    boot = [haar_divergence(f[rng.integers(pairs, size=pairs)], d, bins=bins) for _ in range(100)]
    return {"divergence": haar_divergence(f, d, bins=bins), "spread": float(np.std(boot)), "floor": float(np.mean(floor)), "floor_spread": float(np.std(floor)), "mean_square_overlap": float(np.mean(f ** 2)),
            "random_mean_square_overlap": 2 / (d * (d + 1)), "no_circuit": (d - 1) * math.log(bins), "pairs": pairs, "bins": bins, "shots": None if shots is None else shots * pairs, "seed": seed}


def meyer_wallach(states) -> np.ndarray:
    """Entanglement of each state (one per row) from 0 for products to 1, for example for GHZ states: 2 (1 - mean purity of single qubits)."""
    s = np.atleast_2d(np.asarray(states, dtype=complex))
    n = s.shape[1].bit_length() - 1
    if s.ndim != 2 or s.shape[1] != 1 << n or n < 1 or not np.allclose((np.abs(s) ** 2).sum(1), 1, atol=1e-6):
        raise ValidationError("need normalised states of whole qubits, one per row")
    total = np.zeros(len(s))
    for q in range(n):
        t = s.reshape(len(s), -1, 2, 1 << q)
        r = np.einsum("abic,abjc->aij", t, t.conj())
        total += (np.abs(r) ** 2).sum((1, 2))
    return 2 * (1 - total / n)


def _measured_entanglement(states, shots, rng) -> np.ndarray:
    """The same from ``shots`` runs for each of X, Y and Z on all qubits at once; no bias from the squares of noisy means."""
    n = states.shape[1].bit_length() - 1
    index = np.arange(1 << n)
    z = np.array([1.0 - 2 * (index >> q & 1) for q in range(n)])
    turn = {"X": np.array([[1, 1], [1, -1]]) / math.sqrt(2), "Y": np.array([[1, -1j], [1, 1j]]) / math.sqrt(2), "Z": None}
    squares = np.zeros((len(states), n))
    for u in turn.values():
        s = states
        if u is not None:
            for q in range(n):
                s = np.einsum("ij,abjc->abic", u, s.reshape(len(s), -1, 2, 1 << q)).reshape(len(s), -1)
        p = np.abs(s) ** 2
        for k in range(len(s)):
            m = rng.multinomial(shots, p[k] / p[k].sum()) @ z.T / shots
            squares[k] += (shots * m ** 2 - 1) / (shots - 1)
    return 2 * (1 - (1 + squares).mean(1) / 2)


def entangling(model: Model, *, draws: int = 500, row=None, shots: int | None = None, seed: int = 0) -> dict[str, Any]:
    """Mean entanglement (Meyer-Wallach) over random weights, next to the mean of random states of the same size."""
    _pairs(draws, shots, 100_000)
    if shots == 1:
        raise ValidationError("one shot says nothing about a square; use 2 or more")
    rng, d = np.random.default_rng(seed), 1 << model.n_qubits
    s = _random_states(model, draws, rng, row)
    q = meyer_wallach(s) if shots is None else _measured_entanglement(s, shots, rng)
    return {"mean": float(q.mean()), "standard_error": float(q.std(ddof=1) / math.sqrt(draws)), "spread_over_weights": float(q.std(ddof=1)), "random_states": (d - 2) / (d + 1), "draws": draws, "shots": None if shots is None else 3 * shots * draws, "seed": seed}


# ------------------------------------------------------------------ will it train?
def diagnose(make, widths: Sequence[int], *, draws: int = 200, seed: int = 0, start=None, shots: int = 1000) -> dict[str, Any]:
    """Look for slopes that vanish with the number of qubits (barren plateaus). ``make(width)`` builds the circuit.

    The verdict is "plateau" only if the interval of the exponent is below -0.5, "trainable" only if it is above; otherwise "unclear".
    ``steps_lost_in_noise`` lists the widths at which a typical slope is smaller than the noise of a derivative from ``shots`` runs.
    """
    from .train_a28 import gradient_spread
    r = gradient_spread(make, widths, draws=draws, seed=seed, start=start)
    x = np.array([v["qubits"] for v in r["rows"]], dtype=float)
    if len(set(x)) < 2:
        raise ValidationError("the widths must differ")
    dead = [int(v["qubits"]) for v in r["rows"] if v["variance"] < 1e-20]
    rng, slopes = np.random.default_rng(seed), []
    if not dead:
        # Uncertainty of a variance on a logarithmic scale, from its interval.
        width = np.array([(math.log2(v["interval"][1]) - math.log2(max(v["interval"][0], 1e-300))) / 3.92 for v in r["rows"]])
        y = np.log2([v["variance"] for v in r["rows"]])
        slopes = [float(np.polyfit(x, y + rng.normal(size=len(x)) * width, 1)[0]) for _ in range(500)]
    low, high = (float(v) for v in np.percentile(slopes, [2.5, 97.5])) if slopes else (math.nan, math.nan)
    verdict = "no slope at all" if len(dead) == len(x) else "unclear" if dead else "plateau" if high < -0.5 else "trainable" if low > -0.5 else "unclear"
    noise = 1 / math.sqrt(2 * shots)
    advice = {"plateau": "use fewer layers, read single qubits, start near zero, or grow the circuit (design_a37.grow, train_a28.layerwise_study)", "trainable": "slopes stay large enough at these widths; nothing is said about larger ones",
              "unclear": "use more draws or more widths", "no slope at all": "the first weight does not reach the output; check the readout"}[verdict]
    return {**r, "exponent": r["halving"], "exponent_interval": [low, high], "verdict": verdict, "advice": advice, "steps_lost_in_noise": [int(v["qubits"]) for v in r["rows"] if math.sqrt(v["variance"]) < noise], "shots": shots, "without_slope": dead}


# ------------------------------------------------------------------ do these numbers predict anything?
def _ranks(v):
    from scipy.stats import rankdata
    return rankdata(v)


def quality_study(models: Sequence[Model], x, y, *, seeds: Sequence[int] = (0, 1, 2), steps: int = 80, rate: float = 0.1, pairs: int = 1000, shots: int | None = None, test_fraction: float = 0.4) -> dict[str, Any]:
    """Expressibility and entanglement of each circuit next to its error on held-out rows after training, and classical methods on the same rows.

    ``y`` runs from -1 to 1. ``rank_correlation`` says how well each number orders the circuits by error; a few circuits prove little.
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.ndim != 2 or len(x) != len(y) or len(x) < 10 or len(models) < 2 or not seeds or not 0.1 <= test_fraction <= 0.9:
        raise ValidationError("need two or more circuits, ten or more rows, and seeds")
    if len(models) > 50 or len(x) > 2000:
        raise ResourceLimitExceeded("at most 50 circuits and 2000 rows")
    rows = []
    parts = {}
    for s in seeds:
        order = np.random.default_rng(s).permutation(len(x))
        cut = round(len(x) * test_fraction)
        parts[s] = order[cut:], order[:cut]
    for m in models:
        runs = []
        for s, (a, b) in parts.items():
            f = fit(m, x[a], y[a], steps=steps, rate=rate, seed=s)
            runs.append((float(np.mean((m.predict(x[a], f["weights"]) - y[a]) ** 2)), float(np.mean((m.predict(x[b], f["weights"]) - y[b]) ** 2)), f["hardware_circuits"], f["seconds"]))
        e, q = expressibility(m, pairs=pairs, shots=shots), entangling(m, draws=min(pairs, 500), shots=shots)
        r = np.array(runs)
        rows.append({"model": m.name, "weights": m.n_weights, "gates": len(m.turns), "two_qubit_gates": sum(len(t.qubits) == 2 for t in m.turns), "divergence": e["divergence"], "floor": e["floor"], "entanglement": q["mean"],
                     "training_error": float(r[:, 0].mean()), "test_error": float(r[:, 1].mean()), "test_spread": float(r[:, 1].std()), "hardware_circuits": int(r[:, 2].sum()), "training_seconds": float(r[:, 3].sum()), "shots": (e["shots"] or 0) + (q["shots"] or 0)})
    classical = {k: float(np.mean([np.mean((np.asarray(f(x[a], y[a], x[b])) - y[b]) ** 2) for a, b in parts.values()])) for k, f in BASELINES.items()}

    def correlation(key):
        u, v = _ranks([r[key] for r in rows]), _ranks([r["test_error"] for r in rows])
        return float(np.corrcoef(u, v)[0, 1]) if u.std() and v.std() else math.nan
    best = min(rows, key=lambda r: r["test_error"])
    return {"rows": rows, "classical": classical, "rank_correlation": {k: correlation(k) for k in ("divergence", "entanglement", "weights")}, "best": best["model"], "classical_better": min(classical.values()) < best["test_error"],
            "seeds": list(seeds), "steps": steps, "scope": "simulation on this data set; not evidence of a quantum advantage"}


def describe(result: Mapping[str, Any]) -> str:
    """The rows of ``quality_study`` as a text table."""
    head = ("model", "weights", "divergence", "entanglement", "test_error")
    lines = [" | ".join(head)] + [" | ".join(str(r[h]) if isinstance(r[h], (str, int)) else f"{r[h]:.4f}" for h in head) for r in result["rows"]]
    return "\n".join(lines + [f"{k} | | | | {v:.4f}" for k, v in result["classical"].items()])
