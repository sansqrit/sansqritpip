"""Quantum kernels that can be trained, repaired, approximated and kept: all fit into ``study_a28.kernel_ridge``.

A kernel is called as ``k(a, b)`` with two arrays of rows. Kernels with ``fit(x, y, seed)`` learn something from the training
rows first and return the kernel to use. Everything is simulated; ``shots`` gives the noise a real device would have.
"""
from __future__ import annotations

import hashlib
import math
import time
from collections import OrderedDict
from typing import Any, Callable, Sequence

import numpy as np

from .autodiff_a28 import Var, minimise, overlaps
from .errors import ResourceLimitExceeded, ValidationError
from .learn_a24 import Model, Turn


def feature_map(features: int, *, qubits: int | None = None, layers: int = 2) -> Model:
    """Rows enter as angles, in every layer, each with its own trained scale. All weights 1 is the untrained map."""
    qubits = features if qubits is None else qubits
    if not 1 <= features <= 40 or not 1 <= qubits <= 10 or not 1 <= layers <= 20:
        raise ValidationError("1 to 40 features, 1 to 10 qubits and 1 to 20 layers")
    turns, n = [], 0
    for layer in range(layers):
        for f in range(max(features, qubits)):
            turns.append(Turn(("Ry", "Rx")[(layer + f // qubits) % 2], (f % qubits,), scale=n, feature=f % features))
            n += 1
        turns += [Turn("CNOT", (q, q + 1)) for q in range(qubits - 1)]
    return Model(f"feature map with {layers} layers", qubits, n, features, tuple(turns), (0,))


def fingerprint(model: Model, w) -> str:
    return hashlib.sha256(repr((model.n_qubits, model.turns)).encode() + np.asarray(w, dtype="<f8").tobytes()).hexdigest()


class FidelityKernel:
    """|<state a|state b>|**2, exact or from ``shots`` runs per pair. The random numbers depend on the pair only, so the same pair always gives the same value."""

    def __init__(self, model: Model, weights=None, *, shots: int | None = None, seed: int = 0):
        self.model, self.weights = model, np.ones(model.n_weights) if weights is None else np.asarray(weights, dtype=float)
        if shots is not None and (type(shots) is not int or not 1 <= shots <= 10 ** 9):
            raise ValidationError("shots must be a positive integer")
        self.shots, self.seed, self.name = shots, seed, fingerprint(model, self.weights) + f"/{shots}/{seed}"

    def __call__(self, a, b=None) -> np.ndarray:
        a = np.atleast_2d(np.asarray(a, dtype=float))
        b = a if b is None else np.atleast_2d(np.asarray(b, dtype=float))
        if len(a) * len(b) > 25_000_000:
            raise ResourceLimitExceeded("more than 25 million pairs")
        s = self.model.states(a, self.weights)
        k = np.minimum(np.abs(s.conj() @ (s if b is a else self.model.states(b, self.weights)).T) ** 2, 1.0)
        return k if self.shots is None else self._measure(k, a, b)

    def _measure(self, k, a, b):
        da, db = _rows(a), _rows(b)
        out = np.empty_like(k)
        for i, p in enumerate(da):
            for j, q in enumerate(db):
                if p == q:
                    out[i, j] = 1.0  # known without a measurement
                else:
                    word = hashlib.sha256(f"{self.name}".encode() + min(p, q) + max(p, q)).digest()
                    # 12 digits, so that the two orders of a pair, whose exact values differ in the last bits, are drawn alike
                    out[i, j] = np.random.default_rng(int.from_bytes(word[:8], "little")).binomial(self.shots, round(k[i, j], 12)) / self.shots
        return out


def _rows(a) -> list[bytes]:
    return [r.tobytes() for r in np.ascontiguousarray(a, dtype="<f8") + 0.0]  # + 0.0 turns -0.0 into 0.0


class ProjectedKernel:
    """exp(-gamma * distance**2) of the expectations of X, Y and Z on every qubit."""

    def __init__(self, model: Model, weights=None, *, gamma: float = 1.0):
        if not gamma > 0:
            raise ValidationError("gamma must be positive")
        self.model, self.weights, self.gamma = model, np.ones(model.n_weights) if weights is None else np.asarray(weights, dtype=float), gamma

    def features(self, a) -> np.ndarray:
        s, n = self.model.states(a, self.weights), self.model.n_qubits
        index = np.arange(1 << n)
        out = []
        for q in range(n):
            sign = 1 - 2 * (index >> q & 1)
            c = np.einsum("ij,ij->i", s[:, sign > 0].conj(), s[:, index[sign > 0] ^ 1 << q])
            out += [2 * c.real, 2 * c.imag, np.abs(s) ** 2 @ sign]
        return np.array(out).T

    def __call__(self, a, b=None) -> np.ndarray:
        f = self.features(a)
        g = f if b is None or b is a else self.features(b)
        return np.exp(-self.gamma * np.maximum(0, (f ** 2).sum(1)[:, None] + (g ** 2).sum(1)[None] - 2 * f @ g.T))


# ------------------------------------------------------------------ training the map
def alignment(k: Var, y) -> Var:
    """Centred agreement of a kernel with the labels, from -1 to 1."""
    y = np.asarray(y, dtype=float)
    n = len(y)
    centre = np.eye(n) - 1 / n
    t = centre @ np.outer(y - y.mean(), y - y.mean()) @ centre
    if not np.abs(t).max() > 0:
        raise ValidationError("the labels are all equal")
    c = centre @ (k if isinstance(k, Var) else Var(k)) @ centre
    return (c * t).sum() / ((c * c).sum() ** 0.5 * float(np.linalg.norm(t)))


class TrainedKernel:
    """Fits the weights of the feature map to the labels of the training rows, then acts as a fidelity kernel."""

    def __init__(self, model: Model, *, steps: int = 60, rate: float = 0.05, shots: int | None = None, max_rows: int = 200):
        self.model, self.steps, self.rate, self.shots, self.max_rows = model, steps, rate, shots, max_rows

    def fit(self, x, y, seed: int = 0) -> FidelityKernel:
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        if len(x) > self.max_rows:  # the cost grows with the square of the rows
            pick = np.random.default_rng(seed).choice(len(x), self.max_rows, replace=False)
            x, y = x[pick], y[pick]
        start = np.ones(self.model.n_weights) + np.random.default_rng(seed).normal(0, 0.1, self.model.n_weights)
        [w], losses = minimise(lambda w: -alignment(overlaps(self.model, x, w), y), [start], steps=self.steps, rate=self.rate)
        k = FidelityKernel(self.model, w, shots=self.shots, seed=seed)
        k.alignment = [-v for v in losses]
        return k


# ------------------------------------------------------------------ repair
def repair(matrix, method: str = "clip") -> dict[str, Any]:
    """Make a measured kernel matrix positive semidefinite again.

    ``clip`` removes negative eigenvalues (the nearest such matrix), ``shift`` adds to the diagonal, ``nearest`` gives the nearest one
    with ones on the diagonal (Higham's alternating projections). Reports how far the matrix moved.
    """
    m = np.asarray(matrix, dtype=float)
    if m.ndim != 2 or m.shape[0] != m.shape[1] or not len(m) or len(m) > 4096 or not np.isfinite(m).all() or np.abs(m - m.T).max() > 1e-8:
        raise ValidationError("need a finite symmetric matrix of at most 4096 rows")
    m = (m + m.T) / 2
    e, v = np.linalg.eigh(m)
    steps = 1
    if method == "clip":
        out = (v * np.maximum(e, 0)) @ v.T
    elif method == "shift":
        out = m + max(0.0, -e[0]) * np.eye(len(m))
    elif method == "nearest":
        if np.abs(np.diag(m) - 1).max() > 1e-8:
            raise ValidationError("'nearest' needs ones on the diagonal")
        out, change = m, np.zeros_like(m)
        for steps in range(1, 2001):
            r = out - change
            a, b = np.linalg.eigh(r)
            p = (b * np.maximum(a, 0)) @ b.T
            change = p - r
            new = p.copy()
            np.fill_diagonal(new, 1.0)
            moved, out = np.abs(new - out).max(), new
            if moved < 1e-10:
                break
        low = np.linalg.eigvalsh(out)[0]
        if low < 0:  # what is left after rounding: mix with the identity
            out = (out - low * np.eye(len(m))) / (1 - low)
    else:
        raise ValidationError("method must be 'clip', 'shift' or 'nearest'")
    out = (out + out.T) / 2
    return {"matrix": out, "method": method, "smallest_before": float(e[0]), "smallest_after": float(np.linalg.eigvalsh(out)[0]), "negative": int((e < -1e-10).sum()), "moved": float(np.linalg.norm(out - m)), "steps": steps}


class RepairedKernel:
    """Repairs the training matrix. With ``clip`` new rows are projected on the same positive directions."""

    def __init__(self, kernel: Callable, method: str = "clip"):
        self.kernel, self.method = kernel, method

    def fit(self, x, y, seed: int = 0) -> Callable:
        base = self.kernel.fit(x, y, seed) if hasattr(self.kernel, "fit") else self.kernel
        m = base(x, x)
        r = repair(m, self.method)
        e, v = np.linalg.eigh((m + m.T) / 2)
        keep = v[:, e > 0] @ v[:, e > 0].T
        train = np.array(x)

        def k(a, b):
            if np.shape(b) != train.shape or not np.array_equal(b, train):
                raise ValidationError("the repair holds for the training rows it was made for")
            if a is b or np.array_equal(a, train):
                return r["matrix"]
            return base(a, b) @ keep if self.method == "clip" else base(a, b)
        k.report = {a: b for a, b in r.items() if a != "matrix"}
        return k


# ------------------------------------------------------------------ approximation with landmarks
class LandmarkKernel:
    """Nystrom approximation: only the pairs with ``landmarks`` training rows are measured. ``pivoted`` picks the rows that explain most."""

    def __init__(self, kernel: Callable, landmarks: int, *, method: str = "pivoted", cutoff: float = 1e-8):
        if type(landmarks) is not int or landmarks < 1 or method not in ("pivoted", "random"):
            raise ValidationError("a positive number of landmarks, 'pivoted' or 'random'")
        self.kernel, self.landmarks, self.method, self.cutoff = kernel, landmarks, method, cutoff

    def fit(self, x, y=None, seed: int = 0) -> "_Landmarks":
        x = np.asarray(x, dtype=float)
        base = self.kernel.fit(x, y, seed) if hasattr(self.kernel, "fit") else self.kernel
        n, m = len(x), min(self.landmarks, len(x))
        rng, pairs = np.random.default_rng(seed), 0
        if self.method == "random":
            pick = np.sort(rng.choice(n, m, replace=False))
            columns = base(x, x[pick])
            pairs = n * m
        else:  # randomly pivoted Cholesky; the diagonal of a fidelity kernel is known to be 1
            left, f, pick, columns = np.array([base(r[None], r[None])[0, 0] for r in x[:1]]).repeat(n), np.zeros((n, 0)), [], []
            for _ in range(m):
                left[pick] = 0
                if left.sum() <= 1e-10 * n:
                    break
                p = int(rng.choice(n, p=left / left.sum()))
                c = base(x, x[p:p + 1])[:, 0]
                pairs += n
                pick.append(p); columns.append(c)
                g = c - f @ f[p]
                f = np.column_stack([f, g / math.sqrt(max(g[p], 1e-300))])
                left = np.maximum(left - f[:, -1] ** 2, 0)
            pick, columns = np.array(pick), np.array(columns).T
        w = (columns[pick] + columns[pick].T) / 2
        e, v = np.linalg.eigh(w)
        good = e > self.cutoff * e[-1]
        return _Landmarks(base, x[pick], v[:, good] / np.sqrt(e[good]), pick, pairs)


class _Landmarks:
    def __init__(self, base, rows, factor, picked, pairs):
        self.base, self.rows, self.factor, self.picked, self.pairs = base, rows, factor, picked, pairs

    def features(self, a) -> np.ndarray:
        return self.base(a, self.rows) @ self.factor

    def __call__(self, a, b=None) -> np.ndarray:
        f = self.features(a)
        return f @ (f if b is None or b is a else self.features(b)).T


def landmark_study(kernel: Callable, x, counts: Sequence[int], *, seeds: Sequence[int] = (0, 1, 2)) -> list[dict[str, Any]]:
    """Error, pairs, numbers stored and time for each number of landmarks next to the full kernel and to the best matrix of the same rank."""
    x = np.asarray(x, dtype=float)
    start = time.perf_counter()
    full = kernel(x, x)
    seconds = time.perf_counter() - start
    e = np.sort(np.abs(np.linalg.eigvalsh(full)))[::-1]
    n, size, rows = len(x), float(np.linalg.norm(full)), []
    for m in counts:
        for method in ("pivoted", "random"):
            t = time.perf_counter()
            fits = [LandmarkKernel(kernel, m, method=method).fit(x, None, s) for s in seeds]
            f = [k.features(x) for k in fits]
            t = (time.perf_counter() - t) / len(seeds)
            rows.append({"landmarks": m, "method": method, "error": float(np.mean([np.linalg.norm(full - a @ a.T) / size for a in f])), "best_possible": float(np.sqrt((e[m:] ** 2).sum()) / size), "pairs": n * m, "full_pairs": n * (n - 1) // 2,
                         "stored": int(f[0].size + fits[0].factor.size), "full_stored": n * n, "seconds": t, "full_seconds": seconds})
    return rows


# ------------------------------------------------------------------ blocks that are kept
class KernelBlocks:
    """Keeps finished blocks of a kernel matrix. When rows are added, only the new blocks are calculated or measured.

    The name of a block holds the circuit, the weights, the shots, the seed and all numbers of its rows, so nothing old can be returned for
    something new. Least recently used blocks go first when ``max_bytes`` is reached.
    """

    def __init__(self, kernel: FidelityKernel, *, block: int = 32, max_bytes: int = 256 << 20):
        if not isinstance(kernel, FidelityKernel) or type(block) is not int or not 1 <= block <= 4096 or max_bytes < 0:
            raise ValidationError("need a fidelity kernel, a block of 1 to 4096 rows and a limit")
        self.kernel, self.block, self.max_bytes, self._kept, self.bytes = kernel, block, max_bytes, OrderedDict(), 0
        self.stats = {"pairs_calculated": 0, "pairs_reused": 0, "evicted": 0}

    def __call__(self, a, b=None) -> np.ndarray:
        a = np.atleast_2d(np.asarray(a, dtype=float))
        same = b is None or b is a
        b = a if same else np.atleast_2d(np.asarray(b, dtype=float))
        pa, pb = self._parts(a), self._parts(b)
        out = np.empty((len(a), len(b)))
        for i, (x, dx) in enumerate(pa):
            for j, (y, dy) in enumerate(pb):
                k = self._get(a[x], dx, b[y], dy)
                out[x, y] = k
        return out

    def _parts(self, a):
        return [(slice(k, min(k + self.block, len(a))), hashlib.sha256(b"".join(_rows(a[k:k + self.block]))).digest()) for k in range(0, len(a), self.block)]

    def _get(self, x, dx, y, dy):
        flip = dy < dx
        key = (dy, dx) if flip else (dx, dy)
        if key in self._kept:
            self._kept.move_to_end(key)
            k = self._kept[key]
            self.stats["pairs_reused"] += k.size
        else:
            k = self.kernel(y, x) if flip else self.kernel(x, x if dx == dy else y)
            k.setflags(write=False)
            self.stats["pairs_calculated"] += k.size
            if k.nbytes <= self.max_bytes:
                self._kept[key] = k
                self.bytes += k.nbytes
                while self.bytes > self.max_bytes:
                    _, old = self._kept.popitem(last=False)
                    self.bytes -= old.nbytes
                    self.stats["evicted"] += 1
        return k.T if flip else k


__all__ = ["feature_map", "fingerprint", "FidelityKernel", "ProjectedKernel", "alignment", "TrainedKernel", "repair", "RepairedKernel", "LandmarkKernel", "landmark_study", "KernelBlocks"]
