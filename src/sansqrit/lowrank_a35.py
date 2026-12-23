"""Matrices and tensors as sums and chains of small pieces, each with a limit for its error.

    h = HMatrix.of(entry, points, tolerance=1e-8)      # smooth kernels: far blocks have low rank
    s = HSS.of(matrix, tolerance=1e-10); s.solve(b)    # solved in the compressed form
    t = cross_train(function, (2,) * 30)               # a tensor of 2^30 numbers, never written out

``error_bound`` is an upper limit of the Frobenius norm of the difference, apart from rounding. Where only some entries were compared the field
is called ``sampled_error``; it is evidence and no limit. Sizes are counted in ``bytes``. None of these forms helps for a matrix without structure.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .errors import ResourceLimitExceeded, ValidationError


def _svd(a: np.ndarray, cut: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """The largest singular values so that the rest has at most the norm ``cut``. Returns also the norm that was left out."""
    u, s, v = np.linalg.svd(a, full_matrices=False)
    tail = np.sqrt(np.cumsum((s**2)[::-1]))[::-1]
    keep = int(np.sum(tail > cut))
    return u[:, :keep], s[:keep], v[:keep], float(tail[keep]) if keep < len(s) else 0.0


def _finite(a: Any, dims: int | None = None) -> np.ndarray:
    a = np.asarray(a)
    a = a.astype(complex if np.iscomplexobj(a) else float)
    if (dims is not None and a.ndim != dims) or not a.size or not np.isfinite(a).all():
        raise ValidationError("a non-empty array of finite numbers is needed")
    return a


# ------------------------------------------------------------------ crosses
def cross(entry: Callable[[np.ndarray, np.ndarray], np.ndarray], rows: int, columns: int, *, tolerance: float = 1e-10, max_rank: int = 200) -> tuple[np.ndarray, np.ndarray]:
    """Low rank from a few rows and columns: ``u @ v`` is close to the matrix ``entry(i, j)`` (adaptive cross approximation with partial pivots).

    Reads about (rows + columns) times the rank numbers. The stopping rule looks only at those, so it can be fooled; ``HMatrix`` checks the result."""
    u, v, used, norm2, i = [], [], set(), 0.0, 0
    every_row, every_column = np.arange(rows), np.arange(columns)
    calm = 0
    for _ in range(min(rows, columns, max_rank)):
        used.add(i)
        r = np.asarray(entry(np.full(columns, i), every_column)) - (sum(a[i] * b for a, b in zip(u, v)) if u else 0)
        j = int(np.argmax(abs(r)))
        if abs(r[j]) > 0:
            c = (np.asarray(entry(every_row, np.full(rows, j))) - (sum(b[j] * a for a, b in zip(u, v)) if u else 0)) / r[j]
            norm2 += 2 * sum(abs(np.vdot(a, c) * np.vdot(b, r)) for a, b in zip(u, v)) + np.linalg.norm(c) ** 2 * np.linalg.norm(r) ** 2
            u.append(c)
            v.append(r)
            small = np.linalg.norm(c) * np.linalg.norm(r) <= tolerance * math.sqrt(norm2)
        else:
            c, small = np.zeros(rows), True
        calm = calm + 1 if small else 0
        if calm >= 2 or len(used) == rows:
            break
        size = abs(c)
        size[list(used)] = -1
        i = int(np.argmax(size))
        if size[i] <= 0:
            i = next(k for k in range(rows) if k not in used)
    if not u:
        return np.zeros((rows, 0)), np.zeros((0, columns))
    return np.array(u).T, np.array(v)


# ------------------------------------------------------------------ hierarchical matrices
@dataclass
class HMatrix:
    """A kernel matrix in blocks: far groups of points as low rank, near ones in full."""

    n: int
    order: np.ndarray
    blocks: list[tuple[int, int, int, int, Any]]  # row start, row end, column start, column end, matrix or pair (u, v)
    error_bound: float | None
    sampled_error: float

    @classmethod
    def of(cls, entry: Callable[[np.ndarray, np.ndarray], np.ndarray], points: Any, *, tolerance: float = 1e-8, leaf: int = 32, separation: float = 1.0, certify: bool | None = None, max_rank: int = 100) -> "HMatrix":
        """``entry(i, j)`` gives matrix entries for arrays of indices; ``points`` are the places that belong to the indices.

        With ``certify`` (standard up to 4096 points) every entry is read once and ``error_bound`` is a real limit. ``tolerance`` is relative to each block."""
        x = _finite(points)
        x = x.reshape(len(x), -1)
        n = len(x)
        certify = n <= 4096 if certify is None else certify
        if not 0 < tolerance < 1 or leaf < 2 or not separation > 0:
            raise ValidationError("a tolerance between 0 and 1, leaves of at least 2 and a positive separation are needed")
        order = np.arange(n)
        tree: dict[tuple[int, int], int | None] = {}

        def split(a, b):
            if b - a <= leaf:
                tree[a, b] = None
                return
            p = x[order[a:b]]
            axis = int(np.argmax(p.max(0) - p.min(0)))
            order[a:b] = order[a:b][np.argsort(p[:, axis], kind="stable")]
            tree[a, b] = (a + b) // 2
            split(a, (a + b) // 2)
            split((a + b) // 2, b)
        split(0, n)
        box = {k: (x[order[k[0]:k[1]]].min(0), x[order[k[0]:k[1]]].max(0)) for k in tree}
        blocks, lost, rng, worst = [], 0.0, np.random.default_rng(0), 0.0

        def visit(r, c):
            nonlocal lost, worst
            (lo, hi), (lo2, hi2) = box[r], box[c]
            gap = np.linalg.norm(np.maximum(0, np.maximum(lo - hi2, lo2 - hi)))
            i, j = order[r[0]:r[1]], order[c[0]:c[1]]
            if gap > 0 and min(np.linalg.norm(hi - lo), np.linalg.norm(hi2 - lo2)) <= separation * gap:
                u, v = cross(lambda a, b: entry(i[a], j[b]), len(i), len(j), tolerance=tolerance, max_rank=max_rank)
                if u.shape[1] * (len(i) + len(j)) < len(i) * len(j):
                    if u.shape[1]:
                        q, m = np.linalg.qr(u)
                        a, s, w, _ = _svd(m @ v, tolerance * np.linalg.norm(m @ v))
                        u, v = q @ (a * s), w
                    if certify:
                        full = np.asarray(entry(np.repeat(i, len(j)), np.tile(j, len(i)))).reshape(len(i), len(j))
                        miss = np.linalg.norm(full - u @ v)
                        if miss > 100 * tolerance * np.linalg.norm(full):  # the cross was fooled
                            a, s, w, miss = _svd(full, tolerance * np.linalg.norm(full))
                            u, v = a * s, w
                        lost += float(miss) ** 2
                    else:
                        a, b = rng.integers(len(i), size=20), rng.integers(len(j), size=20)
                        worst = max(worst, float(abs(entry(i[a], j[b]) - np.einsum("kr,rk->k", u[a], v[:, b])).max()))
                    blocks.append((*r, *c, (u, v)))
                    return
            mr, mc = tree[r], tree[c]
            if mr is None or mc is None:
                blocks.append((*r, *c, np.asarray(entry(np.repeat(i, len(j)), np.tile(j, len(i)))).reshape(len(i), len(j))))
                return
            for a in ((r[0], mr), (mr, r[1])):
                for b in ((c[0], mc), (mc, c[1])):
                    visit(a, b)
        visit((0, n), (0, n))
        return cls(n, order, blocks, math.sqrt(lost) if certify else None, worst)

    @property
    def bytes(self) -> int:
        return self.order.nbytes + sum(m.nbytes if isinstance(m, np.ndarray) else m[0].nbytes + m[1].nbytes for *_, m in self.blocks) + 40 * len(self.blocks)

    def __matmul__(self, x: Any) -> np.ndarray:
        x = np.asarray(x)
        if x.shape[0] != self.n:
            raise ValidationError("the vector has the wrong length")
        y, out = x[self.order], None
        for a, b, c, d, m in self.blocks:
            part = m @ y[c:d] if isinstance(m, np.ndarray) else m[0] @ (m[1] @ y[c:d])
            if out is None:
                out = np.zeros(x.shape, np.result_type(part, x))
            elif np.iscomplexobj(part) and not np.iscomplexobj(out):
                out = out.astype(complex)
            out[a:b] += part
        back = np.empty_like(out)
        back[self.order] = out
        return back

    def dense(self) -> np.ndarray:
        if self.n > 8192:
            raise ResourceLimitExceeded("too large to write out")
        return self @ np.eye(self.n)


# ------------------------------------------------------------------ nested bases
class HSS:
    """A square matrix whose off-diagonal blocks have low rank, with bases that are built from the bases of their halves.

    Products and solutions cost about n times the square of the rank. Building reads the whole matrix."""

    def __init__(self, n: int, nodes: dict[tuple[int, int], dict[str, Any]], levels: list[list[tuple[int, int]]], error_bound: float):
        self.n, self._nodes, self._levels, self.error_bound = n, nodes, levels, error_bound
        self._solver: dict | None = None

    @classmethod
    def of(cls, matrix: Any, *, tolerance: float = 1e-10, leaf: int = 32) -> "HSS":
        a = _finite(matrix, 2)
        n = len(a)
        if a.shape != (n, n) or not 0 <= tolerance < 1 or leaf < 2:
            raise ValidationError("a square matrix, a tolerance from 0 and leaves of at least 2 are needed")
        levels = [[(0, n)]]
        while max(e - s for s, e in levels[-1]) > leaf:
            levels.append([p for s, e in levels[-1] for p in ((s, (s + e) // 2), ((s + e) // 2, e))])
        cut = tolerance * np.linalg.norm(a) / max(1, 4 * len(levels) * math.sqrt(len(levels[-1])))
        nodes: dict[tuple[int, int], dict[str, Any]] = {}
        # rows[k]: what the block row of a node looks like in its own basis, over all columns outside the node
        rows, columns, bound = {}, {}, 0.0
        for depth in range(len(levels) - 1, 0, -1):
            lost_r = lost_c = 0.0
            for s, e in levels[depth]:
                node = nodes.setdefault((s, e), {})
                if depth == len(levels) - 1:
                    node["d"] = a[s:e, s:e]
                    r, c = a[s:e].copy(), a[:, s:e].conj().T.copy()
                else:
                    m = (s + e) // 2
                    r, c = np.vstack([rows[s, m], rows[m, e]]), np.vstack([columns[s, m], columns[m, e]])
                    node["b12"] = rows[s, m][:, m:e] @ nodes[m, e]["wide_v"]
                    node["b21"] = rows[m, e][:, s:m] @ nodes[s, m]["wide_v"]
                r[:, s:e] = 0
                c[:, s:e] = 0
                u, _, _, x = _svd(r, cut)
                v, _, _, y = _svd(c, cut)
                node["u"], node["v"], lost_r, lost_c = u, v, lost_r + x * x, lost_c + y * y
                rows[s, e], columns[s, e] = u.conj().T @ r, v.conj().T @ c
                if depth == len(levels) - 1:
                    node["wide_v"] = v
                else:
                    m, k = (s + e) // 2, nodes[s, (s + e) // 2]["v"].shape[1]
                    node["wide_v"] = np.vstack([nodes[s, m]["wide_v"] @ v[:k], nodes[m, e]["wide_v"] @ v[k:]])
            bound += math.sqrt(lost_r) + math.sqrt(lost_c)
        if len(levels) == 1:
            nodes[0, n] = {"d": a}
        else:
            m = n // 2
            nodes[0, n] = {"b12": rows[0, m][:, m:] @ nodes[m, n]["wide_v"], "b21": rows[m, n][:, :m] @ nodes[0, m]["wide_v"]}
        for node in nodes.values():
            node.pop("wide_v", None)
        return cls(n, nodes, levels, bound)

    @property
    def bytes(self) -> int:
        return sum(m.nbytes for node in self._nodes.values() for m in node.values())

    @property
    def rank(self) -> int:
        """The largest rank of a basis."""
        return max((node["u"].shape[1] for node in self._nodes.values() if "u" in node), default=0)

    def __matmul__(self, x: Any) -> np.ndarray:
        x = np.asarray(x)
        if x.shape[0] != self.n:
            raise ValidationError("the vector has the wrong length")
        flat = x.reshape(self.n, -1)
        up, down, out = {}, {}, [None] * len(self._levels[-1])
        for depth in range(len(self._levels) - 1, 0, -1):
            for s, e in self._levels[depth]:
                m = (s + e) // 2
                part = flat[s:e] if depth == len(self._levels) - 1 else np.vstack([up[s, m], up[m, e]])
                up[s, e] = self._nodes[s, e]["v"].conj().T @ part
        for depth in range(len(self._levels) - 1):
            for s, e in self._levels[depth]:
                m, node = (s + e) // 2, self._nodes[s, e]
                one, two = node["b12"] @ up[m, e], node["b21"] @ up[s, m]
                if (s, e) in down:
                    f, k = node["u"] @ down[s, e], len(one)
                    one, two = one + f[:k], two + f[k:]
                down[s, m], down[m, e] = one, two
        for k, (s, e) in enumerate(self._levels[-1]):
            out[k] = self._nodes[s, e]["d"] @ flat[s:e]
            if (s, e) in down:
                out[k] = out[k] + self._nodes[s, e]["u"] @ down[s, e]
        return np.vstack(out).reshape(x.shape)

    def _factor(self) -> dict:
        """Eliminate the leaves level by level: what is left is a matrix of the size of the ranks."""
        f, small = {}, {}
        for depth in range(len(self._levels) - 1, -1, -1):
            for s, e in self._levels[depth]:
                node, m = self._nodes[s, e], (s + e) // 2
                if "d" in node:
                    d = node["d"]
                else:
                    d = np.block([[small[s, m], node["b12"]], [node["b21"], small[m, e]]])
                try:
                    if depth == 0:
                        f[s, e] = (np.linalg.inv(d),)
                        continue
                    di = np.linalg.inv(d)
                    left, right = di @ node["u"], node["v"].conj().T @ di
                    small[s, e] = np.linalg.inv(node["v"].conj().T @ left)
                except np.linalg.LinAlgError:
                    raise ValidationError("a block of the elimination is singular; this matrix needs another solver") from None
                f[s, e] = (di - left @ small[s, e] @ right, left @ small[s, e], small[s, e] @ right)
        return f

    def solve(self, b: Any) -> np.ndarray:
        """x with (this form) x = b, without writing the matrix out. Rank-deficient bases or singular diagonal blocks are refused; check the residual for badly conditioned matrices."""
        b = np.asarray(b)
        if b.shape[0] != self.n:
            raise ValidationError("the right side has the wrong length")
        self._solver = f = self._solver or self._factor()
        flat, part = b.reshape(self.n, -1), {}
        for depth in range(len(self._levels) - 1, 0, -1):
            for s, e in self._levels[depth]:
                m = (s + e) // 2
                part[s, e] = (flat[s:e] if depth == len(self._levels) - 1 else np.vstack([part[s, m][1], part[m, e][1]]),)
                part[s, e] += (f[s, e][2] @ part[s, e][0],)
        n = self.n
        top = flat if len(self._levels) == 1 else np.vstack([part[0, n // 2][1], part[n // 2, n][1]])
        x = {(0, n): f[0, n][0] @ top}
        for depth in range(1, len(self._levels)):
            for s, e in self._levels[depth - 1]:
                m = (s + e) // 2
                k = f[s, m][1].shape[1]
                for child, z in (((s, m), x[s, e][:k]), ((m, e), x[s, e][k:])):
                    x[child] = f[child][0] @ part[child][0] + f[child][1] @ z
        return np.vstack([x[p] for p in self._levels[-1]]).reshape(b.shape)


# ------------------------------------------------------------------ operators on two groups of qubits
@dataclass
class SplitOperator:
    """An operator on n qubits as a sum of products L ⊗ R, L on the higher qubits."""

    left: np.ndarray  # rank, d1, d1
    right: np.ndarray
    error_bound: float
    norm: float

    @property
    def rank(self) -> int:
        return len(self.left)

    @property
    def bytes(self) -> int:
        return self.left.nbytes + self.right.nbytes

    def __matmul__(self, x: Any) -> np.ndarray:
        x = np.asarray(x)
        a, b = self.left.shape[1], self.right.shape[1]
        y = x.reshape(a, b, -1)
        return sum(np.einsum("ij,jkc->ikc", u, np.einsum("kl,jlc->jkc", v, y, optimize=True), optimize=True) for u, v in zip(self.left, self.right)).reshape(x.shape)

    def dense(self) -> np.ndarray:
        return np.einsum("rij,rkl->ikjl", self.left, self.right).reshape(self.left.shape[1] * self.right.shape[1], -1)


def split_operator(matrix: Any, right_qubits: int, *, tolerance: float = 1e-12, max_rank: int | None = None) -> SplitOperator:
    """The best sum of products for a cut above ``right_qubits`` qubits (operator Schmidt decomposition). No other sum with as few terms has a smaller error."""
    a = _finite(matrix, 2)
    d2 = 1 << right_qubits
    d1 = len(a) // d2
    if a.shape != (d1 * d2, d1 * d2) or d1 < 1 or (max_rank is not None and max_rank < 1):
        raise ValidationError("a square matrix for whole qubits on both sides is needed")
    m = a.reshape(d1, d2, d1, d2).transpose(0, 2, 1, 3).reshape(d1 * d1, d2 * d2)
    norm = float(np.linalg.norm(m))
    u, s, v, lost = _svd(m, tolerance * norm)
    if max_rank is not None and len(s) > max_rank:
        lost = math.hypot(lost, float(np.linalg.norm(s[max_rank:])))
        u, s, v = u[:, :max_rank], s[:max_rank], v[:max_rank]
    return SplitOperator((u * s).T.reshape(-1, d1, d1), v.reshape(-1, d2, d2), lost, norm)


# ------------------------------------------------------------------ tensors
@dataclass
class Tucker:
    """A small core and one matrix per direction."""

    core: np.ndarray
    factors: list[np.ndarray]
    error_bound: float

    @property
    def bytes(self) -> int:
        return self.core.nbytes + sum(f.nbytes for f in self.factors)

    def dense(self) -> np.ndarray:
        t = self.core
        for k, f in enumerate(self.factors):
            t = np.moveaxis(np.tensordot(f, t, axes=(1, k)), 0, k)
        return t

    def contract(self, vectors: Sequence[Any]) -> Any:
        """The sum of all entries times one vector per direction, without writing the tensor out."""
        t = self.core
        for f, v in zip(self.factors, vectors):
            t = np.tensordot(np.asarray(v) @ f, t, axes=(0, 0))
        return t[()]


def tucker_fit(tensor: Any, *, tolerance: float = 1e-10, ranks: Sequence[int] | None = None, sweeps: int = 5) -> Tucker:
    """Tucker form with a relative error of at most ``tolerance``, or with given ranks. A few sweeps (HOOI) then improve the matrices. The error is measured, not estimated."""
    t = _finite(tensor)
    d, norm = t.ndim, np.linalg.norm(t)
    if d < 2 or not 0 <= tolerance < 1 or (ranks is not None and (len(ranks) != d or min(ranks) < 1)):
        raise ValidationError("at least two directions, a tolerance from 0 and a rank for every direction are needed")
    flat = lambda a, k: np.moveaxis(a, k, 0).reshape(a.shape[k], -1)
    if ranks is None:
        f = [_svd(flat(t, k), tolerance * norm / math.sqrt(d))[0] for k in range(d)]
        f = [u if u.shape[1] else np.eye(t.shape[k])[:, :1] for k, u in enumerate(f)]
    else:
        f = [np.linalg.svd(flat(t, k), full_matrices=False)[0][:, :r] for k, r in enumerate(ranks)]

    def project(skip=None):
        a = t
        for k in range(d):
            if k != skip:
                a = np.moveaxis(np.tensordot(f[k].conj().T, a, axes=(1, k)), 0, k)
        return a
    for _ in range(sweeps if ranks is not None else 0):
        for k in range(d):
            f[k] = np.linalg.svd(flat(project(k), k), full_matrices=False)[0][:, :f[k].shape[1]]
    out = Tucker(project(), f, 0.0)
    out.error_bound = float(np.linalg.norm(t - out.dense()))
    return out


@dataclass
class ProductSum:
    """A tensor as a sum of products of vectors (canonical polyadic form)."""

    weights: np.ndarray
    factors: list[np.ndarray]
    error_bound: float
    starts: list[float]

    @property
    def bytes(self) -> int:
        return self.weights.nbytes + sum(f.nbytes for f in self.factors)

    def dense(self) -> np.ndarray:
        letters = "abcdefghijkl"[:len(self.factors)]
        return np.einsum("z," + ",".join(f"{c}z" for c in letters) + "->" + letters, self.weights, *self.factors, optimize=True)

    def contract(self, vectors: Sequence[Any]) -> Any:
        w = self.weights
        for f, v in zip(self.factors, vectors):
            w = w * (np.asarray(v) @ f)
        return w.sum()


def product_sum(tensor: Any, rank: int, *, starts: int = 6, steps: int = 500, seed: int = 0) -> ProductSum:
    """Fit a sum of ``rank`` products by alternating least squares from several starts. The error is measured on the whole tensor.

    There is no guarantee to find the best fit, and for some tensors no best fit exists (terms grow without limit and cancel). ``starts`` lists the relative error of each start."""
    t = _finite(tensor)
    d = t.ndim
    if not 3 <= d <= 12 or not 1 <= rank <= 200 or starts < 1:
        raise ValidationError("3 to 12 directions and a rank from 1 to 200 are needed")
    norm, best, errors, rng = float(np.linalg.norm(t)), None, [], np.random.default_rng(seed)
    letters = "abcdefghijkl"[:d]
    for k in range(starts):
        if k == 0:
            f = []
            for j in range(d):
                u = np.linalg.svd(np.moveaxis(t, j, 0).reshape(t.shape[j], -1), full_matrices=False)[0][:, :rank]
                f.append(np.hstack([u, rng.normal(size=(t.shape[j], rank - u.shape[1]))]).astype(t.dtype))
        else:
            f = [(rng.normal(size=(m, rank)) + (1j * rng.normal(size=(m, rank)) if np.iscomplexobj(t) else 0)) for m in t.shape]
        old = math.inf
        for _ in range(steps):
            for j in range(d):
                gram = np.prod([f[i].conj().T @ f[i] for i in range(d) if i != j], axis=0)
                rest = np.einsum(letters + "," + ",".join(f"{letters[i]}z" for i in range(d) if i != j) + f"->{letters[j]}z", t, *(f[i].conj() for i in range(d) if i != j), optimize=True)
                f[j] = np.linalg.lstsq(gram, rest.T, rcond=1e-14)[0].T
                size = np.linalg.norm(f[j], axis=0)
                size[size == 0] = 1
                if j < d - 1:
                    f[j] = f[j] / size
            inner = np.vdot(rest, f[d - 1]).real if norm else 0.0
            left = max(norm**2 - 2 * inner + float(np.sum((f[d - 1].conj().T @ f[d - 1]) * gram).real), 0.0)
            if old - left <= 1e-13 * norm**2:
                break
            old = left
        w = np.linalg.norm(f[-1], axis=0)
        p = ProductSum(w, [*f[:-1], f[-1] / np.where(w == 0, 1, w)], 0.0, errors)
        p.error_bound = float(np.linalg.norm(p.dense() - t))
        errors.append(p.error_bound / norm if norm else 0.0)
        if best is None or p.error_bound < best.error_bound:
            best = p
        if best.error_bound <= 1e-12 * norm:
            break
    return best


@dataclass
class TreeTensor:
    """Hierarchical Tucker form: matrices at the leaves of a binary tree over the directions, small tensors at its branches."""

    shape: tuple[int, ...]
    parts: dict[tuple[int, int], np.ndarray]  # leaf: n x r; branch: r_left x r_right x r
    error_bound: float

    @classmethod
    def of(cls, tensor: Any, *, tolerance: float = 1e-10) -> "TreeTensor":
        t = _finite(tensor)
        d, norm = t.ndim, float(np.linalg.norm(t))
        if d < 2 or not 0 <= tolerance < 1:
            raise ValidationError("at least two directions and a tolerance from 0 are needed")
        nodes, stack = [], [(0, d)]
        while stack:
            s, e = stack.pop()
            nodes.append((s, e))
            if e - s > 1:
                stack += [(s, (s + e) // 2), ((s + e) // 2, e)]
        cut, lost, basis, parts = tolerance * norm / math.sqrt(max(1, len(nodes) - 1)), 0.0, {}, {}
        for s, e in sorted(nodes, key=lambda p: p[1] - p[0]):
            size = math.prod(t.shape[s:e])
            if (s, e) == (0, d):
                u = t.reshape(-1, 1)
            else:
                u, _, _, x = _svd(np.moveaxis(t, range(s, e), range(e - s)).reshape(size, -1), cut)
                lost += x * x
                u = u if u.shape[1] else np.eye(size)[:, :1]
            basis[s, e] = u
            if e - s == 1:
                parts[s, e] = u if d > 1 else t
            else:
                m = (s + e) // 2
                a, b = basis[s, m], basis[m, e]
                parts[s, e] = np.einsum("ia,jb,ijc->abc", a.conj(), b.conj(), u.reshape(len(a), len(b), -1), optimize=True)
        return cls(t.shape, parts, math.sqrt(lost))

    @property
    def bytes(self) -> int:
        return sum(p.nbytes for p in self.parts.values())

    def _fold(self, leaf: Callable[[int, np.ndarray], np.ndarray]) -> np.ndarray:
        def go(s, e):
            if e - s == 1:
                return leaf(s, self.parts[s, e])
            m = (s + e) // 2
            a, b = go(s, m), go(m, e)
            return np.einsum("xa,xb,abc->xc", a, b, self.parts[s, e], optimize=True)
        return go(0, len(self.shape))[:, 0]

    def at(self, index: Any) -> np.ndarray:
        """Entries for rows of indices."""
        i = np.atleast_2d(index)
        return self._fold(lambda k, u: u[i[:, k]])

    def contract(self, vectors: Sequence[Any]) -> Any:
        return self._fold(lambda k, u: (np.asarray(vectors[k]) @ u)[None])[0]

    def dense(self) -> np.ndarray:
        if math.prod(self.shape) > 1 << 24:
            raise ResourceLimitExceeded("too large to write out")
        return self.at(np.stack(np.unravel_index(np.arange(math.prod(self.shape)), self.shape), axis=1)).reshape(self.shape)


# ------------------------------------------------------------------ trains from samples
@dataclass
class CrossTrain:
    """A chain of tensors (r, n, r') that was found from some entries of a function."""

    cores: list[np.ndarray]
    sampled_error: float
    calls: int
    converged: bool

    @property
    def bytes(self) -> int:
        return sum(c.nbytes for c in self.cores)

    @property
    def ranks(self) -> list[int]:
        return [c.shape[2] for c in self.cores[:-1]]

    def at(self, index: Any) -> np.ndarray:
        i = np.atleast_2d(index)
        v = self.cores[0][0, i[:, 0]]
        for k, c in enumerate(self.cores[1:], 1):
            v = np.einsum("xa,axb->xb", v, c[:, i[:, k]], optimize=True)
        return v[:, 0]

    def contract(self, vectors: Sequence[Any]) -> Any:
        v = np.ones(1)
        for c, w in zip(self.cores, vectors):
            v = v @ np.tensordot(c, np.asarray(w), axes=(1, 0))
        return v[0]

    def total(self) -> Any:
        """The sum of all entries."""
        return self.contract([np.ones(c.shape[1]) for c in self.cores])


def _pivots(q: np.ndarray, steps: int = 200) -> np.ndarray:
    """Rows of a tall matrix with orthonormal columns that make a large determinant (maxvol)."""
    from scipy.linalg import qr
    r = q.shape[1]
    rows = np.sort(qr(q.conj().T, pivoting=True, mode="r")[1][:r])
    b = np.linalg.solve(q[rows].T, q.T).T
    for _ in range(steps):
        i, j = np.unravel_index(np.argmax(abs(b)), b.shape)
        if abs(b[i, j]) <= 1.05:
            break
        b = b - np.outer(b[:, j], (b[i] - np.eye(r)[j]) / b[i, j])
        rows[j] = i
    return rows


def cross_train(function: Callable[[np.ndarray], np.ndarray], shape: Sequence[int], *, tolerance: float = 1e-10, max_rank: int = 64, sweeps: int = 12, checks: int = 2000, seed: int = 0) -> CrossTrain:
    """A tensor train from entries that the method chooses itself (TT-cross with growing ranks). ``function`` takes rows of indices and gives numbers.

    The full tensor is never written out. ``sampled_error`` is the largest difference at ``checks`` random entries relative to the largest of them. A narrow peak that no sample hits is not seen."""
    shape = [int(n) for n in shape]
    d = len(shape)
    if d < 2 or min(shape) < 1 or not 0 < tolerance < 1 or max_rank < 1:
        raise ValidationError("at least two directions, a tolerance between 0 and 1 and a rank from 1 are needed")
    rng, calls = np.random.default_rng(seed), 0

    def ask(index):
        nonlocal calls
        calls += len(index)
        v = np.asarray(function(index))
        if v.shape != (len(index),) or not np.isfinite(v).all():
            raise ValidationError("the function must give one finite number per row")
        return v
    random = lambda m, dims: np.stack([rng.integers(n, size=m) for n in dims], axis=1)
    test = random(checks, shape)
    truth = ask(test)
    scale = float(abs(truth).max()) or 1.0
    right = [None] * d + [np.zeros((1, 0), int)]
    for k in range(d - 1, 0, -1):
        right[k] = np.unique(random(2, shape[k:]), axis=0)
    left: list[Any] = [np.zeros((1, 0), int)] + [None] * d
    out, error, cores = None, math.inf, [None] * d

    def fibre(k):
        a, b, n = left[k], right[k + 1], shape[k]
        index = np.hstack([np.repeat(a, n * len(b), axis=0), np.tile(np.repeat(np.arange(n), len(b)), len(a))[:, None], np.tile(b, (len(a) * n, 1))])
        return ask(index).reshape(len(a), n, len(b))

    def basis(m, extra):
        u, s, _ = np.linalg.svd(m, full_matrices=False)
        r = max(1, int(np.sum(s > tolerance / 10 * s[0]))) if s[0] > 0 else 1
        return u[:, :min(r, max_rank)], extra
    for sweep in range(sweeps):
        for k in range(d - 1):  # left to right
            t = fibre(k)
            q, _ = basis(t.reshape(-1, t.shape[2]), 0)
            p = _pivots(q)
            cores[k] = np.linalg.solve(q[p].T, q.T).T.reshape(t.shape[0], shape[k], -1)
            left[k + 1] = np.hstack([left[k][p // shape[k]], (p % shape[k])[:, None]])
        cores[d - 1] = fibre(d - 1)
        got = CrossTrain([c.copy() for c in cores], 0.0, 0, False)
        now = float(abs(got.at(test) - truth).max()) / scale
        if now < error:
            out, error = got, now
        if error <= tolerance:
            break
        for k in range(d - 1, 0, -1):  # right to left, with a few random directions more
            t = fibre(k)
            q, _ = basis(t.reshape(t.shape[0], -1).T, 0)
            p = _pivots(q)
            pick = np.hstack([(p // right[k + 1].shape[0])[:, None], right[k + 1][p % right[k + 1].shape[0]]])
            worst = test[np.argsort(-abs(got.at(test) - truth))[:2], k:]
            right[k] = np.unique(np.vstack([pick, random(2, shape[k:]), worst]), axis=0)[:max(max_rank + 4, 4)]
    out.sampled_error, out.calls, out.converged = error, calls, error <= tolerance
    return out


def digits(values: np.ndarray, bits: int) -> np.ndarray:
    """Whole numbers as rows of bits, the highest first: the index of a train with 2^bits entries."""
    return (np.asarray(values)[..., None] >> np.arange(bits - 1, -1, -1)) & 1


def function_train(function: Callable[[np.ndarray], np.ndarray], start: float, end: float, bits: int, **options: Any) -> CrossTrain:
    """``function`` at 2^bits evenly spaced places from ``start`` (included) to ``end`` (not included), as a train of small tensors (quantized tensor train)."""
    if not 2 <= bits <= 50 or not end > start:
        raise ValidationError("2 to 50 bits and an interval are needed")
    step, power = (end - start) / 2.0**bits, 2.0 ** np.arange(bits - 1, -1, -1)
    return cross_train(lambda i: function(start + step * (i @ power)), (2,) * bits, **options)


__all__ = ["cross", "HMatrix", "HSS", "SplitOperator", "split_operator", "Tucker", "tucker_fit", "ProductSum", "product_sum", "TreeTensor", "CrossTrain", "cross_train", "digits", "function_train"]
