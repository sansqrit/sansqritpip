"""Sparse products: forecast the size first, choose a route for a stated reason, reuse the structure for new values.

    forecast(a, b)                      # exact number of multiplications, a safe upper bound of the result, bytes
    c, report = product(a, b)           # route "auto": monomial, dense, csr or plan
    plan = ProductPlan(a, b)            # once
    plan.values(a_values, b_values)     # for any number of new coefficients, also in batches

Positions may have up to 500 bits, because every route works on the rows and columns that really occur.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Mapping

import numpy as np

from .errors import ResourceLimitExceeded, ValidationError
from .matrix_engine import SparseMatrix
from .smx_a27 import _coo

ROUTES = ("monomial", "dense", "csr", "plan")


class _Compact:
    """Both factors with the rows, inner positions and columns that occur renumbered from 0."""

    def __init__(self, a: Any, b: Any):
        (self.left_shape, ar, ak, self.av), (self.right_shape, bk, bc, self.bv) = _coo(a), _coo(b)
        if self.left_shape[1] != self.right_shape[0]:
            raise ValidationError(f"a matrix with {self.left_shape[1]} columns cannot be multiplied by one with {self.right_shape[0]} rows")
        if not np.isfinite(self.av).all() or not np.isfinite(self.bv).all():
            raise ValidationError("infinite values and NaN are not multiplied")
        self.shape = (self.left_shape[0], self.right_shape[1])
        self.rows, self.ar = np.unique(ar, return_inverse=True)
        self.cols, self.bc = np.unique(bc, return_inverse=True)
        if ak.dtype != bk.dtype:
            ak, bk = ak.astype(object), bk.astype(object)
        inner, k = np.unique(np.concatenate((ak, bk)), return_inverse=True)
        self.ak, self.bk, self.inner = k[:len(ak)], k[len(ak):], len(inner)
        self.per_inner = np.bincount(self.bk, minlength=self.inner)  # entries of b for each inner position
        self.b_start = np.concatenate(([0], np.cumsum(self.per_inner)))  # b is sorted by its rows

    def expand(self, r: np.ndarray, c: np.ndarray, v: np.ndarray) -> SparseMatrix:
        keep = np.flatnonzero(v)
        if not np.isfinite(v).all():
            raise ValidationError("the product is too large for double precision")
        r, c, v = self.rows[r[keep]], self.cols[c[keep]], v[keep]
        return SparseMatrix(self.shape, tuple(zip(map(int, r), map(int, c), map(complex, v))))


@dataclass(frozen=True)
class Forecast:
    """``products`` is exact. ``max_entries`` is never below the number of entries of the result. Bytes are upper bounds of the
    arrays each route allocates; the Python objects of the result are counted in ``result_bytes``."""
    products: int
    max_entries: int
    left_entries: int
    right_entries: int
    route_bytes: Mapping[str, int]
    result_bytes: int
    monomial: bool

    @property
    def growth(self) -> float:
        return self.max_entries / max(self.left_entries + self.right_entries, 1)


def _forecast(m: _Compact) -> Forecast:
    per_entry = m.per_inner[m.ak] if len(m.ak) else np.zeros(0, np.int64)
    per_row = np.bincount(m.ar, weights=per_entry, minlength=len(m.rows)) if len(m.ak) else np.zeros(0)
    products = int(per_entry.sum())
    most = int(np.minimum(per_row, len(m.cols)).sum())
    nr, nk, nc = len(m.rows), m.inner, len(m.cols)
    size = {"dense": 16 * (nr * nk + nk * nc + nr * nc) + 16 * nr * nc + 32 * most,
            "csr": 64 * (len(m.av) + len(m.bv)) + 16 * (nr + nk + nc) + 48 * most,
            "plan": 96 * products + 64 * most}
    single = bool(len(m.ar) == nr)  # sorted by row, so each row that occurs has one entry
    if single:
        size["monomial"] = 80 * products
    return Forecast(products, most, len(m.av), len(m.bv), size, 200 * most, single)


def forecast(a: Any, b: Any) -> Forecast:
    """Size of a product without computing it, from the counts of entries alone."""
    return _forecast(_Compact(a, b))


class ProductPlan:
    """Which entries are multiplied and where each result goes. It depends on positions only, never on values.

    A result that happens to cancel keeps its place with the value 0, so other coefficients can make it nonzero again.
    """

    def __init__(self, a: Any, b: Any, *, max_products: int = 5_000_000):
        self._m = m = _Compact(a, b)
        f = _forecast(m)
        if f.products > max_products:
            raise ResourceLimitExceeded(f"the product needs {f.products} multiplications, more than {max_products}")
        count = m.per_inner[m.ak] if len(m.ak) else np.zeros(0, np.int64)
        x = np.repeat(np.arange(len(m.ak)), count)
        first = np.repeat(np.cumsum(count) - count, count)
        y = np.repeat(m.b_start[m.ak], count) + np.arange(len(x)) - first
        key = m.ar[x] * max(len(m.cols), 1) + m.bc[y]
        order = np.argsort(key, kind="stable")
        key = key[order]
        starts = np.flatnonzero(np.concatenate(([True], key[1:] != key[:-1]))) if len(key) else np.zeros(0, np.int64)
        self.left_slots, self.right_slots, self._starts = x[order], y[order], starts
        self._r, self._c = np.divmod(key[starts], max(len(m.cols), 1))
        self.shape, self.products = m.shape, len(x)
        self.left_entries, self.right_entries = len(m.av), len(m.bv)

    @property
    def bytes(self) -> int:
        return sum(a.nbytes for a in (self.left_slots, self.right_slots, self._starts, self._r, self._c))

    @property
    def positions(self) -> list[tuple[int, int]]:
        return list(zip(map(int, self._m.rows[self._r]), map(int, self._m.cols[self._c])))

    def values(self, left: Any, right: Any) -> np.ndarray:
        """Values at ``positions``. The last axis runs over the entries in order of row and column; others are batches."""
        a, b = np.asarray(left, dtype=complex), np.asarray(right, dtype=complex)
        if a.shape[-1:] != (self.left_entries,) or b.shape[-1:] != (self.right_entries,):
            raise ValidationError(f"{self.left_entries} and {self.right_entries} values are needed")
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValidationError("infinite values and NaN are not multiplied")
        products = a[..., self.left_slots] * b[..., self.right_slots]
        if not len(self._starts):
            return products
        return np.add.reduceat(products, self._starts, axis=-1)

    def with_left(self, left: Any) -> "FixedSide":
        """For many right sides with the same left values. Then one sparse matrix-vector product per set of values is enough."""
        return FixedSide(self, left, self.left_slots, self.right_slots, self.left_entries, self.right_entries)

    def with_right(self, right: Any) -> "FixedSide":
        return FixedSide(self, right, self.right_slots, self.left_slots, self.right_entries, self.left_entries)

    def matrix(self, left: Any, right: Any) -> SparseMatrix:
        return self._m.expand(self._r, self._c, self.values(left, right))

    def sources(self, row: int, column: int) -> list[tuple[int, int]]:
        """Slots of the left and right entries that are multiplied and added for one result."""
        for k, p in enumerate(self.positions):
            if p == (row, column):
                end = self._starts[k + 1] if k + 1 < len(self._starts) else self.products
                return [(int(x), int(y)) for x, y in zip(self.left_slots[self._starts[k]:end], self.right_slots[self._starts[k]:end])]
        return []


class FixedSide:
    """A plan in which the values of one factor are fixed. ``values`` returns the same numbers as ``ProductPlan.values``, up to rounding."""

    def __init__(self, plan: ProductPlan, fixed: Any, fixed_slots: np.ndarray, open_slots: np.ndarray, fixed_entries: int, open_entries: int):
        import scipy.sparse as sp
        v = np.asarray(fixed, dtype=complex)
        if v.shape != (fixed_entries,) or not np.isfinite(v).all():
            raise ValidationError(f"{fixed_entries} finite values are needed")
        self.plan, self.entries = plan, open_entries
        self._m = sp.csr_matrix((v[fixed_slots], open_slots, np.append(plan._starts, plan.products)), shape=(len(plan._starts), open_entries))

    @property
    def bytes(self) -> int:
        return self._m.data.nbytes + self._m.indices.nbytes + self._m.indptr.nbytes

    def values(self, other: Any) -> np.ndarray:
        b = np.asarray(other, dtype=complex)
        if b.shape[-1:] != (self.entries,) or not np.isfinite(b).all():
            raise ValidationError(f"{self.entries} finite values are needed")
        return self._m @ b if b.ndim == 1 else (self._m @ b.reshape(-1, self.entries).T).T.reshape(*b.shape[:-1], -1)


def _run(route: str, m: _Compact) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if route == "monomial":  # one entry per row of a: rows of b are scaled and moved, nothing is added
        count = m.per_inner[m.ak]
        x = np.repeat(np.arange(len(m.ak)), count)
        y = np.repeat(m.b_start[m.ak], count) + np.arange(len(x)) - np.repeat(np.cumsum(count) - count, count)
        return m.ar[x], m.bc[y], m.av[x] * m.bv[y]
    if route == "dense":
        a, b = np.zeros((len(m.rows), m.inner), complex), np.zeros((m.inner, len(m.cols)), complex)
        a[m.ar, m.ak], b[m.bk, m.bc] = m.av, m.bv
        c = a @ b
        r, k = np.nonzero(c)
        return r, k, c[r, k]
    import scipy.sparse as sp
    a = sp.csr_matrix((m.av, (m.ar, m.ak)), shape=(len(m.rows), m.inner))
    b = sp.csr_matrix((m.bv, (m.bk, m.bc)), shape=(m.inner, len(m.cols)))
    c = a @ b
    c.sort_indices()
    return np.repeat(np.arange(len(m.rows)), np.diff(c.indptr)), c.indices, c.data


# Seconds per unit of work on the machine of the published results; ``calibrate`` measures another one.
COSTS = {"monomial": (2e-5, 2.0e-8), "dense": (2e-5, 2.5e-10), "csr": (2.5e-4, 8.0e-9), "plan": (1e-4, 9.0e-8)}


def _work(route: str, m: _Compact, f: Forecast) -> float:
    if route == "dense":
        return len(m.rows) * m.inner * len(m.cols) + 16.0 * (len(m.rows) * m.inner + m.inner * len(m.cols) + len(m.rows) * len(m.cols))
    return f.products + (len(m.av) + len(m.bv) if route == "csr" else 0)


def product(a: Any, b: Any, *, route: str = "auto", max_bytes: int = 256 << 20, max_entries: int = 2_000_000, costs: Mapping[str, tuple[float, float]] | None = None) -> tuple[SparseMatrix, dict[str, Any]]:
    """The product and a report: route, reason, forecast and measured time, sizes, and the time spent on conversion.

    A route is used only if the upper bound of its memory is within ``max_bytes`` and the result within ``max_entries``. If none
    is, nothing is allocated and the error names the forecast. ``plan`` is chosen only by name: it pays off on the second use.
    """
    if route != "auto" and route not in ROUTES:
        raise ValidationError(f"routes are {ROUTES} or 'auto'")
    costs = costs or COSTS
    t0 = time.perf_counter()
    m = _Compact(a, b)
    f = _forecast(m)
    t1 = time.perf_counter()
    if f.max_entries > max_entries:
        raise ResourceLimitExceeded(f"the result may have {f.max_entries} entries, {f.growth:.1f} times as many as both factors together; allowed are {max_entries}")
    possible = {r: n for r, n in f.route_bytes.items() if n <= max_bytes}
    guess = {r: costs[r][0] + costs[r][1] * _work(r, m, f) for r in f.route_bytes}
    if route == "auto":
        choice = {r: guess[r] for r in possible if r != "plan"}
        if not choice:
            raise ResourceLimitExceeded(f"no route fits into {max_bytes} bytes; needed are {dict(f.route_bytes)}")
        chosen = min(choice, key=lambda r: (choice[r], r))
        others = ", ".join(f"{r} {guess[r]:.2g} s" for r in sorted(choice) if r != chosen)
        too_big = ", ".join(sorted(set(f.route_bytes) - set(possible) - {"plan"}))
        reason = f"least forecast time ({guess[chosen]:.2g} s" + (f"; {others}" if others else "") + ")" + (f"; too large: {too_big}" if too_big else "")
    else:
        if route not in f.route_bytes:
            raise ValidationError("the monomial route needs at most one entry in every row of the left matrix")
        if route not in possible:
            raise ResourceLimitExceeded(f"the route {route} may need {f.route_bytes[route]} bytes, more than {max_bytes}")
        chosen, reason = route, "requested"
    t2 = time.perf_counter()
    if chosen == "plan":
        p = ProductPlan(a, b, max_products=max(f.products, 1))
        r, c, v = p._r, p._c, p.values(m.av, m.bv)
    else:
        r, c, v = _run(chosen, m)
    t3 = time.perf_counter()
    out = m.expand(r, c, v)
    t4 = time.perf_counter()
    return out, {"route": chosen, "reason": reason, "products": f.products, "max_entries": f.max_entries, "entries": out.nnz, "cancelled": int(len(v) - np.count_nonzero(v)), "forecast_bytes": f.route_bytes[chosen],
                 "forecast_seconds": guess[chosen], "seconds": t3 - t2, "conversion_seconds": (t1 - t0) + (t4 - t3), "total_seconds": t4 - t0}


def calibrate(*, seed: int = 0, repeats: int = 3) -> dict[str, tuple[float, float]]:
    """Measure the two cost numbers of each route here, from a small and a large product. Takes about a second."""
    rng = np.random.default_rng(seed)

    def matrix(n: int, count: int, one_per_row: bool = False) -> SparseMatrix:
        rows = np.arange(n) if one_per_row else rng.integers(n, size=count)
        return SparseMatrix.from_entries((n, n), {(int(i), int(j)): complex(*rng.normal(size=2)) for i, j in zip(rows, rng.integers(n, size=len(rows)))})

    out = {}
    for route in ROUTES:
        points = []
        for n, count in ((20, 60), (400, 8000)):
            m = _Compact(matrix(n, count, route == "monomial"), matrix(n, count))
            f = _forecast(m)
            best = float("inf")
            for _ in range(repeats):
                t = time.perf_counter()
                if route == "plan":
                    p = ProductPlan.__new__(ProductPlan)
                    a = SparseMatrix.from_entries((n, n), {(int(i), int(j)): complex(v) for i, j, v in zip(m.ar, m.ak, m.av)})
                    b = SparseMatrix.from_entries((n, n), {(int(i), int(j)): complex(v) for i, j, v in zip(m.bk, m.bc, m.bv)})
                    t = time.perf_counter()
                    p.__init__(a, b)
                    p.values(m.av, m.bv)
                else:
                    _run(route, m)
                best = min(best, time.perf_counter() - t)
            points.append((_work(route, m, f), best))
        (w0, s0), (w1, s1) = points
        slope = max((s1 - s0) / (w1 - w0), 1e-12)
        out[route] = (max(s0 - slope * w0, 1e-7), slope)
    return out


def exact_product(a: Any, b: Any, *, max_products: int = 100_000) -> dict[tuple[int, int], tuple[Fraction, Fraction]]:
    """Real and imaginary part of every result as exact fractions. Doubles are fractions, so nothing is rounded; it is slow."""
    p = ProductPlan(a, b, max_products=max_products)
    left = [(Fraction(v.real), Fraction(v.imag)) for v in p._m.av.tolist()]
    right = [(Fraction(v.real), Fraction(v.imag)) for v in p._m.bv.tolist()]
    out = {}
    ends = [*p._starts[1:].tolist(), p.products]
    for place, start, end in zip(p.positions, p._starts.tolist(), ends):
        re = im = Fraction(0)
        for x, y in zip(p.left_slots[start:end].tolist(), p.right_slots[start:end].tolist()):
            (ar, ai), (br, bi) = left[x], right[y]
            re += ar * br - ai * bi
            im += ar * bi + ai * br
        out[place] = (re, im)
    return out


def product_error(a: Any, b: Any, result: SparseMatrix, *, max_products: int = 100_000) -> dict[str, float]:
    """Compare a result with exact fractions. ``bound_used`` relates the largest error to the usual rounding bound
    (number of terms + 2) x 2^-52 x the sum of absolute products; a correct product stays at or below 1."""
    exact = exact_product(a, b, max_products=max_products)
    p = ProductPlan(a, b, max_products=max_products)
    size = np.add.reduceat(np.abs(p._m.av[p.left_slots]) * np.abs(p._m.bv[p.right_slots]), p._starts) if p.products else np.zeros(0)
    terms = np.diff(np.concatenate((p._starts, [p.products])))
    got = {(i, j): v for i, j, v in result.entries}
    extra = set(got) - set(exact)
    if result.shape != p.shape or extra:
        raise ValidationError("the result has another shape or entries where nothing is added")
    worst = used = 0.0
    for k, (place, (re, im)) in enumerate(exact.items()):
        v = got.get(place, 0j)
        error = float(max(abs(Fraction(v.real) - re), abs(Fraction(v.imag) - im)))
        worst = max(worst, error)
        bound = (int(terms[k]) + 2) * 2.0 ** -52 * float(size[k])
        used = max(used, error / bound if bound else (0.0 if not error else float("inf")))
    return {"max_error": worst, "bound_used": used, "exact_zeros": sum(1 for x in exact.values() if x == (0, 0)), "entries": len(exact)}


__all__ = ["COSTS", "Forecast", "ProductPlan", "ROUTES", "calibrate", "exact_product", "forecast", "product", "product_error"]
