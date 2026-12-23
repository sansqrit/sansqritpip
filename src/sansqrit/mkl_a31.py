"""Sparse products through Intel MKL, which can keep the structure of a product and calculate only new values.

    plan = MklPlan(a, b)               # SciPy matrices; pip install sansqrit[mkl]
    c = plan.product(a.data, b.data)   # numeric stage only

This is the vendor's counterpart of ``product_a27.ProductPlan`` and serves as its comparison. ``reuse_study`` measures both next to
SciPy, which has to find the structure again every time.
"""
from __future__ import annotations

import ctypes
import gc
import glob
import os
import sys
import time
from functools import lru_cache
from typing import Any

import numpy as np

from .errors import FeatureNotAvailableError, ResourceLimitExceeded, SansqritError, ValidationError

_FINALIZE, _FULL_NO_VALUES = 92, 93
_STATUS = {1: "not initialised", 2: "out of memory", 3: "invalid value", 4: "execution failed", 5: "internal error", 6: "not supported"}


class _Description(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("mode", ctypes.c_int), ("diag", ctypes.c_int)]


@lru_cache(maxsize=1)
def _library():
    """The single dynamic library of the ``mkl`` package, or the one that ``SANSQRIT_MKL`` names."""
    name = os.environ.get("SANSQRIT_MKL")
    places = [name] if name else [p for root in {sys.prefix, sys.base_prefix, os.path.expanduser("~/.local")} for pattern in ("Library/bin/mkl_rt*.dll", "lib/libmkl_rt.so*", "lib/libmkl_rt*.dylib") for p in sorted(glob.glob(os.path.join(root, pattern)))]
    for p in places:
        try:
            os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
            lib = ctypes.CDLL(p, winmode=0x100 | 0x1000) if os.name == "nt" else ctypes.CDLL(p)
            ctypes_arrays = ctypes.c_void_p
            lib.mkl_sparse_z_create_csr.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int, ctypes.c_int, ctypes.c_int, *[ctypes_arrays] * 4]
            lib.mkl_sparse_sp2m.argtypes = [ctypes.c_int, _Description, ctypes.c_void_p, ctypes.c_int, _Description, ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p)]
            lib.mkl_sparse_z_export_csr.argtypes = [ctypes.c_void_p, *[ctypes.POINTER(ctypes.c_int)] * 3, *[ctypes.POINTER(ctypes.c_void_p)] * 4]
            lib.mkl_sparse_destroy.argtypes = lib.mkl_sparse_order.argtypes = [ctypes.c_void_p]
            return lib
        except (OSError, AttributeError):
            continue
    raise FeatureNotAvailableError("Intel MKL was not found; run: pip install sansqrit[mkl]")


def _ok(code: int, what: str) -> None:
    if code:
        raise SansqritError(f"MKL could not {what}: {_STATUS.get(code, code)}")


class MklPlan:
    """The structure of ``a @ b``. New values must belong to the same positions."""

    def __init__(self, a: Any, b: Any):
        import scipy.sparse as sp
        self._lib, self._handles = _library(), []
        a, b = sp.csr_matrix(a, dtype=complex), sp.csr_matrix(b, dtype=complex)
        if a.shape[1] != b.shape[0] or not a.nnz or not b.nnz:
            raise ValidationError("two matrices that fit together and hold at least one entry are needed")
        if max(*a.shape, *b.shape, a.nnz, b.nnz) >= 1 << 31:
            raise ResourceLimitExceeded("positions must fit into 32 bits")
        self.shape = (a.shape[0], b.shape[1])
        self._a, self._b = self._create(a), self._create(b)
        self._c = ctypes.c_void_p()
        self._d = _Description(20, 0, 0)  # a general matrix
        _ok(self._lib.mkl_sparse_sp2m(10, self._d, self._a[0], 10, self._d, self._b[0], _FULL_NO_VALUES, ctypes.byref(self._c)), "plan the product")
        self._handles.append(self._c)

    def _create(self, m):
        m.sum_duplicates()
        keep = [m.indptr.astype(np.int32), m.indices.astype(np.int32), m.data.astype(np.complex128)]
        h, p = ctypes.c_void_p(), [x.ctypes.data for x in keep]
        _ok(self._lib.mkl_sparse_z_create_csr(ctypes.byref(h), 0, m.shape[0], m.shape[1], p[0], p[0] + 4, p[1], p[2]), "read a matrix")
        self._handles.append(h)
        return h, keep

    def product(self, left: Any, right: Any):
        """The product for new values, given in the order of the CSR form of ``a`` and ``b``."""
        import scipy.sparse as sp
        for (_, keep), v in ((self._a, left), (self._b, right)):
            v = np.asarray(v, complex)
            if v.shape != keep[2].shape or not np.isfinite(v).all():
                raise ValidationError(f"{len(keep[2])} finite values are needed")
            keep[2][:] = v
        _ok(self._lib.mkl_sparse_sp2m(10, self._d, self._a[0], 10, self._d, self._b[0], _FINALIZE, ctypes.byref(self._c)), "calculate the product")
        base, rows, cols = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
        start, end, col, val = (ctypes.c_void_p() for _ in range(4))
        _ok(self._lib.mkl_sparse_z_export_csr(self._c, base, rows, cols, start, end, col, val), "return the result")
        view = lambda p, n, t: np.ctypeslib.as_array(ctypes.cast(p, ctypes.POINTER(t)), (n,)).copy()
        ptr = np.concatenate([view(start, rows.value, ctypes.c_int32), view(end, rows.value, ctypes.c_int32)[-1:]])
        n = int(ptr[-1])
        return sp.csr_matrix((view(val, 2 * n, ctypes.c_double).view(complex), view(col, n, ctypes.c_int32), ptr), shape=self.shape)

    def close(self) -> None:
        while self._handles:
            self._lib.mkl_sparse_destroy(self._handles.pop())

    def __enter__(self) -> "MklPlan":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def __del__(self) -> None:
        if getattr(self, "_handles", None):
            self.close()


def reuse_workloads(*, seed: int = 0) -> dict[str, tuple[Any, Any]]:
    """Pairs of matrices with structures that sweeps produce again and again."""
    import scipy.sparse as sp
    rng = np.random.default_rng(seed)

    def fill(m):
        m = sp.csr_matrix(m, dtype=complex)
        m.data = rng.normal(size=m.nnz) + 1j * rng.normal(size=m.nnz)
        return m

    def gate(n, q, width):
        return fill(sp.kron(sp.kron(sp.identity(1 << n - q - width), np.ones((1 << width,) * 2)), sp.identity(1 << q)))
    band = lambda n, k: fill(sp.diags([np.ones(n - abs(d)) for d in range(-k, k + 1)], list(range(-k, k + 1))))
    rand = lambda n, d: fill(sp.random(n, n, density=d, random_state=np.random.default_rng([seed, n]), format="csr"))
    return {"one-qubit gates, 12 qubits": (gate(12, 0, 1), gate(12, 1, 1)), "two-qubit gates, 12 qubits": (gate(12, 0, 2), gate(12, 4, 2)), "band of 9, 4096 rows": (band(4096, 4), band(4096, 4)),
            "random 0.2 %, 4096 rows": (rand(4096, 0.002), rand(4096, 0.002)), "random 5 %, 300 rows": (rand(300, 0.05), rand(300, 0.05))}


def reuse_study(workloads: dict[str, tuple[Any, Any]] | None = None, *, repeats: int = 9, seed: int = 1) -> list[dict[str, Any]]:
    """Seconds for planning and for one new set of values: this package's plan, MKL's plan, and SciPy without a plan.

    The left factor keeps its values, as in a sweep over one gate. "Sansqrit, left fixed" uses that; the others get both factors.

    Every result is compared with SciPy's. ``pays_after`` is the number of value sets after which planning has paid off against SciPy.
    """
    from .product_a27 import ProductPlan
    if type(repeats) is not int or not 3 <= repeats <= 1000:
        raise ValidationError("repeats must be between 3 and 1000")
    rng, rows = np.random.default_rng(seed), []
    for name, (a, b) in (workloads or reuse_workloads()).items():
        a, b = a.tocsr(), b.tocsr()
        a.sort_indices()
        b.sort_indices()
        sets = [(a.data, rng.normal(size=b.nnz) + 1j * rng.normal(size=b.nnz)) for _ in range(repeats)]

        def with_values(x, y):
            p, q = a.copy(), b.copy()
            p.data, q.data = x, y
            return p @ q
        engines: dict[str, Any] = {"SciPy": (lambda: None, lambda plan, x, y: with_values(x, y)), "Sansqrit": (lambda: ProductPlan(a, b), lambda plan, x, y: plan.values(x, y)),
                                   "Sansqrit, left fixed": (lambda: ProductPlan(a, b).with_left(a.data), lambda plan, x, y: plan.values(y))}
        try:
            _library()
            engines["MKL"] = (lambda: MklPlan(a, b), lambda plan, x, y: plan.product(x, y))
        except FeatureNotAvailableError:
            pass
        times: dict[str, dict[str, float]] = {}
        for engine, (make, use) in engines.items():
            gc.collect()
            plans = []
            for _ in range(3):
                start = time.perf_counter()
                plan = make()
                plans.append(time.perf_counter() - start)
            numeric, worst = [], 0.0
            places = np.array(getattr(plan, "plan", plan).positions).T if engine.startswith("Sansqrit") else None
            for x, y in sets:
                start = time.perf_counter()
                out = use(plan, x, y)
                numeric.append(time.perf_counter() - start)
                want = with_values(x, y)
                if engine.startswith("Sansqrit"):
                    import scipy.sparse as sp
                    r, c = places
                    out = sp.csr_matrix((out, (r, c)), shape=want.shape)
                worst = max(worst, float(abs(out - want).max()))
            times[engine] = {"plan": min(plans) if engine != "SciPy" else 0.0, "numeric": float(np.median(numeric)), "difference": worst}
        for engine, t in times.items():
            saved = times["SciPy"]["numeric"] - t["numeric"]
            rows.append({"workload": name, "engine": engine, "plan_seconds": t["plan"], "numeric_seconds": t["numeric"], "largest_difference": t["difference"],
                         "pays_after": None if engine == "SciPy" or saved <= 0 else int(np.ceil(t["plan"] / saved))})
    return rows


__all__ = ["MklPlan", "reuse_workloads", "reuse_study"]
