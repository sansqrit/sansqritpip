"""V2-073: the C++ kernel agrees with NumPy where it is built, and NumPy takes over where it is not."""
import os
import sys

import numpy as np
import pytest

from sansqrit.errors import FeatureNotAvailableError, ValidationError
from sansqrit.matrix_engine import MatrixEngine, SparseMatrix


def plan_and_values(seed=0, size=60, per_row=5):
    rng = np.random.default_rng(seed)

    def matrix():
        entries = {(i, int(j)): complex(rng.normal(), rng.normal()) for i in range(size) for j in rng.choice(size, per_row, replace=False)}
        return SparseMatrix.from_entries((size, size), entries)

    a, b = matrix(), matrix()
    plan = MatrixEngine().plan(a, b)
    return plan, a, b, [v for _, _, v in a.entries], [v for _, _, v in b.entries]


def test_without_the_extension_numpy_takes_over(monkeypatch):
    import sansqrit
    plan, a, b, left, right = plan_and_values()
    monkeypatch.setitem(sys.modules, "sansqrit._formula_native", None)  # makes the import fail
    monkeypatch.delattr(sansqrit, "_formula_native", raising=False)
    coords, values = plan.bind_values(left, right)
    dense = a.to_dense() @ b.to_dense() if hasattr(a.to_dense(), "shape") else np.array(a.to_dense()) @ np.array(b.to_dense())
    assert np.allclose([dense[c] for c in coords], values)
    with pytest.raises(FeatureNotAvailableError):
        plan.bind_values(left, right, method="cpp")
    with pytest.raises(ValidationError):
        plan.bind_values(left, right, method="gpu")


def test_the_kernel_agrees_with_numpy():
    try:
        from sansqrit import _formula_native  # noqa: F401
    except ImportError:
        if os.environ.get("SANSQRIT_REQUIRE_NATIVE"):
            pytest.fail("the extension was not built")
        pytest.skip("the C++ extension is not built here")
    for seed in range(5):
        plan, a, b, left, right = plan_and_values(seed)
        coords, fast = plan.bind_values(left, right, method="cpp")
        again, slow = plan.bind_values(left, right, method="numpy")
        assert coords == again and np.allclose(fast, slow, rtol=1e-12, atol=1e-12)
    with pytest.raises(ValidationError):
        plan.bind_values(left[:-1], right, method="cpp")
    with pytest.raises(ValidationError):
        plan.bind_values([float("inf")] + left[1:], right, method="cpp")
