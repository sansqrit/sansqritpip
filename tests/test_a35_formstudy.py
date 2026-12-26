"""The comparison itself: it finds wrong results, counts bytes and does not hide forms that lose."""
import math

import numpy as np
import pytest

from sansqrit.errors import ValidationError, VerificationError
from sansqrit.formstudy_a35 import Chain, FormLine, crossover, measure, measure_matrix, split_growth, study
from sansqrit.lowrank_a35 import split_operator


class Diagonal:
    def __init__(self, a, shift=0.0):
        self.d = np.diag(a) + shift
        self.bytes = self.d.nbytes

    def __matmul__(self, x):
        return self.d * x

    def dense(self):
        return np.diag(self.d)


def test_a_form_that_wins_and_one_that_loses():
    a = np.diag(np.arange(1.0, 601))
    good = measure_matrix("diagonal", "600", a, Diagonal, exact=True, repeats=3)
    assert good.bytes == 4800 and good.smaller > 1 and good.round_trip is True and good.error == 0 and good.peak_bytes >= 4800 and good.build_seconds > 0
    assert "smaller" in str(good) and "exact" in str(good)

    class Copy:
        def __init__(self, a):
            self.a, self.bytes = np.array(a, complex), 2 * a.nbytes

        def __matmul__(self, x):
            for _ in range(20):
                y = self.a @ x
            return y.real
    bad = measure_matrix("copy", "noise", np.random.default_rng(1).normal(size=(200, 200)), Copy, repeats=3)
    assert bad.smaller < 1 and bad.faster < 1 and bad.pays_after == math.inf and "never faster" in str(bad) and bad.round_trip is None


def test_pays_after():
    line = lambda build, use, plain: FormLine("f", "c", 10, 100, build, use, plain, 0, 0.0, 0.0, None)
    assert line(1.0, 0.1, 0.2).pays_after == 10 and line(1.0, 0.2, 0.2).pays_after == math.inf and line(1.0, 0.1, 0.2).faster == pytest.approx(2) and line(1, 1, 1).smaller == 10


def test_wrong_results_are_errors():
    a = np.diag(np.arange(1.0, 101))
    with pytest.raises(VerificationError, match="above the limit"):
        measure_matrix("shifted", "100", a, lambda m: Diagonal(m, 0.01), repeats=1)
    assert 0 < measure_matrix("shifted", "100", a, lambda m: Diagonal(m, 0.01), limit=0.1, repeats=1).error < 0.1
    with pytest.raises(VerificationError, match="reading back"):  # close enough to use, but not the same numbers
        measure_matrix("shifted", "100", a, lambda m: Diagonal(m, 0.01), limit=0.1, exact=True, repeats=1)
    with pytest.raises(VerificationError, match="shapes"):
        measure("short", "", lambda: a, lambda m: m[0, :3], [(a, lambda m: m[0], a.nbytes)], size=lambda m: 1, repeats=1)
    with pytest.raises(VerificationError):  # nan is not within any limit
        measure("nan", "", lambda: a, lambda m: m * np.nan, [(a, lambda m: m, a.nbytes)], size=lambda m: 1, limit=1.0, repeats=1)
    for f in (lambda: measure("x", "", lambda: a, abs, []), lambda: study(size=100), lambda: study(size=256, only=["no such form"]), lambda: split_growth(5), lambda: Chain([], 0.1)):
        with pytest.raises(ValidationError):
            f()


def test_from_which_size_on():
    def line(n):
        return FormLine("f", str(n), 1000, 100 * n, 0.0, 1.0, {8: 2.0, 16: 0.5, 32: 2.0, 64: 3.0}[n], 0, 0.0, 0.0, None)
    r = crossover([8, 16, 32, 64], line)
    assert r["smaller_from"] == 16 and r["faster_from"] == 32 and len(r["lines"]) == 4  # faster at 8, but not for all larger sizes
    assert crossover([8, 16], line)["faster_from"] is None


def test_one_budget_for_a_product():
    rng = np.random.default_rng(5)

    def smooth(shift):
        p = np.linspace(0, 1, 64)
        return 1 / (1 + (p[:, None] - p + shift) ** 2) / 10
    matrices = [smooth(s) for s in (0.0, 0.3, 0.7)]

    def part(m):
        def build(tolerance):
            f = split_operator(m, 3, tolerance=tolerance)
            return f, f.error_bound, float(np.linalg.norm(m, 2))
        return build
    exact = matrices[2] @ matrices[1] @ matrices[0]
    sizes = []
    for budget in (1e-1, 1e-3, 1e-6):
        c = Chain([part(m) for m in matrices], budget)
        got = np.stack([c @ e for e in np.eye(64)], axis=1)
        error = np.linalg.norm(got - exact, 2)
        assert error <= c.error_bound * (1 + 1e-9) + 1e-13 and c.error_bound <= budget
        x = rng.normal(size=64)
        assert np.linalg.norm(c @ x - exact @ x) <= (budget + 1e-13) * np.linalg.norm(x)
        sizes.append(c.bytes)
    assert sizes[0] <= sizes[1] <= sizes[2] and sizes[0] < sizes[2]
    with pytest.raises(ValidationError, match="budget"):
        Chain([lambda t: (None, 1.0, 1.0)], 0.1)


def test_growth_of_a_cut():
    rows = split_growth(6, (0, 1, 2, 3), depth=2)
    assert [r["rank"] for r in rows] == [1, 2, 4, 8] and all(r["rank"] <= r["largest_rank"] and r["difference"] < 1e-12 for r in rows)
    assert [r["bytes"] for r in rows] == [2 * 64 * 16 * k for k in (1, 2, 4, 8)] and all(r["peak_bytes"] > 0 and r["simulation_seconds"] > 0 for r in rows)


def test_the_list_with_exact_and_approximate_forms():
    names = ["nested blocks", "Kronecker sum", "sum of products", "dictionary of values", "compressed bitmap", "versions with shared tiles", "bits in words", "mixed precision"]
    lines = study(size=256, repeats=1, only=names)
    assert {x.form for x in lines} == set(names)
    exact = {x.form for x in lines if x.round_trip}
    assert exact == {"dictionary of values", "compressed bitmap", "versions with shared tiles", "bits in words"}
    by = {(x.form, x.case): x for x in lines}
    assert by["dictionary of values", "noise"].smaller < 1 and by["nested blocks", "noise"].smaller < 1  # noise cannot be made smaller
    assert by["nested blocks", "smooth kernel"].smaller > 2 and by["bits in words", "product modulo 2"].smaller == pytest.approx(8, rel=0.2)
    assert all(x.error <= x.limit + 1e-11 for x in lines)
