"""Compute two entries of a product and nothing else.

Structure used: a banded matrix, so the plan is short.
"""
import numpy as np
from sansqrit.matrix_engine import MatrixEngine, SparseMatrix

n = 2000
band = SparseMatrix.from_entries((n, n), {(i, j): i + 2 * j + 1 for i in range(n) for j in (i, i + 1) if j < n})
plan = MatrixEngine().plan(band, band)
got = plan.selected(band, band, [(10, 11), (10, 500)])


def at(i, j):
    return i + 2 * j + 1


assert got[10, 11] == at(10, 10) * at(10, 11) + at(10, 11) * at(11, 11)
assert got[10, 500] == 0 and len(got) == 2
print("entry (10, 11):", got[10, 11].real)
