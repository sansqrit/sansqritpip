"""One entry per row is recognised and handled without additions.

Structure used: a monomial (permutation-like) left factor of side 50000.
"""
from sansqrit.matrix_engine import SparseMatrix
from sansqrit.product_a27 import forecast, product

n = 50_000
shift = SparseMatrix.from_entries((n, n), {(k, (k + 1) % n): 1j for k in range(n)})
ahead = forecast(shift, shift)
result, report = product(shift, shift)

assert ahead.products == n and ahead.monomial
assert report["route"] == "monomial"
assert result.nnz == n
assert result.entries[0] == (0, 2, -1)
print(report["route"], report["entries"])
