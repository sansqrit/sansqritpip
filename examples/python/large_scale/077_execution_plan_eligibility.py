"""Ask which multiplication methods fit, before running any.

Structure used: two diagonal matrices of side one million.
"""
from sansqrit.matrix_engine import MatrixEngine, SparseMatrix

n = 10**6
d = SparseMatrix.from_entries((n, n), {(k, k): 1 for k in range(0, n, 10_000)})
plan = MatrixEngine().execution_plan(d, d, max_bytes=64 << 20)

assert plan["products"] == 100
assert not plan["candidates"]["dense"]["eligible"]
assert plan["candidates"]["formula"]["eligible"]
assert plan["selected"] in ("csr", "formula")
assert plan["candidates"]["dense"]["bytes"] >= 16 * n * n
print("selected:", plan["selected"])
