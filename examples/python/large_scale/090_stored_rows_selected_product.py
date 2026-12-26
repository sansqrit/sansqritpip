"""Product entries from stored rows, loading only the rows they need.

Structure used: sparse rows; the plan depends on positions, not values.
"""
from sansqrit.matrix_a20 import SparseChunkStore, chunk_formula_plan
from sansqrit.matrix_engine import SparseMatrix

n = 2**100
store = SparseChunkStore("rows.db")
left = store.put(SparseMatrix.from_entries((n, n), {(5, 8): 2, (5, 9): 3, (6, 8): 1}))
right = store.put(SparseMatrix.from_entries((n, n), {(8, 4): 10, (9, 4): 100}))
plan = chunk_formula_plan(store, left, right, [(5, 4), (6, 4), (7, 4)])
values = plan.evaluate(store, left, right)
right2 = store.put(SparseMatrix.from_entries((n, n), {(8, 4): 1, (9, 4): 1}))
values2 = plan.evaluate(store, left, right2)

assert values == {(5, 4): 320, (6, 4): 10, (7, 4): 0}
assert values2 == {(5, 4): 5, (6, 4): 1, (7, 4): 0}
print(values[5, 4].real, values2[5, 4].real)
