"""Rows that two matrices have in common are stored once.

Structure used: 200 rows with identical content inside a side of 2**300.
"""
from sansqrit.matrix_a20 import SparseChunkStore
from sansqrit.matrix_engine import SparseMatrix

side = 2**300
row = {side - 1: 1.0, 17: 2.0}
a = SparseMatrix.from_entries((side, side), {(i, j): v for i in range(200) for j, v in row.items()})
b = SparseMatrix.from_entries((side, side), {(i * 10**50, j): v for i in range(200) for j, v in row.items()})
store = SparseChunkStore("chunks.db")
first, second = store.put(a), store.put(b)

assert first != second
assert store.stats()["roots"] == 2 and store.stats()["chunks"] == 1
assert store.row(second, 3 * 10**50) == row
assert store.row(first, 201) == {}
print("roots: 2, chunks:", store.stats()["chunks"])
