"""Equal matrices are stored once, under the hash of their content.

Structure used: a sparse permutation of 1000 rows.
"""
from sansqrit.matrix_engine import MatrixStore, SparseMatrix

perm = SparseMatrix.from_entries((1000, 1000), {((7 * k) % 1000, k): 1 for k in range(1000)})
same = SparseMatrix.from_entries((1000, 1000), {((7 * k) % 1000, k): 1 for k in reversed(range(1000))})
store = MatrixStore("matrices.db")
first, second = store.put(perm), store.put(same)

assert first == second
assert store.stats()["objects"] == 1
assert store.get(first) == perm
assert store.stats()["compressed_payload_bytes"] < 16_000
print("bytes:", store.stats()["compressed_payload_bytes"])
