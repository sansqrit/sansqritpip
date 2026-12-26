"""X on each of 60 qubits, a permutation of side 2**60.

Structure used: a tensor product; it maps every index to its bit complement.
"""
from sansqrit.matrix_engine import MatrixEngine

engine = MatrixEngine()
x = engine.fold([[0, 1], [1, 0]])
big = x
for _ in range(59):
    big = engine.tensor_product(big, x)
index = 123456789012

assert big.nnz == 2**60
assert big.entry((2**60 - 1) ^ index, index) == 1
assert big.entry(index, index) == 0
assert big.node_count == 60
print("image of", index, "is", (2**60 - 1) ^ index)
