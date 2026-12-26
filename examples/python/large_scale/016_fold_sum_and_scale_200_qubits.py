"""Adding and scaling identities of side 2**200.

Structure used: the identity is one block per level.
"""
from sansqrit.matrix_engine import MatrixEngine

store = MatrixEngine().folds(exact=True)
one = store.identity(200)
twice = one + one

assert twice == one.scale(2)
assert twice.entry(2**199, 2**199) == 2
assert twice.entry(0, 1) == 0
assert twice.nnz == 2**200
assert twice.node_count == 200
print("2 I on 200 qubits, nodes:", twice.node_count)
