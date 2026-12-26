"""Read the arithmetic behind each output entry.

Structure used: a small sparse pattern.
"""
from sansqrit.matrix_engine import MatrixEngine, SparseMatrix

a = SparseMatrix.from_entries((2, 3), {(0, 0): 1, (0, 2): 1, (1, 1): 1})
b = SparseMatrix.from_entries((3, 2), {(0, 0): 1, (2, 0): 1, (1, 1): 1})
plan = MatrixEngine().plan(a, b)
text = plan.formulas()

assert text[0, 0] == "A[0,0]*B[0,0] + A[0,2]*B[2,0]"
assert text[1, 1] == "A[1,1]*B[1,1]"
assert set(text) == {(0, 0), (1, 1)}
assert len(plan.fingerprint()) == 64
print(text[0, 0])
