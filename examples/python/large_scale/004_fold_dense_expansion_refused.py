"""Limit: a folded matrix of side 2**100 cannot be written out.

The folded form exists only because the matrix is uniform; asking for all of its
entries raises a typed error instead of trying.
"""
from sansqrit.errors import ResourceLimitExceeded
from sansqrit.matrix_engine import MatrixEngine

huge = MatrixEngine().folds(exact=True).uniform(100)
try:
    huge.to_dense()
    refused = False
except ResourceLimitExceeded:
    refused = True
small = MatrixEngine().folds(exact=True).uniform(2).to_dense()

assert refused
assert small.shape == (4, 4) and all(x == 1 for x in small.ravel())
print("4 x 4 written out, 2**100 refused")
