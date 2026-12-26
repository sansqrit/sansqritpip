"""Matrices of k/2^m entries packed into few bits and multiplied exactly.

Structure used: all entries are dyadic fractions.
"""
import numpy as np
from sansqrit.exactforms_a35 import DyadicMatrix

a = np.random.default_rng(8).integers(-7, 8, (40, 40)) / 8
packed = DyadicMatrix.of(a)
product = packed.dot(packed)

assert np.array_equal(packed.dense(), a)
assert np.array_equal(product.dense(), a @ a)
assert packed.bytes < a.nbytes / 10
print("bytes:", packed.bytes, "instead of", a.nbytes)
