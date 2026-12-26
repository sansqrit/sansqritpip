"""Multiply a folded Walsh-Hadamard matrix with an ordinary vector.

Structure used: the matrix is a tensor power; the vector is arbitrary and dense,
so it is limited to sizes that fit in memory.
"""
import numpy as np
from sansqrit.structures_a29 import apply_diagram
from sansqrit.weighted_dd import DDManager

n = 12
manager = DDManager()
h = manager.from_dense(np.array([[1, 1], [1, -1]]))
big = h
for _ in range(n - 1):
    big = manager.kron(big, h)
v = np.random.default_rng(2).normal(size=2**n)

reference = v.copy().reshape((2,) * n)
for axis in range(n):
    low, high = reference.take(0, axis), reference.take(1, axis)
    reference = np.stack([low + high, low - high], axis=axis)

assert big.node_count == n
assert np.allclose(apply_diagram(big, v), reference.ravel())
print("matrix side:", 2**n, "stored nodes:", big.node_count)
