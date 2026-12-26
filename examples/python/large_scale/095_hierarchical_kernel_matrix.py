"""A smooth kernel matrix kept as low-rank blocks.

Structure used: far groups of points interact with low rank.
"""
import numpy as np
from sansqrit.lowrank_a35 import HMatrix

x = np.linspace(0, 1, 1500)


def entry(i, j):
    return 1.0 / (1.0 + 20.0 * np.abs(x[i] - x[j]))


compressed = HMatrix.of(entry, x, tolerance=1e-8)
v = np.cos(7 * x)
dense = entry(np.arange(1500)[:, None], np.arange(1500)[None, :])

assert np.linalg.norm(compressed @ v - dense @ v) < 1e-6 * np.linalg.norm(dense @ v)
assert compressed.bytes < dense.nbytes / 3
print("bytes:", compressed.bytes, "instead of", dense.nbytes)
