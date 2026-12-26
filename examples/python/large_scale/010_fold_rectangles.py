"""Product of rectangles that need different padding depths.

Structure used: none; this checks the folded product against NumPy.
"""
import numpy as np
from sansqrit.matrix_engine import MatrixEngine

rng = np.random.default_rng(11)
a = rng.integers(-4, 5, (3, 9))
b = rng.integers(-4, 5, (9, 2))
engine = MatrixEngine()
product = engine.fold(a) @ engine.fold(b)

assert product.shape == (3, 2)
assert np.array_equal(np.array(product.to_dense(), dtype=complex), (a @ b).astype(complex))
print("3x9 times 9x2 matches NumPy")
