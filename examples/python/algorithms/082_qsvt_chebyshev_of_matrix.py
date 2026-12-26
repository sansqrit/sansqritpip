"""Apply a polynomial to the singular values of a matrix.

The Chebyshev polynomial T3 (scaled by 0.8) is applied through QSVT and checked with a classical SVD.
"""
import numpy as np

from sansqrit.algorithms_a22 import dense_block, transform_singular_values

A = np.array([[0.5, 0.2], [-0.1, 0.3]])
block = dense_block(A, alpha=1.0)
result = transform_singular_values(block, [0, 0, 0, 0.8])

u, s, vh = np.linalg.svd(A)
expected = (u * (0.8 * np.cos(3 * np.arccos(s)))) @ vh
# the circuit's top block is the imaginary part of P, which is the requested polynomial
assert np.allclose(result["block"], expected, atol=1e-8)
assert result["queries"] == 3
print("T3 of the singular values:", np.round(0.8 * np.cos(3 * np.arccos(s)), 4).tolist())
