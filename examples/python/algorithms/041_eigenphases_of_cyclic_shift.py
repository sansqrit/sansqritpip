"""Phase estimation on a permutation: the cyclic shift of 8 states.

Its eigenvectors are Fourier modes, so mode k has phase k/8.
"""
import numpy as np

from sansqrit.quantum.protocols import increment
from sansqrit.quantum.textbook import phase_estimation

shift = increment(3, 1).unitary_matrix()
found = []
for k in range(8):
    mode = np.exp(-2j * np.pi * k * np.arange(8) / 8) / np.sqrt(8)
    result = phase_estimation(shift, mode, n_counting=3, shots=20, seed=41)
    found.append(result.answer * 8)

assert found == list(range(8))
print("eigenphases (in eighths):", [int(x) for x in found])
