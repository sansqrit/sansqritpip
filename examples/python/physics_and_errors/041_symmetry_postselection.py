"""Discard runs that break particle number.

Noise leaks a one-particle state into other sectors; keeping the right sector lowers the energy error.
"""
import numpy as np
from sansqrit.quantum.observables import PauliSum
from sansqrit.science_a17 import symmetry_energy

hopping = PauliSum(2, {"XX": -0.5, "YY": -0.5, "ZI": 0.2, "IZ": -0.2})
matrix = hopping.to_matrix()
values, vectors = np.linalg.eigh(matrix[1:3, 1:3])
ground = np.zeros(4, complex)
ground[1:3] = vectors[:, 0]
rho = 0.8 * np.outer(ground, ground.conj()) + 0.2 * np.eye(4) / 4
result = symmetry_energy(rho, hopping, particles=1, shots=20000, seed=2)
assert abs(result["acceptance_probability"] - 0.9) < 1e-9
assert abs(result["exact_postselected"] - values[0]) < abs(result["exact_raw"] - values[0])
print("kept:", round(result["acceptance_probability"], 3))
