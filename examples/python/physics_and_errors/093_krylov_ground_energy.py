"""Ground energy from real-time overlaps.

A small Krylov space built from short time evolution reaches the exact diagonalisation result.
"""
import numpy as np
from sansqrit.evolution_a22 import quantum_krylov
from sansqrit.quantum.observables import PauliSum

h = PauliSum(2, {"ZZ": -1.0, "XI": -0.8, "IX": -0.8, "IZ": 0.3})
result = quantum_krylov(h, np.array([1, 0, 0, 0]), dimension=4, time=0.5, trotter_steps=30)
exact = np.linalg.eigvalsh(h.to_matrix())[0]
energy = result["energy"]
assert abs(energy - exact) < 0.01
assert energy < h.expectation(np.array([1, 0, 0, 0])).real
print("Krylov:", round(float(energy), 4), "exact:", round(float(exact), 4))
