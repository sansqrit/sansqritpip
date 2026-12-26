"""Hamiltonian simulation by signal processing on the qubitization walk.

The error drops sharply with the polynomial degree, unlike a product formula.
"""
import numpy as np
from scipy.linalg import expm

from sansqrit.algorithms_a22 import simulate_hamiltonian
from sansqrit.quantum import PauliSum

H = PauliSum(1, {"Z": 0.8, "X": 0.5})
exact = expm(-1j * 1.2 * H.to_matrix())
low = simulate_hamiltonian(H, 1.2, 3)
high = simulate_hamiltonian(H, 1.2, 8)

assert np.linalg.norm(high["block"] - exact, 2) < 1e-5
assert high["error"] < low["error"] / 100
print("degree 3: %.1e, degree 8: %.1e" % (low["error"], high["error"]))
