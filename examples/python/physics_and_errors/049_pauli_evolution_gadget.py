"""One Pauli exponential as a small circuit.

The CNOT ladder around a single rotation equals the matrix exponential, phase included.
"""
import numpy as np
from scipy.linalg import expm
from sansqrit.quantum.advanced import pauli_evolution
from sansqrit.quantum.observables import PauliSum

angle = 0.83
circuit = pauli_evolution("XYZ", angle)
want = expm(-1j * angle * PauliSum(3, {"XYZ": 1.0}).to_matrix())
assert np.allclose(circuit.unitary_matrix(), want)
print("gates used:", len(circuit))
