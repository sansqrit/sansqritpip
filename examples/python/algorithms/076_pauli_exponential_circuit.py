"""Compile exp(-i t P) for a Pauli word into gates.

Basis changes and a CNOT ladder around one Rz reproduce the matrix exponential including phase.
"""
import numpy as np
from scipy.linalg import expm

from sansqrit.quantum import PauliSum
from sansqrit.quantum.advanced import pauli_evolution

word, t = "XIYZ", 0.83
circuit = pauli_evolution(word, t)
exact = expm(-1j * t * PauliSum(4, {word: 1.0}).to_matrix())

assert np.allclose(circuit.unitary_matrix(), exact)
assert circuit.count_ops()["CNOT"] == 4  # two per extra qubit in the word
print(circuit.count_ops())
