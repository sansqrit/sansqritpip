"""Block-encode a Pauli Hamiltonian as a circuit.

Reading the ancilla-zero block of the circuit gives back the Hamiltonian, and the unitary is self-inverse.
"""
import numpy as np

from sansqrit.algorithms_a22 import pauli_block
from sansqrit.quantum import PauliSum

H = PauliSum(2, {"ZZ": 0.6, "XI": -0.3, "IY": 0.2, "II": 0.1})
block = pauli_block(H)
U = block.circuit.unitary_matrix()

assert np.isclose(block.alpha, 1.2)
assert np.allclose(block.matrix(), H.to_matrix())
assert np.allclose(U @ U, np.eye(len(U)))
print(block.cost())
