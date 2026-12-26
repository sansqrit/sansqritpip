"""The QFT of a basis state has no entanglement.

Each qubit is in (|0> + exp(2 pi i j 2^q / 2^n)|1>)/sqrt(2), so the state is a Kronecker product.
"""
import numpy as np

from sansqrit.quantum import StatevectorSimulator, qft_circuit

n, j = 5, 21
start = np.zeros(2**n)
start[j] = 1
state = StatevectorSimulator().statevector(qft_circuit(n), start)

product = np.array([1.0 + 0j])
for q in range(n):  # later qubits are more significant
    single = np.array([1, np.exp(2j * np.pi * j * 2**q / 2**n)]) / np.sqrt(2)
    product = np.kron(single, product)

assert np.allclose(state, product)
print("QFT|%d> factorises into %d single-qubit states" % (j, n))
