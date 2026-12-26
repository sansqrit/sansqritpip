"""The QFT circuit is the discrete Fourier transform.

The 4-qubit circuit unitary is compared with the DFT matrix written from its definition.
"""
import numpy as np

from sansqrit.quantum import qft_circuit

N = 16
j, k = np.meshgrid(np.arange(N), np.arange(N))
dft = np.exp(2j * np.pi * j * k / N) / np.sqrt(N)
circuit = qft_circuit(4)

assert np.allclose(circuit.unitary_matrix(), dft)
print("QFT(4):", circuit.count_ops())
