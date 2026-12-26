"""The circuit unitary of the QFT is the discrete Fourier matrix.
Compared with the formula exp(2 pi i jk / N) / sqrt(N).
"""
import numpy as np
from sansqrit.quantum.circuit_ir import qft_circuit
from sansqrit.quantum.simulator import circuit_unitary

n, N = 4, 16
u = circuit_unitary(qft_circuit(n))
j = np.arange(N)
dft = np.exp(2j * np.pi * np.outer(j, j) / N) / np.sqrt(N)

assert np.allclose(u, dft)
print("QFT matches the DFT matrix")
