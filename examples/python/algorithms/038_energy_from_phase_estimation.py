"""Read a molecular energy with phase estimation.

The evolution exp(-iHt) of the two-qubit H2 Hamiltonian is measured on its ground state.
"""
import numpy as np
from scipy.linalg import expm

from sansqrit.quantum import h2_hamiltonian_sto3g
from sansqrit.quantum.textbook import phase_estimation

H = h2_hamiltonian_sto3g().to_matrix()
energies, vectors = np.linalg.eigh(H)
t = 1.0
result = phase_estimation(expm(-1j * H * t), vectors[:, 0], n_counting=8, shots=400, seed=38)

phase = result.answer if result.answer < 0.5 else result.answer - 1
energy = -2 * np.pi * phase / t

assert abs(energy - energies[0]) <= np.pi / (t * 2**8)
print("energy %.4f Ha, exact %.4f Ha" % (energy, energies[0]))
