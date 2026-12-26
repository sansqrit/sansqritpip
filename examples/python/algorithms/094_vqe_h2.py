"""VQE finds the ground state of the H2 molecule.

A hardware-efficient circuit is optimised with parameter-shift gradients and compared with diagonalisation.
"""
import numpy as np

from sansqrit.quantum import h2_hamiltonian_sto3g, real_amplitudes, vqe

H = h2_hamiltonian_sto3g()
result = vqe(H, real_amplitudes(2, 1), seed=94)
exact = np.linalg.eigvalsh(H.to_matrix())[0]

assert abs(result.energy - exact) < 1e-5
assert result.converged and result.gradient_method == "parameter_shift"
print("VQE %.6f Ha, exact %.6f Ha" % (result.energy, exact))
