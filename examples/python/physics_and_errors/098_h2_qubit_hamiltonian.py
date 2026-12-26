"""The two-qubit Hamiltonian of the hydrogen molecule.

Diagonalising it and adding nuclear repulsion gives the STO-3G exact energy near the bond length.
"""
import numpy as np
from sansqrit.quantum.observables import h2_hamiltonian_sto3g

h = h2_hamiltonian_sto3g()
electronic = np.linalg.eigvalsh(h.to_matrix())[0]
total = electronic + 0.7199689944
assert abs(h.ground_energy() - electronic) < 1e-9
assert abs(total + 1.1373) < 2e-4
assert len(h.qubitwise_commuting_groups()) <= 3
print("total energy:", round(float(total), 6), "hartree")
