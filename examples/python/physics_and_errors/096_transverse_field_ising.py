"""Free fermions solve the Ising chain.

The formula from single-particle energies matches diagonalising the full spin Hamiltonian.
"""
import numpy as np
from sansqrit.fermion_a22 import ising_ground_energy
from sansqrit.quantum.observables import PauliSum

n, coupling, field = 8, 1.0, 0.8
terms = {}
for i in range(n - 1):
    terms["I" * (n - 2 - i) + "ZZ" + "I" * i] = -coupling
for i in range(n):
    terms["I" * (n - 1 - i) + "X" + "I" * i] = -field
exact = np.linalg.eigvalsh(PauliSum(n, terms).to_matrix())[0]
assert abs(ising_ground_energy(n, coupling, field) - exact) < 1e-9
per_site = ising_ground_energy(400, 1.0, 1.0) / 400
assert abs(per_site + 4 / np.pi) < 0.002
print("critical energy per site:", round(per_site, 4))
