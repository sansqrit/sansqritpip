"""Score graph cuts with the MaxCut Hamiltonian.
Its largest eigenvalue magnitude matches brute force over all partitions.
"""
import itertools
import numpy as np
from sansqrit.quantum.observables import maxcut_hamiltonian

edges = [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)]
h = maxcut_hamiltonian(4, edges)
brute = max(sum(bits[a] != bits[b] for a, b in edges) for bits in itertools.product((0, 1), repeat=4))
eigenvalues = np.linalg.eigvalsh(h.to_matrix())

assert np.isclose(max(abs(eigenvalues[0]), abs(eigenvalues[-1])), brute)
print("maximum cut", brute)
