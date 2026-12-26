"""A QUBO built by hand and minimised exactly.

The energies are compared with a matrix calculation over every bit string.
"""
import itertools

import numpy as np
import sansqrit as sq

q = sq.QUBO.from_dict({(0, 0): -3, (1, 1): -2, (2, 2): -4, (0, 1): 4, (1, 2): 3, (0, 2): 5})
bits, energy = q.brute_force()[:2]

X = np.array(list(itertools.product((0, 1), repeat=3)))
upper = np.array([[-3, 4, 5], [0, -2, 3], [0, 0, -4]])
direct = np.einsum("ki,ij,kj->k", X, upper, X)
assert np.allclose(q.energies(X), direct)
assert energy == direct.min()
assert q.energy(bits) == direct.min()
print(list(map(int, bits)), energy)
