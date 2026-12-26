"""One qubit carries at most one classical bit (Holevo).

Four non-orthogonal states cannot deliver two bits without shared entanglement.
"""
import numpy as np

from sansqrit.quantum.info_a7 import holevo

states = [np.array(v, dtype=complex) / np.linalg.norm(v) for v in ([1, 0], [0, 1], [1, 1], [1, -1])]
four = holevo([np.outer(v, v.conj()) for v in states], [0.25] * 4)
two = holevo([np.outer(v, v.conj()) for v in states[:2]], [0.5, 0.5])

assert np.isclose(four, 1.0) and np.isclose(two, 1.0)
print("Holevo information: 4 states %.3f bit, 2 states %.3f bit" % (four, two))
