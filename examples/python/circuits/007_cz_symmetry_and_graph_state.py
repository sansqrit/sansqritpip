"""CZ does not care which qubit is the control, so it builds graph states.
The three-qubit path graph state has amplitude sign (-1)^(number of edges with both ends set).
"""
import numpy as np
from sansqrit import CircuitIR

assert np.allclose(CircuitIR(2).cz(0, 1).unitary_matrix(), CircuitIR(2).cz(1, 0).unitary_matrix())

c = CircuitIR(3).h(0).h(1).h(2).cz(0, 1).cz(1, 2)
bit = lambda i, q: (i >> q) & 1
expected = [(-1) ** (bit(i, 0) * bit(i, 1) + bit(i, 1) * bit(i, 2)) for i in range(8)]
assert np.allclose(c.statevector(), np.array(expected) / np.sqrt(8))
print("path graph state built")
