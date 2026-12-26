"""Evaluate a weighted Pauli observable on a circuit state.
The result is compared with the dense matrix sandwich.
"""
import numpy as np
from sansqrit import CircuitIR, PauliSum

h = PauliSum.from_dict({"ZZ": 0.5, "XI": -1.2, "IY": 0.3, "II": 0.1})
c = CircuitIR(2).ry(0.7, 0).rx(1.1, 1).cz(0, 1)
psi = c.statevector()

value = h.expectation(psi)
assert np.isclose(value, np.real(psi.conj() @ h.to_matrix() @ psi))
print(round(value, 6))
