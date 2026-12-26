"""Build a Bell pair with CircuitIR.
Two chained gate calls make (|00> + |11>)/sqrt(2); the state is compared with the textbook vector.
"""
import numpy as np
from sansqrit import CircuitIR

bell = CircuitIR(2).h(0).cx(0, 1)
psi = bell.statevector()

assert np.allclose(psi, np.array([1, 0, 0, 1]) / np.sqrt(2))
assert bell.count_ops() == {"H": 1, "CNOT": 1}
print(bell.probabilities())
