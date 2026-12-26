"""RZZ multiplies each basis state by a phase set by its parity.
This is the two-spin Ising interaction used in QAOA and Trotter circuits.
"""
import numpy as np
from sansqrit import CircuitIR

t = 0.62
u = CircuitIR(2).rzz(t, 0, 1).unitary_matrix()
parity = [1, -1, -1, 1]

assert np.allclose(u, np.diag(np.exp(-0.5j * t * np.array(parity))))
ladder = CircuitIR(2).cx(0, 1).rz(t, 1).cx(0, 1)
assert np.allclose(ladder.unitary_matrix(), u)
print("RZZ equals CNOT-Rz-CNOT")
