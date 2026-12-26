"""Use a ParameterVector for a layered hardware-efficient ansatz.
Binding by position with all angles zero leaves the register in |000>.
"""
import numpy as np
from sansqrit import CircuitIR
from sansqrit.quantum.parameters import ParameterVector

w = ParameterVector("w", 6)
c = CircuitIR(3)
for layer in range(2):
    for q in range(3):
        c.ry(w.params[3 * layer + q], q)
    c.cx(0, 1).cx(1, 2)

assert c.num_parameters == 6
assert c.bind([0.0] * 6).probabilities() == {"000": 1.0}
assert np.isclose(np.linalg.norm(c.statevector([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])), 1.0)
print(c.depth(), "layers")
