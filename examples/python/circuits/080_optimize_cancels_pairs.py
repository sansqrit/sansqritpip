"""Remove gates that cancel each other in a Circuit.
The optimiser keeps the unitary and reports how many gates it removed.
"""
import numpy as np
from sansqrit import Circuit, CircuitIR

c = Circuit(2).H(0).H(0).X(1).X(1).CNOT(0, 1).CNOT(0, 1).Ry(0, 0.5)
better, report = c.optimize()

assert report.before == 7 and report.after == 1
assert np.allclose(CircuitIR.from_legacy(better).unitary_matrix(), CircuitIR.from_legacy(c).unitary_matrix())
print(report)
