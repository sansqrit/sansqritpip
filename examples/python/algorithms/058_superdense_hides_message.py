"""The travelling qubit of superdense coding reveals nothing alone.

For every message its reduced state is maximally mixed, while the four joint states are orthogonal.
"""
import numpy as np

from sansqrit.quantum import CircuitIR
from sansqrit.quantum.information import partial_trace

states = []
for gates in ([], ["X"], ["Z"], ["X", "Z"]):
    c = CircuitIR(2).h(0).cx(0, 1)
    for g in gates:
        c.append(g, [0])
    states.append(c.statevector())
    assert np.allclose(partial_trace(states[-1], [0]), np.eye(2) / 2)

gram = np.array([[abs(np.vdot(a, b)) for b in states] for a in states])
assert np.allclose(gram, np.eye(4))
print("one qubit: no information; two qubits: two bits")
