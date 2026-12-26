"""Entanglement entropy of a partially entangled pair.

For cos(t)|00> + sin(t)|11> one qubit carries the binary entropy of cos^2(t).
"""
import numpy as np
from sansqrit.quantum.circuit_ir import CircuitIR
from sansqrit.quantum.information import entropy, partial_trace

theta = 0.4
circuit = CircuitIR(2).ry(2 * theta, 0).cx(0, 1)
reduced = partial_trace(circuit.statevector(), [0])
c2 = np.cos(theta) ** 2
assert np.allclose(reduced, np.diag([c2, 1 - c2]))
assert abs(entropy(reduced) + c2 * np.log2(c2) + (1 - c2) * np.log2(1 - c2)) < 1e-10
print("entanglement:", round(float(entropy(reduced)), 4), "ebits")
