"""Measure entanglement of a circuit state with reduced density matrices.
A Bell pair has one bit of entropy and a product state has none.
"""
import numpy as np
from sansqrit import CircuitIR
from sansqrit.quantum.information import concurrence, entropy, partial_trace

bell = CircuitIR(2).h(0).cx(0, 1).statevector()
product = CircuitIR(2).h(0).ry(0.4, 1).statevector()

assert np.allclose(partial_trace(bell, [0]), np.eye(2) / 2)
assert np.isclose(entropy(partial_trace(bell, [0])), 1.0)
assert np.isclose(entropy(partial_trace(product, [0])), 0.0, atol=1e-8)
assert np.isclose(concurrence(bell), 1.0)
print("Bell entropy", round(float(entropy(partial_trace(bell, [0]))), 6))
