"""A local mean value in a 500-qubit circuit.

Structure used: the observable depends only on gates in its light cone.
"""
import math
from sansqrit.quantum.circuit_ir import CircuitIR
from sansqrit.tensor_a8 import lightcone, local_expectation

c = CircuitIR(500)
for q in range(500):
    c.ry(0.4, q)
for q in range(0, 499, 2):
    c.cz(q, q + 1)
reduced, _ = lightcone(c, {250: "Z"})
value = local_expectation(c, {250: "Z"})

assert reduced.n_qubits <= 2
assert abs(value - math.cos(0.4)) < 1e-12
print("qubits simulated:", reduced.n_qubits, "value:", round(float(value.real), 6))
