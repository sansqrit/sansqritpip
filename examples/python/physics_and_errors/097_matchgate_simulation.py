"""Matchgate circuits are easy to simulate at large size.

A covariance matrix reproduces the statevector on 4 qubits and also handles 200.
"""
import numpy as np
from sansqrit.fermion_a22 import GaussianState
from sansqrit.quantum.circuit_ir import CircuitIR


def build(n):
    state, circuit = GaussianState(n), CircuitIR(n)
    state.apply("X", (0,))
    circuit.x(0)
    for layer in range(3):
        for q in range(n - 1):
            angle = 0.2 + 0.1 * ((q + layer) % 5)
            state.apply("RXX", (q, q + 1), (angle,))
            circuit.rxx(angle, q, q + 1)
    return state, circuit


state, circuit = build(4)
probs = np.abs(circuit.statevector()) ** 2
z = np.array([1 - 2 * (k >> 2 & 1) for k in range(16)])
assert abs(state.z(2) - probs @ z) < 1e-9
assert abs(state.probability("0101") - probs[5]) < 1e-9
large, _ = build(200)
assert -1 <= large.z(100) <= 1
print("<Z_2> =", round(state.z(2), 4))
