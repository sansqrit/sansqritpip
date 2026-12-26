"""A walk on the hypercube reaches the opposite corner at time pi/2.

The hypercube walk factorises into independent single-qubit X rotations.
"""
import math

import numpy as np

from sansqrit.quantum import CircuitIR
from sansqrit.quantum.advanced import continuous_quantum_walk

n = 4
A = np.array([[1 if bin(i ^ j).count("1") == 1 else 0 for j in range(16)] for i in range(16)])
walk = continuous_quantum_walk(A, math.pi / 2, start=0)

circuit = CircuitIR(n)
for q in range(n):
    circuit.rx(math.pi, q)  # exp(-i (pi/2) X) on each axis

assert np.isclose(walk["probabilities"][15], 1.0)
assert np.allclose(walk["state"], circuit.statevector())
print("probability at the antipode:", round(float(walk["probabilities"][15]), 6))
