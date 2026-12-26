"""One QAOA layer solves a single edge exactly.

The cost has the closed form -(1 - sin(4 beta) sin(gamma))/2, which the circuit must reproduce.
"""
import math

import numpy as np

from sansqrit.quantum import expectation, maxcut_hamiltonian, qaoa_ansatz

H = maxcut_hamiltonian(2, [(0, 1)])
circuit = qaoa_ansatz(H, p=1)
beta, gamma = circuit.parameters

for b, g in [(0.3, 0.9), (1.1, 2.0), (3 * math.pi / 8, math.pi / 2)]:
    value = expectation(circuit, H, {beta: b, gamma: g})
    assert np.isclose(value, -(1 - math.sin(4 * b) * math.sin(g)) / 2)

assert np.isclose(value, -1.0)  # the last angles cut the edge with certainty
print("optimal angles give cut value", round(-value, 6))
