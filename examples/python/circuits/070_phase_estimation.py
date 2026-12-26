"""Compose an inverse QFT into a phase estimation circuit.
A phase of 5/16 is read exactly with four counting qubits.
"""
import numpy as np
from sansqrit import CircuitIR
from sansqrit.quantum.circuit_ir import qft_circuit

n, phase = 4, 5 / 16
c = CircuitIR(n + 1).x(n)
for q in range(n):
    c.h(q)
for q in range(n):
    c.cp(2 * np.pi * phase * 2**q, q, n)
c = c.compose(qft_circuit(n, inverse=True), qubits=list(range(n)))

probabilities = c.probabilities()
best = max(probabilities, key=probabilities.get)
assert int(best[1:], 2) == 5 and np.isclose(probabilities[best], 1.0)
print("estimated phase", int(best[1:], 2) / 2**n)
