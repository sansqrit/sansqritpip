"""Draper's adder: add one register into another with phases.

In the Fourier basis of register b, controlled phases from register a add a to b modulo 16.
"""
import math

import numpy as np

from sansqrit.quantum import CircuitIR, StatevectorSimulator, qft_circuit

n = 4
add = CircuitIR(2 * n)
for i in range(n):  # register a: wires 0..3
    for j in range(n):
        if i + j < n:
            add.cp(2 * math.pi * 2 ** (i + j) / 2**n, i, n + j)
b_wires = list(range(n, 2 * n))
circuit = CircuitIR(2 * n).compose(qft_circuit(n), b_wires).compose(add).compose(qft_circuit(n, inverse=True), b_wires)

sim = StatevectorSimulator()
for a, b in [(3, 4), (9, 12), (15, 15), (0, 7)]:
    start = np.zeros(256)
    start[a + 16 * b] = 1
    out = sim.statevector(circuit, start)
    assert abs(abs(out[a + 16 * ((a + b) % 16)]) - 1) < 1e-9

print("a + b mod 16 computed for all test pairs")
