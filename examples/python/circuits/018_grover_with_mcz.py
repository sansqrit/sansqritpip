"""Grover search on four qubits built from multi-controlled Z gates.
The success probability after k rounds must equal sin^2((2k+1) asin(1/4)).
"""
import numpy as np
from sansqrit import CircuitIR

n, marked = 4, 0b1010
c = CircuitIR(n)
for q in range(n):
    c.h(q)
for _ in range(3):
    zeros = [q for q in range(n) if not marked >> q & 1]
    for q in zeros:
        c.x(q)
    c.mcz(list(range(n)))
    for q in zeros:
        c.x(q)
    for q in range(n):
        c.h(q).x(q)
    c.mcz(list(range(n)))
    for q in range(n):
        c.x(q).h(q)
p = c.probabilities()[format(marked, "04b")]
assert np.isclose(p, np.sin(7 * np.arcsin(0.25)) ** 2)
print(f"marked state probability {p:.4f}")
