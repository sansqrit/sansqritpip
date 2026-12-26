"""Bernstein-Vazirani with a phase oracle and no ancilla.

Z gates give the sign (-1)^(s.x); two Hadamard layers turn it into the basis state |s>.
"""
import numpy as np

from sansqrit.quantum import CircuitIR

n, secret = 5, 0b10110
c = CircuitIR(n)
for q in range(n):
    c.h(q)
for q in range(n):
    if secret >> q & 1:
        c.z(q)
for q in range(n):
    c.h(q)

state = c.statevector()
expected = np.zeros(2**n)
expected[secret] = 1

assert np.allclose(state, expected)
print("state is exactly |%s>" % format(secret, "05b"))
