"""A GHZ state multiplies a phase by the number of qubits.

Each qubit kicks the same phase onto the shared branch, so parity oscillates as cos(n phi).
"""
import numpy as np

from sansqrit.quantum import CircuitIR, PauliSum, expectation

n = 5
parity = PauliSum(n, {"X" * n: 1.0})
for phi in np.linspace(0, 2 * np.pi, 9):
    c = CircuitIR(n).h(0)
    for q in range(1, n):
        c.cx(q - 1, q)
    for q in range(n):
        c.p(phi, q)
    assert np.isclose(expectation(c, parity), np.cos(n * phi))

print("parity signal oscillates", n, "times faster than for one qubit")
