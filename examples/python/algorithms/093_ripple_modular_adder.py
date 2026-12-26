"""An adder without any ancilla qubit.

|a>|b> becomes |a>|a+b mod 16>, and the inverse circuit subtracts again.
"""
import numpy as np

from sansqrit.quantum import StatevectorSimulator
from sansqrit.science_a15 import modular_add

add = modular_add(4)
assert add.n_qubits == 8

start = np.zeros(256)
for a in range(16):
    start[a + 16 * ((3 * a) % 16)] = 0.25  # superposition of 16 inputs
sim = StatevectorSimulator()
out = sim.statevector(add, start)
expected = np.zeros(256)
for a in range(16):
    expected[a + 16 * ((4 * a) % 16)] = 0.25

assert np.allclose(out, expected)
assert np.allclose(sim.statevector(add.inverse(), out), start)
print("16 additions in superposition with", len(add), "gates")
