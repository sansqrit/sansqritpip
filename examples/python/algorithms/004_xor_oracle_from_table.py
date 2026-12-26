"""Build the XOR oracle |x>|y> -> |x>|y xor f(x)>.

Every column of the circuit unitary is compared with the definition of the oracle.
"""
import numpy as np

from sansqrit.quantum.protocols import boolean_oracle

table = [1, 0, 0, 1, 0, 1, 1, 1]
circuit = boolean_oracle(table)
unitary = circuit.unitary_matrix()

expected = np.zeros((16, 16))
for y in range(2):
    for x in range(8):
        expected[x + 8 * (y ^ table[x]), x + 8 * y] = 1

assert circuit.n_qubits == 4
assert np.allclose(unitary, expected)
print("oracle uses", len(circuit), "gates and matches its truth table")
