"""Export a QFT to OpenQASM 3 and import it again.

The parsed circuit implements the same unitary, including the controlled phases and swaps.
"""
import numpy as np

from sansqrit.quantum import circuit_to_qasm3, parse_qasm, qft_circuit

original = qft_circuit(4)
text = circuit_to_qasm3(original)
parsed = parse_qasm(text)

assert text.startswith("OPENQASM 3")
assert parsed.n_qubits == 4
assert np.allclose(parsed.unitary_matrix(), original.unitary_matrix())
print(len(text.splitlines()), "lines of OpenQASM 3 round-trip exactly")
