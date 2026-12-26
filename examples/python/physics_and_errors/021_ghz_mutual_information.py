"""Mutual information in a GHZ state.

Any two qubits share exactly one classical bit, while one qubit against the rest shares two.
"""
from sansqrit.quantum.circuit_ir import ghz_circuit
from sansqrit.quantum.information import mutual_information

state = ghz_circuit(4).statevector()
pair = mutual_information(state, (0,), (1,))
split = mutual_information(state, (0,), (1, 2, 3))
assert abs(pair - 1) < 1e-9
assert abs(split - 2) < 1e-9
print("pair:", round(float(pair), 3), "bipartition:", round(float(split), 3))
