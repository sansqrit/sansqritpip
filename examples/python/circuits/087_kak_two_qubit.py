"""Decompose a two-qubit gate into the fewest CNOTs.
SWAP needs three CNOTs, CZ needs one and a product of local gates none.
"""
import numpy as np
from sansqrit import CircuitIR
from sansqrit.synthesis_a22 import kak_decompose, two_qubit_circuit

swap = CircuitIR(2).swap(0, 1).unitary_matrix()
cz = CircuitIR(2).cz(0, 1).unitary_matrix()
local = CircuitIR(2).h(0).t(1).unitary_matrix()

assert [kak_decompose(u).cnots for u in (swap, cz, local)] == [3, 1, 0]
circuit, report = two_qubit_circuit(swap)
assert circuit.count_ops().get("CNOT", 0) == 3
assert np.allclose(circuit.unitary_matrix(), swap)
print("CNOT costs 3, 1, 0")
