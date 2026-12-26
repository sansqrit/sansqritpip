"""Recognise Clifford circuits, which can be simulated efficiently.
A single T gate takes a circuit outside the Clifford group.
"""
from sansqrit import Circuit
from sansqrit.optimizer import is_clifford_circuit, is_clifford_operation

clifford = Circuit(2).H(0).S(1).CNOT(0, 1).CZ(1, 0)
magic = Circuit(2).H(0).T(0)

assert is_clifford_circuit(clifford.operations)
assert not is_clifford_circuit(magic.operations)
assert [is_clifford_operation(op) for op in magic.operations] == [True, False]
print("T is not Clifford")
