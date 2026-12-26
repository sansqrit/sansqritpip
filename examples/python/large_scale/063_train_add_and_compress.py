"""Add two basis states of 100 qubits and compare with the GHZ circuit.

Structure used: the sum of two product states has bond 2.
"""
from sansqrit.quantum.circuit_ir import CircuitIR, ghz_circuit
from sansqrit.structures_a29 import Train

n = 100
zeros = Train.from_circuit(CircuitIR(n))
flip = CircuitIR(n)
for q in range(n):
    flip.x(q)
ones = Train.from_circuit(flip)
total = zeros.add(ones).scale(2**-0.5).compress()
ghz = Train.from_circuit(ghz_circuit(n))

assert total.report()["max_bond"] == 2
assert abs(total.fidelity(ghz) - 1) < 1e-9
assert abs(zeros.overlap(ones)) < 1e-12
print("fidelity with GHZ: 1")
