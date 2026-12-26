"""The energy of the all-zero state under a 60-spin Ising chain.

Structure used: a nearest-neighbour operator has a constant bond dimension.
"""
from sansqrit.quantum.circuit_ir import CircuitIR
from sansqrit.structures_a29 import Train

n = 60
terms = [(-1.0, {q: "Z", q + 1: "Z"}) for q in range(n - 1)]
hamiltonian = Train.from_terms(n, terms)
zeros = Train.from_circuit(CircuitIR(n))
energy = hamiltonian.expectation(zeros)

assert abs(energy - (-(n - 1))) < 1e-8
assert hamiltonian.report()["max_bond"] <= 3
print("energy:", round(energy.real), "bond:", hamiltonian.report()["max_bond"])
