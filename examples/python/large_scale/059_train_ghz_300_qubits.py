"""Single amplitudes of a 300-qubit circuit held as a tensor train.

Structure used: a chain of CNOT gates creates bond 2 only.
"""
from sansqrit.quantum.circuit_ir import ghz_circuit
from sansqrit.structures_a29 import Train

n = 300
state = Train.from_circuit(ghz_circuit(n))

assert state.n_qubits == n
assert state.report()["max_bond"] == 2
assert abs(state.entry(2**n - 1) - 2**-0.5) < 1e-10
assert abs(state.entry(2**150)) < 1e-12
assert abs(state.norm() - 1) < 1e-10
print("max bond:", state.report()["max_bond"])
