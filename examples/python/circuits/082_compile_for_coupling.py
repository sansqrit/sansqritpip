"""Compile for a device where only neighbouring qubits can interact.
Every two-qubit gate of the result lies on the line 0-1-2-3.
"""
from sansqrit import CircuitIR, CompilerTarget, compile_circuit
from sansqrit.quantum.simulator import equivalent

line = ((0, 1), (1, 2), (2, 3))
c = CircuitIR(4).h(0).cx(0, 3).cx(3, 1)
compiled = compile_circuit(c, target=CompilerTarget(coupling=line), verify=True)

pairs = [tuple(sorted(i.qubits)) for i in compiled.circuit if len(i.qubits) == 2]
assert all(p in line for p in pairs)
assert equivalent(compiled.circuit, c)
print(len(c), "->", len(compiled.circuit), "gates")
