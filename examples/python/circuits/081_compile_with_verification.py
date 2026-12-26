"""Compile a circuit and have the compiler verify the result exactly.
Redundant gates disappear and the manifest records the check.
"""
import numpy as np
from sansqrit import CircuitIR, compile_circuit

c = CircuitIR(3).h(0).h(0).t(1).tdg(1).cx(0, 2).rz(0.2, 2).rz(0.3, 2)
compiled = compile_circuit(c, verify=True)

assert len(compiled.circuit) < len(c)
assert compiled.manifest()["verification"] == "exact_unitary"
assert np.allclose(compiled.circuit.unitary_matrix(), c.unitary_matrix())
print(compiled.circuit.draw())
