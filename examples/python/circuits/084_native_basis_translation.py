"""Translate to a native gate set of Rz, SX and CNOT.
Only those gates remain and the matrix is unchanged up to phase.
"""
from sansqrit import CircuitIR, translate_basis
from sansqrit.quantum.simulator import equivalent

c = CircuitIR(2).h(0).u(0.5, 0.2, 0.9, 1).cz(0, 1).ry(1.1, 0)
native, report = translate_basis(c, "superconducting-cx")

assert {i.name for i in native} <= {"Rz", "SX", "X", "CNOT"}
assert equivalent(native, c)
print(native.count_ops())
