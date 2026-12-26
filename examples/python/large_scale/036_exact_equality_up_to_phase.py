"""Two circuits that differ only by a global phase.

Structure used: Y equals i X Z; the factor i is found exactly.
"""
import numpy as np
from sansqrit.exact_a31 import exactly_equal
from sansqrit.quantum.circuit_ir import CircuitIR

y = CircuitIR(1).y(0)
zx = CircuitIR(1).z(0).x(0)

assert not exactly_equal(y, zx)
assert exactly_equal(y, zx, up_to_phase=True)
assert not exactly_equal(y, CircuitIR(1).x(0), up_to_phase=True)
assert np.allclose(y.unitary_matrix(), 1j * zx.unitary_matrix())
print("equal up to the phase i")
