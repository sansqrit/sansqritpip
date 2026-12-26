"""Merge phases in a CNOT and Rz circuit with a phase polynomial.
Rotations on equal parities add up.
"""
import numpy as np
from sansqrit import CircuitIR
from sansqrit.compiler_a8 import extract_phase_polynomial, synthesize_phase_polynomial

c = CircuitIR(2).cx(0, 1).rz(0.2, 1).cx(0, 1).rz(0.4, 0).cx(0, 1).rz(0.3, 1).cx(0, 1)
poly = extract_phase_polynomial(c)
angles = dict(poly.phases)
out = synthesize_phase_polynomial(poly)

assert np.isclose(angles[0b11] % (2 * np.pi), 0.5)
assert np.allclose(out.unitary_matrix(), c.unitary_matrix())
print(len(c), "->", len(out), "gates")
