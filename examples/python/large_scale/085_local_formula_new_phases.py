"""One prepared formula, many phase values; a changed pattern is refused.

Structure used: a diagonal two-qubit gate inside 400 wires.
"""
import cmath
import numpy as np
from sansqrit.errors import ValidationError
from sansqrit.matrix_engine import MatrixEngine

formula = MatrixEngine().local_formula(400, [3, 300], np.eye(4))
index = (1 << 3) | (1 << 300)
phases = [formula.evaluate({index: 1}, np.diag([1, 1, 1, cmath.exp(1j * t)]))[index] for t in (0.1, 1.0, 3.0)]
try:
    formula.evaluate({index: 1}, np.eye(4)[::-1])
    accepted = True
except ValidationError:
    accepted = False

assert np.allclose(phases, np.exp(1j * np.array([0.1, 1.0, 3.0])))
assert not accepted
print("three phases bound to one formula")
