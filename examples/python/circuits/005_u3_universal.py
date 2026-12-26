"""The U gate reproduces H, X and Ry with three angles.
These are the standard OpenQASM u3 parameter choices.
"""
import numpy as np
from sansqrit import CircuitIR

def u(theta, phi, lam):
    return CircuitIR(1).u(theta, phi, lam, 0).unitary_matrix()

assert np.allclose(u(np.pi / 2, 0, np.pi), np.array([[1, 1], [1, -1]]) / np.sqrt(2))
assert np.allclose(u(np.pi, 0, np.pi), [[0, 1], [1, 0]])
assert np.allclose(u(0.7, 0, 0), CircuitIR(1).ry(0.7, 0).unitary_matrix())
print("u3 covers H, X and Ry")
