"""Teleportation with the measurements deferred.

Controlled gates replace the classical corrections; Bob's reduced state equals the input.
"""
import numpy as np

from sansqrit.quantum import CircuitIR
from sansqrit.quantum.information import fidelity, partial_trace

c = CircuitIR(3)
c.u(1.2, 0.7, -0.4, 0)
message = c.statevector()[:2].copy()
c.h(1).cx(1, 2).cx(0, 1).h(0)
c.cx(1, 2).cz(0, 2)
bob = partial_trace(c.statevector(), [2])

assert np.isclose(fidelity(bob, message), 1.0)
assert np.allclose(bob, np.outer(message, message.conj()))
print("Bob's qubit fidelity: %.6f" % fidelity(bob, message))
