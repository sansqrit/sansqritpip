"""Invert a circuit to uncompute it.
Running the circuit and then its inverse returns the all-zero state.
"""
import numpy as np
from sansqrit import CircuitIR

c = CircuitIR(3).h(0).t(0).cx(0, 1).u(0.3, 1.2, -0.4, 2).crx(0.9, 2, 0).s(1).sx(2)
back = c.inverse()
both = c.copy().compose(back)

assert len(back) == len(c)
assert np.allclose(back.unitary_matrix(), c.unitary_matrix().conj().T)
assert np.isclose(abs(both.statevector()[0]), 1.0)
print("uncomputed")
