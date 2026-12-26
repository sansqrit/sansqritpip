"""CCZ flips the sign of |111> only.
It equals a Toffoli conjugated by Hadamards on the target.
"""
import numpy as np
from sansqrit import CircuitIR

ccz = CircuitIR(3).ccz(0, 1, 2).unitary_matrix()
via = CircuitIR(3).h(2).ccx(0, 1, 2).h(2).unitary_matrix()

assert np.allclose(ccz, np.diag([1] * 7 + [-1]))
assert np.allclose(via, ccz)
print("sign flip on |111> only")
