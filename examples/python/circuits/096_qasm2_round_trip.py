"""Export to OpenQASM 2 and import it again.
The imported circuit has the same unitary.
"""
import numpy as np
from sansqrit import CircuitIR

c = CircuitIR(3).h(0).cx(0, 1).rz(0.5, 2).ccx(0, 1, 2).swap(0, 2).sdg(1)
text = c.to_qasm2()
back = CircuitIR.from_qasm(text)

assert text.startswith("OPENQASM 2.0;")
assert np.allclose(back.unitary_matrix(), c.unitary_matrix())
print(text)
