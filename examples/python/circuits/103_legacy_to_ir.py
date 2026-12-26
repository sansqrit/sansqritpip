"""Convert between the short Circuit builder and the typed CircuitIR.
The conversion keeps the operations in both directions.
"""
import numpy as np
from sansqrit import Circuit, CircuitIR

old = Circuit(2).H(0).CNOT(0, 1).Rz(1, 0.3)
ir = CircuitIR.from_legacy(old)
again = ir.to_legacy()

assert [op.name for op in again.operations] == ["H", "CNOT", "Rz"]
assert np.allclose(CircuitIR.from_legacy(again).statevector(), ir.statevector())
assert old.qasm2().count("\n") >= 5
print(old.qasm3())
