"""Print a text listing of a circuit.
The drawing has a header line and then one row for each instruction, in program order.
"""
from sansqrit import CircuitIR

c = CircuitIR(3, 3).h(0).cx(0, 1).rz(0.25, 2).ccx(0, 1, 2).measure_all()
text = c.draw()

assert "3 qubits, 3 clbits" in text
assert all(name in text for name in ("H", "CNOT", "Rz", "Toffoli", "measure"))
assert len(text.splitlines()) == 1 + len(c)
print(text)
