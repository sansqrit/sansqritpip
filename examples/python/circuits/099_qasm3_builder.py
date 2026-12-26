"""Write OpenQASM 3 by hand with the builder class, using the standard library gate names.
The text contains a measurement and an if block, ready for another toolchain.
"""
from sansqrit.qasm import Qasm3Builder

b = Qasm3Builder(2, 1)
b.gate("h", [0]).gate("cx", [0, 1]).barrier([0, 1])
b.measure(0, 0).if_bit(0, 1, "x q[1];").reset(0)
text = b.text()

assert "OPENQASM 3" in text
for piece in ("h q[0];", "cx q[0]", "measure q[0]", "if", "reset q[0];"):
    assert piece in text, piece
print(text)
