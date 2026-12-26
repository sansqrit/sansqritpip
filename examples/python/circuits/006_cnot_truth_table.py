"""CNOT acts as reversible XOR on basis states.
All four inputs are prepared and the output bit strings are compared with XOR.
"""
from sansqrit import CircuitIR

for a in (0, 1):
    for b in (0, 1):
        c = CircuitIR(2)
        if a:
            c.x(0)
        if b:
            c.x(1)
        c.cx(0, 1)
        # bit strings read qubit 1 then qubit 0
        assert c.probabilities() == {f"{a ^ b}{a}": 1.0}
print("target = a XOR b")
