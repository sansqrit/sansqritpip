"""A Toffoli and a CNOT make a reversible half adder.
The sum and carry bits are compared with ordinary integer addition.
"""
from sansqrit import CircuitIR

for a in (0, 1):
    for b in (0, 1):
        c = CircuitIR(3)
        if a:
            c.x(0)
        if b:
            c.x(1)
        c.ccx(0, 1, 2).cx(0, 1)
        (bits,), = [list(c.probabilities())]
        carry, total = int(bits[0]), int(bits[1])
        assert 2 * carry + total == a + b
print("half adder agrees with a + b")
