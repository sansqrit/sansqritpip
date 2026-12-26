"""A four-controlled NOT fires only when every control is 1.
All sixteen control patterns are checked.
"""
from sansqrit import CircuitIR

for pattern in range(16):
    c = CircuitIR(5)
    for q in range(4):
        if pattern >> q & 1:
            c.x(q)
    c.mcx([0, 1, 2, 3], 4)
    (bits,) = c.probabilities()
    assert bits[0] == ("1" if pattern == 15 else "0")
print("target flips for pattern 1111 only")
