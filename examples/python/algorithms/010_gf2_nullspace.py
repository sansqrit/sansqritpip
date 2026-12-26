"""Solve the linear equations of Simon's algorithm by hand.

The equations y.s = 0 (mod 2) are given as integers and every solution is checked by brute force.
"""
from sansqrit.quantum.textbook import gf2_nullspace

equations = [0b0110, 0b1011, 0b0101]
n = 4
basis = gf2_nullspace(equations, n)


def orthogonal(y, s):
    return bin(y & s).count("1") % 2 == 0


brute = [s for s in range(2**n) if all(orthogonal(y, s) for y in equations)]
span = {0}
for vector in basis:
    span |= {v ^ vector for v in span}

assert sorted(span) == brute
assert len(basis) == 1
print("hidden period:", format(basis[0], "04b"))
