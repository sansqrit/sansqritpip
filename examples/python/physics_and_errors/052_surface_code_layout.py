"""Stabilizer counts and commutation on rotated surface-code patches.

A distance-d patch has d^2 - 1 checks, and every X check overlaps every Z check an even number of times.
"""
from sansqrit.qec import SurfaceCodeLattice

for d in (3, 5, 7, 9):
    checks = [s.split() for s in SurfaceCodeLattice(d).stabilizers()]
    x = [{int(t[1:]) for t in c} for c in checks if c[0][0] == "X"]
    z = [{int(t[1:]) for t in c} for c in checks if c[0][0] == "Z"]
    assert len(x) == len(z) == (d * d - 1) // 2
    assert all(len(a & b) % 2 == 0 for a in x for b in z)
    assert {len(c) for c in x + z} == {2, 4}
    print(d, len(checks))
