"""Limit: a bond that is too small changes the state, and the engine says so.

Bond 1 cannot hold an entangled pair.
"""
from sansqrit.mps import MPSEngine

small = MPSEngine(2, max_bond_dim=1, seed=1)
small.H(0)
small.CNOT(0, 1)
enough = MPSEngine(2, max_bond_dim=2, seed=1)
enough.H(0)
enough.CNOT(0, 1)

assert small.dropped_cuts >= 1
assert abs(small.dropped_weight - 0.5) < 1e-9
assert enough.dropped_cuts == 0
print("weight lost at bond 1:", round(small.dropped_weight, 3))
