"""Low-density parity-check codes with many logical qubits.

The published [[72,12,6]] and [[144,12,12]] codes come out with the stated sizes and weight-six checks.
"""
from sansqrit.qec_a22 import distance_bound, gross_family

small = gross_family("72")
large = gross_family("144")
assert (small.n, small.k) == (72, 12)
assert (large.n, large.k) == (144, 12)
assert small.parameters()["largest_check"] == 6
bound = distance_bound(small, trials=40, seed=1)
assert bound["upper_bound"] == 6 and bound["exact"] is False
print("distance at most", bound["upper_bound"])
