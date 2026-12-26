"""A distance-3 code turns error p into roughly p^2.

The exact coset decoder gains two orders of magnitude when the physical rate drops tenfold.
"""
from sansqrit.qec_a14 import degenerate_decoder

high = degenerate_decoder("five_qubit", 0.01)
low = degenerate_decoder("five_qubit", 0.001)
assert high["syndromes"] == 16 and high["enumerated_errors"] == 4 ** 5
assert high["failure_probability"] < 0.01
ratio = high["failure_probability"] / low["failure_probability"]
assert 90 < ratio < 105
assert degenerate_decoder("five_qubit", 0.0)["failure_probability"] == 0
print("improvement:", round(ratio, 1))
