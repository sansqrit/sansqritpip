"""Using the X-Z correlation of Y errors helps the decoder.

The same depolarizing samples are decoded jointly and as two independent problems.
"""
from sansqrit.qec_a22 import correlated_comparison, rotated_surface

result = correlated_comparison(rotated_surface(3), 0.1, shots=1500, seed=1)
assert result["joint"]["logical_errors"] < result["separate"]["logical_errors"]
assert result["joint"]["logical_errors"] - result["separate"]["logical_errors"] == (
    result["only_joint_failed"] - result["only_separate_failed"])
print("joint:", result["joint"]["logical_error_rate"], "separate:", result["separate"]["logical_error_rate"])
