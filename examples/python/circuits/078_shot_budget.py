"""Work out how many shots a target precision needs.
Matches the Hoeffding bound n = (b-a)^2 ln(2/delta) / (2 eps^2) for a value in [-1, 1].
"""
import math
from sansqrit.estimate_a24 import shot_budget

for precision in (0.02, 0.01):
    report = shot_budget(precision, failure_probability=0.05)
    expected = math.ceil(4 * math.log(2 / 0.05) / (2 * precision**2))
    assert report["rule"] == "Hoeffding" and report["shots"] == expected
    print(precision, report["shots"])
