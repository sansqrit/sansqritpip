"""Fair rostering: nobody gets many more shifts than anybody else.

The spread of shift counts is counted directly from the assignments.
"""
from collections import Counter

import sansqrit as sq

staff = ["gil", "hana", "ivo"]
r = sq.run("health.staff_rostering", staff=staff, days=6, shifts=["day"], demand=1,
           fairness_weight=5.0, max_shifts=6)

counts = Counter(a[0] for a in r.solution["assignments"])
assert sum(counts.values()) == 6
assert [counts[p] for p in staff] == [2, 2, 2]
assert r.solution["score_breakdown"]["spread"] == 0
print(dict(counts))
