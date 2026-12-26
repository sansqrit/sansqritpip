"""Rostering that respects who prefers which shift.

The assigned preference score is recomputed from the returned roster.
"""
import sansqrit as sq

prefs = {("eli", "d1", "early"): 3.0, ("fay", "d1", "late"): 3.0,
         ("eli", "d2", "late"): 2.0, ("fay", "d2", "early"): 2.0}
r = sq.run("health.staff_rostering", staff=["eli", "fay"], days=2, shifts=["early", "late"],
           demand=1, preferences=prefs, forbidden_sequences=[])

score = sum(v for (p, d, s), v in prefs.items() if r.solution["roster"][p][d] == s)
assert score == 10.0
assert r.solution["score_breakdown"]["preference_score"] == 10.0
assert r.solution["score_breakdown"]["unmet_preferences"] in (0, [])
print(r.solution["assignments"])
