"""Staff rostering with unavailable days and no night-then-morning shifts.

The roster is checked rule by rule, independently of the solver.
"""
import sansqrit as sq

staff = ["ana", "bo", "cy", "di"]
r = sq.run("health.staff_rostering", staff=staff, days=4, shifts=["morning", "night"],
           demand=1, unavailable=[("ana", "d1", "morning"), ("ana", "d1", "night"), ("bo", "d3", "night")])

roster = r.solution["roster"]
days = ["d1", "d2", "d3", "d4"]
for day in days:
    worked = [roster[p][day] for p in staff if roster[p][day]]
    assert sorted(worked) == ["morning", "night"]
assert roster["ana"]["d1"] is None
assert roster["bo"]["d3"] != "night"
for p in staff:
    for today, tomorrow in zip(days, days[1:]):
        assert not (roster[p][today] == "night" and roster[p][tomorrow] == "morning")
print(roster)
