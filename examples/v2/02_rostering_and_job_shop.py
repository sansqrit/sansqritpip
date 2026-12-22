import sansqrit as sq

roster = sq.functions.staff_rostering(
    staff=["Asha", "Ben", "Chen", "Dara", "Eli"], days=7, shifts=["morning", "evening", "night"],
    demand={"morning": 2, "evening": 1, "night": 1}, unavailable=[("Asha", "d6"), ("Ben", "d7")],
    preferences={("Chen", "d1", "night"): -3, ("Dara", "d2", "morning"): 2}, max_shifts=6)
print(roster.summary())
for person, week in roster.solution["roster"].items():
    print(person, week)

jobs = {"pump": [("cut", 3), ("weld", 2), ("paint", 2)],
        "valve": [("cut", 2), ("paint", 1), ("weld", 4)],
        "frame": [("weld", 4), ("paint", 3)]}
js = sq.functions.job_shop(jobs, due_dates={"valve": 8}, tardiness_weight=1.0)
print(js.summary())
print(js.solution["gantt"])
