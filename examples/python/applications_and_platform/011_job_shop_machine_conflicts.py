"""Job shop scheduling with order and machine rules.

Precedence, overlaps and the makespan are checked from the schedule itself.
"""
import sansqrit as sq

jobs = [[("saw", 3), ("drill", 2)], [("drill", 4), ("saw", 1)], [("saw", 2), ("drill", 1)]]
r = sq.run("manufacturing.job_shop_scheduling", jobs=jobs)
ops = r.solution["schedule"]

assert len(ops) == 6
for machine in ("saw", "drill"):
    used = sorted((o["start"], o["end"]) for o in ops if o["machine"] == machine)
    assert all(a[1] <= b[0] for a, b in zip(used, used[1:]))
for job in {o["job"] for o in ops}:
    first, second = sorted((o for o in ops if o["job"] == job), key=lambda o: o["op"])
    assert first["end"] <= second["start"]
assert r.solution["makespan"] == max(o["end"] for o in ops)
assert r.solution["makespan"] >= 7  # the drill alone needs 2 + 4 + 1
print("makespan", r.solution["makespan"])
