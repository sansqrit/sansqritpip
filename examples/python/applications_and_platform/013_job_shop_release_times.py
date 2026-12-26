"""Jobs that arrive at different times.

No operation may start before its job is released.
"""
import sansqrit as sq

release = {"job0": 0, "job1": 5, "job2": 2}
r = sq.run("manufacturing.job_shop_scheduling",
           jobs=[[("oven", 4)], [("oven", 2)], [("oven", 3)]], release_times=release)

ops = r.solution["schedule"]
for o in ops:
    assert o["start"] >= release[o["job"]]
# 0-4 job0, 4-7 job2, 7-9 job1 is the shortest possible
assert r.solution["makespan"] == 9
print([(o["job"], o["start"]) for o in sorted(ops, key=lambda o: o["start"])])
