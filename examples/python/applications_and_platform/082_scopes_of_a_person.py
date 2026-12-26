"""Which functions a person may use, and in which project.

Every scope source has to allow the job.
"""
from sansqrit.identity_a39 import allows

planner = [(("logistics.*", "optimization.knapsack"), ("north",))]
both = planner + [(("optimization.*",), ("*",))]  # a second limit on top

assert allows(planner, "logistics.vehicle_routing", "north")
assert not allows(planner, "logistics.vehicle_routing", "south")
assert not allows(planner, "health.staff_rostering", "north")
assert allows(planner, "optimization.knapsack", "north")
checks = {f: all(allows([s], f, "north") for s in both)
          for f in ("logistics.vehicle_routing", "optimization.knapsack")}
assert checks == {"logistics.vehicle_routing": False, "optimization.knapsack": True}
print(checks)
