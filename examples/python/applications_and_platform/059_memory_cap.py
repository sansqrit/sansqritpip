"""A memory cap refuses a model before it is solved.

The plan already says how many bytes would be needed.
"""
import sansqrit as sq
from sansqrit.errors import ResourceLimitExceeded

job = {"values": list(range(40)), "weights": [3] * 40, "capacity": 30}
need = sq.plan("optimization.knapsack", **job).resources.memory_bytes
assert need > 1000

try:
    sq.run("optimization.knapsack", max_memory_bytes=1000, **job)
except ResourceLimitExceeded as exc:
    code = exc.code
else:
    raise AssertionError("the memory cap was ignored")

result = sq.run("optimization.knapsack", max_memory_bytes=need * 10, **job)
assert code == "SQ-400"
assert result.objective == sum(range(30, 40))
print(code, "needed", need, "bytes")
