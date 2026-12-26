"""The gateway's input check names the exact place that is wrong.

Unknown fields, wrong types and oversized inputs never reach a solver.
"""
from sansqrit.contract_a39 import check_inputs
from sansqrit.errors import ResourceLimitExceeded, ValidationError

good = {"values": [1, 2], "weights": [1, 1], "capacity": 1}
check_inputs("optimization.knapsack", good)

places = []
for bad in ({**good, "values": [1, "2"]}, {**good, "shell": "rm"}, {"values": [1]},
            {**good, "values": [float("nan")]}):
    try:
        check_inputs("optimization.knapsack", bad)
    except ValidationError as exc:
        places.append(exc.message)
try:
    check_inputs("optimization.knapsack", {**good, "values": [1] * 300_000})
except ResourceLimitExceeded as exc:
    places.append(exc.message)

assert len(places) == 5
assert "values[1]" in places[0]
assert "shell" in places[1]
assert "weights" in places[2] or "capacity" in places[2]
assert "finite" in places[3]
print("\n".join(places))
