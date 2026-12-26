"""A data clean-up written as JSON steps that can be run again.

The stored plan gives the same rows as the original one.
"""
from sansqrit.data_flows import TransformPlan
from sansqrit.errors import ValidationError

plan = TransformPlan((
    {"op": "filter_equal", "field": "site", "value": "north"},
    {"op": "fill", "field": "km", "value": 0},
    {"op": "scale", "field": "km", "factor": 1.609344},
    {"op": "rename", "mapping": {"km": "distance_km"}},
    {"op": "select", "fields": ["trip", "distance_km"]},
))
raw = [{"trip": 1, "site": "north", "km": 10}, {"trip": 2, "site": "south", "km": 4},
       {"trip": 3, "site": "north", "km": None}]
again = TransformPlan.from_json(plan.to_json())
out = plan.apply(raw)

assert out == again.apply(raw)
assert [r["trip"] for r in out] == [1, 3]
assert abs(out[0]["distance_km"] - 16.09344) < 1e-9 and out[1]["distance_km"] == 0
assert raw[0]["km"] == 10  # the input is left as it was
try:
    TransformPlan(({"op": "shell"},)).apply(raw)
except ValidationError:
    pass
else:
    raise AssertionError("an unknown step was run")
print(out)
