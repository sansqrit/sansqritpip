"""Inputs with tuple keys travel through JSON and back unchanged.

The roster preferences decoded from JSON solve to the same result.
"""
import json

import sansqrit as sq
from sansqrit.contract_a39 import decode_inputs, encode_inputs

inputs = {"staff": ["ana", "bo"], "days": 1, "shifts": ["am", "pm"], "demand": 1,
          "preferences": {("ana", "d1", "pm"): 2.0, ("bo", "d1", "am"): 1.0}}
wire = json.dumps(encode_inputs(inputs))
decoded = decode_inputs("health.staff_rostering", json.loads(wire))
result = sq.run("health.staff_rostering", **decoded)

assert decoded["preferences"] == inputs["preferences"]
assert result.solution["roster"]["ana"]["d1"] == "pm"
assert result.solution["roster"]["bo"]["d1"] == "am"
assert result.solution["score_breakdown"]["preference_score"] == 3.0
print(wire)
