"""Totals per minute from events that arrive out of order.

Repeats are counted once, and events behind the watermark are refused.
"""
from sansqrit.data_flows import EventWindows
from sansqrit.errors import ValidationError

w = EventWindows(60)
events = [("e1", 5, 2.0), ("e3", 70, 5.0), ("e2", 40, 4.0), ("e1", 5, 2.0), ("e4", 119, 1.0)]
added = [w.add(i, t, v, group="gate") for i, t, v in events]
first = w.advance(60)

assert added == [True, True, True, False, True]
assert first == [{"start": 0, "end": 60, "group": "gate", "count": 2, "sum": 6.0, "mean": 3.0}]
try:
    w.add("late", 30, 9.0, group="gate")
except ValidationError:
    late = "refused"
else:
    late = "taken"
second = w.advance(180)
assert late == "refused"
assert second[0]["count"] == 2 and second[0]["sum"] == 6.0
print(first + second)
