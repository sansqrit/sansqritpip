"""A local event log that is read exactly once, even after a restart.

Appending the same events again adds nothing.
"""
import sansqrit as sq
from sansqrit.durable_events import apply_cdc

batch = [("c1", {"op": "upsert", "id": 1, "row": {"seat": "A"}}),
         ("c2", {"op": "upsert", "id": 2, "row": {"seat": "B"}}),
         ("c3", {"op": "delete", "id": 1})]
log = sq.EventLog("events.db")
added, repeated = log.append(batch), log.append(batch)
first = log.consume("seating", apply_cdc, initial={})

restarted = sq.EventLog("events.db")
restarted.append([("c4", {"op": "upsert", "id": 3, "row": {"seat": "C"}})])
second = restarted.consume("seating", apply_cdc)

assert (added, repeated) == (3, 0)
assert first["processed"] == 3 and second["processed"] == 1
assert sorted(r["seat"] for r in second["state"].values()) == ["B", "C"]
assert restarted.checkpoint("seating")["sequence"] == 4
print(second["state"])
