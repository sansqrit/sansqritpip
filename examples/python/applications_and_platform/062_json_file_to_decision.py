"""A decision taken from a JSON file, traced back to the file's content.

The same content gives the same snapshot identifier.
"""
import json
from pathlib import Path

import sansqrit as sq
from sansqrit.data_io import load_table, snapshot_id

items = [{"name": "pump", "value": 9, "kg": 6}, {"name": "hose", "value": 5, "kg": 3},
         {"name": "valve", "value": 6, "kg": 4}]
Path("items.json").write_text(json.dumps(items), encoding="utf-8")
rows = load_table("items.json")
r = sq.run("optimization.knapsack", values=[x["value"] for x in rows],
           weights=[x["kg"] for x in rows], capacity=7, names=[x["name"] for x in rows])

assert sorted(r.solution["selected"]) == ["hose", "valve"]
assert r.objective == 11
assert snapshot_id(rows) == snapshot_id(items)
assert snapshot_id(rows) != snapshot_id(items[:2])
print(r.solution["selected"], snapshot_id(rows)[:12])
