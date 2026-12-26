"""A planner proposes a change; another person approves; an operator writes it.

Applying twice writes once, and nobody can approve alone.
"""
import json
from pathlib import Path

import sansqrit as sq
from sansqrit.errors import SecurityError
from sansqrit.governance_a25 import FileTarget

ws = sq.Workspace("workspace.db", bytes(range(32)), targets={"erp": FileTarget("outbox")})
people = {name: ws.sign_in(ws.add_actor("depot", name, [role]))
          for name, role in (("pia", "planner"), ("rex", "reviewer"), ("oli", "operator"))}
run = people["pia"].run("optimization.knapsack",
                        {"values": [5, 4], "weights": [3, 2], "capacity": 3}, keep_days=1)
rows = [{"load": i} for i in run["solution"]["selected"]]
change = people["pia"].request_change(run["id"], "erp", rows)

refused = 0
for action in (lambda: people["oli"].apply(change), lambda: people["pia"].approve(change, "looks fine")):
    try:
        action()
    except SecurityError:
        refused += 1
people["rex"].approve(change, "checked the load")
first, second = people["oli"].apply(change), people["oli"].apply(change)

files = list(Path("outbox").glob("*.json"))
assert refused == 2 and run["feasible"]
assert first["written_now"] and not second["written_now"]
assert len(files) == 1 and json.loads(files[0].read_text(encoding="utf-8")) == rows
print(rows, "written once")
