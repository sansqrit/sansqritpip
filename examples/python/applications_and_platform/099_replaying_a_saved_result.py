"""Re-running a saved result to show that it can be reproduced.

A result whose stored objective was altered does not replay.
"""
import json
from pathlib import Path

import sansqrit as sq

r = sq.run("optimization.maxcut", edges=[[0, 1], [1, 2], [2, 3], [3, 0], [0, 2]], n_nodes=4, seed=2)
Path("result.json").write_text(r.to_json(), encoding="utf-8")
saved = json.loads(Path("result.json").read_text(encoding="utf-8"))

again = sq.replay(saved)
saved["objective"] = r.objective + 1
forged = sq.replay(saved)

assert again["reproduced"]
assert again["original_objective"] == again["replayed_objective"] == 4
assert not forged["reproduced"]
assert forged["replayed_objective"] == 4
print(again["reproduced"], forged["reproduced"])
