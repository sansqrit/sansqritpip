"""Solving a knapsack through the command line's Python entry point.

The JSON printed by the CLI is parsed and checked.
"""
import contextlib
import io
import json

from sansqrit.cli import main

out = io.StringIO()
with contextlib.redirect_stdout(out):
    code = main(["solve", "optimization.knapsack",
                 "--input", json.dumps({"values": [6, 5, 4], "weights": [5, 4, 3], "capacity": 7}),
                 "--json"])

assert code == 0
answer = json.loads(out.getvalue())
assert answer["objective"] == 9
assert answer["feasible"] is True
assert answer["passport"]["data_egress"].startswith("none")
print(answer["solution"]["selected"])
