"""Drafting a model from short sentences, with every assumption listed.

Rules that contradict each other are refused, not guessed around.
"""
from sansqrit.drafting_a42 import draft_problem

draft = draft_problem("""
maximize 3 chairs + 5 tables
chairs + 2 tables at most 40
chairs between 0 and 20
tables is a whole number
""")
clash = draft_problem("minimize 2 x\nx at least 5\nx at most 3")

p = draft["problem"]
assert draft["status"] == "drafted"
assert p.sense == "max" and p.check({"chairs": 20, "tables": 10}).feasible
assert not p.check({"chairs": 20, "tables": 11}).feasible
assert not p.check({"chairs": 0, "tables": 1.5}).feasible
assert any("chairs" in a for a in draft["assumptions"])
assert clash["status"] == "rejected" and clash["problem"] is None
print(draft["assumptions"], "|", clash["reasons"][0])
