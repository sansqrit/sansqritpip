"""Saving a result as an evidence pack that a reviewer can read.

The file holds the input hash, and writing outside the folder is refused.
"""
from pathlib import Path

import sansqrit as sq
from sansqrit.errors import SecurityError

r = sq.run("optimization.linear_program", c=[2, 3], A_ub=[[1, 1]], b_ub=[5], sense="max")
sq.save_evidence_pack(r, "evidence.md")
page = Path("evidence.md").read_text(encoding="utf-8")

try:
    sq.save_evidence_pack(r, "../outside.md")
except SecurityError:
    refused = True
else:
    refused = False

assert r.passport.input_hash[:16] in page
assert "optimization.linear_program" in page
assert r.passport.solver in page
assert refused and not Path("../outside.md").exists()
print(len(page), "characters written")
