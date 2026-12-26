"""Asking the roadmap catalog what really exists.

A missing feature raises an error instead of pretending.
"""
from collections import Counter

import sansqrit as sq
from sansqrit.errors import FeatureNotAvailableError

rows = sq.catalog.rows()
summary = sq.catalog.summary()
counts = Counter(r["status"] for r in rows)
routing = sq.catalog.get("IND-065")

absent = next(r["id"] for r in rows if r["status"] == "not_available")
try:
    sq.catalog.require(absent)
except FeatureNotAvailableError as exc:
    missing = exc.message
assert routing["status"] == "available"
assert sq.catalog.require("IND-065")
assert summary["rows"] + summary["gaps"] == len(rows)
for status, total in counts.items():
    assert summary["by_status"].get(status, 0) + summary["gaps_by_status"].get(status, 0) == total
assert absent in missing and "not available" in missing
print(dict(counts))
