"""A table written with its schema and checksum, then altered.

Types survive the round trip, and a changed value is noticed.
"""
import datetime as dt
import sqlite3
from contextlib import closing

import sansqrit as sq
from sansqrit.errors import ValidationError

rows = [{"day": dt.date(2026, 3, 1), "open": True, "visitors": 41},
        {"day": dt.date(2026, 3, 2), "open": False, "visitors": 0}]
record = sq.write_sql(rows, "museum.db", "visits", source="made-up gate counter")
back = sq.read_sql("museum.db", "visits")

assert back["rows"] == rows
assert back["provenance"]["sha256"] == record["sha256"]

with closing(sqlite3.connect("museum.db")) as db, db:
    db.execute("UPDATE visits SET visitors = 4100 WHERE visitors = 41")
try:
    sq.read_sql("museum.db", "visits")
except ValidationError as exc:
    message = exc.message
else:
    raise AssertionError("an altered table was accepted")
assert "changed" in message
print(message)
