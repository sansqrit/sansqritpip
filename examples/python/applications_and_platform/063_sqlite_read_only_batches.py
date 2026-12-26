"""Reading a SQLite table in batches, read-only and column-limited.

Writes and columns outside the allow list are refused.
"""
import sqlite3
from contextlib import closing

from sansqrit.data_flows import sqlite_batches

with closing(sqlite3.connect("shop.db")) as db, db:
    db.execute("CREATE TABLE stock (item TEXT, units INTEGER, supplier_note TEXT)")
    db.executemany("INSERT INTO stock VALUES (?,?,?)",
                   [(f"part{i}", i * 3, "internal") for i in range(7)])

allow = {"stock": ["item", "units"]}
batches = list(sqlite_batches("shop.db", "SELECT item, units FROM stock WHERE units >= ?", (6,),
                              batch_size=2, allowed_columns=allow))
refused = []
for query in ("SELECT supplier_note FROM stock", "DELETE FROM stock"):
    try:
        list(sqlite_batches("shop.db", query, allowed_columns=allow))
    except sqlite3.DatabaseError as exc:
        refused.append(str(exc))

assert [len(b) for b in batches] == [2, 2, 1]
assert sum(row["units"] for b in batches for row in b) == sum(i * 3 for i in range(2, 7))
assert len(refused) == 2
with closing(sqlite3.connect("shop.db")) as db:
    assert db.execute("SELECT COUNT(*) FROM stock").fetchone()[0] == 7
print(refused)
