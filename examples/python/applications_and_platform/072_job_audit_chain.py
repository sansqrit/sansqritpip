"""The job store keeps a hash-chained audit log.

Editing one past entry in the database breaks the chain.
"""
import sqlite3
from contextlib import closing

from sansqrit.jobs import StateStore

state = StateStore("audit.db")
state.audit("export.requested", subject="report-7", actor="ana", detail={"rows": 120})
state.audit("export.approved", subject="report-7", actor="bo")
state.audit("export.done", subject="report-7", actor="ana")
before = state.verify_audit_chain()

with closing(sqlite3.connect("audit.db")) as db, db:
    db.execute("UPDATE audit SET actor = 'ana' WHERE action = 'export.approved'")
after = state.verify_audit_chain()

log = state.audit_log()
assert before is True and after is False
assert [e["action"] for e in log] == ["export.done", "export.approved", "export.requested"]
assert log[0]["prev_hash"] == log[1]["hash"]
print("intact before:", before, "after edit:", after)
state.close()
