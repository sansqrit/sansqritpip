"""Keeping only the needed columns and hiding identifiers per tenant.

The same person gets the same pseudonym inside a tenant, another outside it.
"""
import sansqrit as sq

ws = sq.Workspace("ws.db", b"made-up workspace key 32 bytes!!")
north, south = (ws.sign_in(ws.add_actor(t, "ana", ["planner"])) for t in ("north", "south"))
rows = [{"patient": "P-001", "ward": 4, "phone": "000-0000"},
        {"patient": "P-001", "ward": 5, "phone": "000-0000"},
        {"patient": "P-002", "ward": 4, "phone": "111-1111"}]

clean, report = north.minimise(rows, keep=["ward"], pseudonymise=["patient"])
other, _ = south.minimise(rows, keep=["ward"], pseudonymise=["patient"])

assert report["dropped"] == ["phone"] and report["rows"] == 3
assert clean[0]["patient"] == clean[1]["patient"] != clean[2]["patient"]
assert "P-00" not in str(clean)
assert clean[0]["patient"] != other[0]["patient"]
assert [r["ward"] for r in clean] == [4, 5, 4]
print(clean)
