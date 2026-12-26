"""Reading a messy CSV file against a schema.

Column aliases are mapped, and bad rows are set aside with their reasons.
"""
from pathlib import Path

from sansqrit.data_io import Field, Schema, apply_schema, load_table

Path("orders.csv").write_text(
    "order,qty,weight\nA1,3,2.5\nA2,-1,4.0\nA3,two,1.0\nA4,5,0.5\n", encoding="utf-8")
schema = Schema("orders", [Field("id", "str", aliases=("order",)),
                           Field("quantity", "int", aliases=("qty",), minimum=0),
                           Field("weight", "float", minimum=0)])
rows, report = apply_schema(load_table("orders.csv"), schema, strict=False)

assert [r["id"] for r in rows] == ["A1", "A4"]
assert [r["quantity"] for r in rows] == [3, 5]
assert len(report.quarantined) == 2
assert {q["data"]["order"] for q in report.quarantined} == {"A2", "A3"}
assert all(q["errors"] for q in report.quarantined)
print(report.quarantined[0]["errors"])
