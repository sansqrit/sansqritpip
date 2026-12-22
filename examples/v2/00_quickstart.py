"""Sansqrit 2.0 quickstart: discover, plan, run, verify."""
import sansqrit as sq

print(sq.__version__)
for row in sq.search("schedule", limit=5):
    print(row["name"], row["maturity"])

r = sq.run("optimization.knapsack", values=[6, 5, 4, 3], weights=[3, 2, 2, 1], capacity=5, compare_quantum=True)
print(r.summary())
print("quantum comparison:", r.quantum["verdict"])
print(sq.evidence_pack(r)[:400])
