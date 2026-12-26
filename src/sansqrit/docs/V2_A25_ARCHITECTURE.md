# Sansqrit 2.0.0a25: industry studies, approvals and data governance

**Release date:** 23 December 2026. Engineering alpha on top of A24. It closes 54 roadmap rows: 52 that were partial and 2
that were not available. 196 rows remain partial, 432 are not available and 28 belong outside the package, so 656 of the 864
rows open at A20 are still open. The roadmap is not complete.

## Modules

| Module | Contents | Checked against |
|---|---|---|
| `industry_a25`, `industry_cases_a25` | 42 planning problems, each with a method, a classical baseline and business measures | MILP, CP-SAT, OR-Tools routing, network flow, exhaustive search |
| `governance_a25` | signed-in tenants, approval before writeback, audit record, retention, clean logs | crashes, edited files, planted secrets |

## Industry studies

A study tunes the method on some instances, then compares it with the established classical method on others:

```python
from sansqrit.industry_a25 import list_studies, study

print(len(list_studies()))
report = study("IND-062", instances=4)
print(report.text())
```

The report gives the business measures with bootstrap intervals, broken rules, time from start to end, and the cost of that
time at a price you state. [INDUSTRY_STUDIES.md](INDUSTRY_STUDIES.md) has the results of all studies.

Read them for what they are: the instances are generated and small, the QUBO is solved by simulated annealing on a classical
computer, and no result shows a quantum advantage. `method="qaoa"` simulates a quantum circuit for problems of up to 14 bits.

To compare on your own problem, describe it with `Model` and solve it both ways:

```python
from sansqrit.industry_a25 import Model, solve_annealing, solve_milp

m = Model()
a, b, c = m.bit("a"), m.bit("b"), m.bit("c")
m.cost(3 * a + 1 * b + 2 * c)
m.add(a + b + c, "==", 2)
best = solve_milp(m.problem())
found, keeps_rules, bits = solve_annealing(m.problem(), penalty=1.0)
print(best, found, keeps_rules, bits)
```

## Approval, audit and retention

One person plans, another approves, and only then can a change reach another system:

```python
import secrets
import sqlite3
import tempfile
from pathlib import Path
from sansqrit.governance_a25 import SqliteTarget, Workspace

folder = Path(tempfile.mkdtemp())
db = sqlite3.connect(folder / "erp.db")
db.execute("CREATE TABLE orders(item INTEGER, amount INTEGER)")
db.close()

key = secrets.token_bytes(32)  # keep this outside the workspace file
ws = Workspace(folder / "work.db", key, targets={"erp": SqliteTarget(folder / "erp.db", "orders", ["item", "amount"])})
ana = ws.sign_in(ws.add_actor("acme", "ana", ["planner"]))
ben = ws.sign_in(ws.add_actor("acme", "ben", ["reviewer"]))
cleo = ws.sign_in(ws.add_actor("acme", "cleo", ["operator", "auditor", "admin"]))

run = ana.run("optimization.knapsack", {"values": [6, 5, 4], "weights": [3, 2, 2], "capacity": 4}, keep_days=30)
change = ana.request_change(run["id"], "erp", [{"item": 1, "amount": 1}, {"item": 2, "amount": 1}])
print(ben.inbox()[0]["content"])
ben.approve(change, "matches the order list")
print(cleo.apply(change)["written_now"], cleo.apply(change)["written_now"])

print(cleo.explain(run["id"])["changes"][0]["events"][1][:2], cleo.replay(run["id"])["same_result"])
print(cleo.verify_audit()["intact"], cleo.delete(run["id"]))
```

- **Tenants.** Every call goes through a session that belongs to one tenant. There is no argument with which another tenant
  could be named, and results are reused only within a tenant.
- **Approval.** Nobody decides on their own request. The approval is a signed entry for exactly these rows; a state changed
  in the database file does not count.
- **Writeback.** A retry after a crash does not write twice, because the target stores the rows and a receipt together. A
  target of your own must do the same.
- **High stakes.** Results of functions in `HIGH_STAKES` (health, insurance, credit and others) can be written only after a
  review of purpose, data, validation, limits and monitoring was approved for that version, see `request_release`.
- **Audit.** Entries hold digests, versions and decisions, never inputs or results. Note the `head` of `verify_audit()`
  outside the file to notice entries that were cut off at the end.
- **Retention.** Expired data is refused at once. `purge` deletes inputs, results, files and requests, and overwrites them in
  the database file. Backups, disks that keep old blocks and rows already written to other systems are not covered.

`RedactingFilter` keeps named fields and credentials out of logs:

```python
import logging
from sansqrit.governance_a25 import RedactingFilter

handler = logging.StreamHandler()
handler.addFilter(RedactingFilter(["salary"]))
log = logging.getLogger("plan")
log.addHandler(handler)
log.warning("salary=%s in %s", 5100, "Pune")
```

## Corrected in this release

- Shadow prices of constraints of the form "at least" had the wrong sign in `optimization.linear_program` and `solve_highs`.
  They now give the change of the objective for one unit more on the right-hand side, like the others.
- Programs exported for Cirq need the package `ply`, which `cirq-core` does not install. The extra `sansqrit[cirq]` now
  includes it, and the program names it. The branch of 2.0.0a23 has the same correction.

## Not covered

The workspace is a library on one SQLite file, not a server or an identity provider, and it has not been reviewed by a
security or legal expert. No GPU, cloud account, cluster or quantum device was used.
