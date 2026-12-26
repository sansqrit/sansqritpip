# Sansqrit 2.0.0a26: solving under deadlines and daily operation

**Release date:** 23 December 2026. Engineering alpha on top of A25. It closes 32 roadmap rows: 1 that was partial and 31
that were not available. 195 rows remain partial, 401 are not available and 28 belong outside the package, so 624 of the 864
rows open at A20 are still open. The roadmap is not complete.

## Modules

| Module | Contents | Checked against |
|---|---|---|
| `decide_a26` | solver tournament, answers before a deadline, repair, warm start, adapting a plan, solving in parts | enumeration, full solutions, solvers that hang or fail |
| `fetch_a26` | checked addresses and files, paged services, changing credentials, offline runs | a local server with faults, malicious files |
| `operate_a26` | bounded queue, large files, schema changes, triggers, workflows, monitoring, spending, value, claims | killed processes, injected outages, measured memory |
| `datasets_a26` | data sets with licence and digest, time series, scenarios, encodings, job limits, a private funnel | changed files, simulation of every circuit |

## Deciding in time

```python
from sansqrit.decide_a26 import repair, solve_before, tournament
from sansqrit.problem.ir import ProblemIR

p = ProblemIR("load", sense="max")
for name, value in (("a", 6), ("b", 5), ("c", 4)):
    p.add_variable(name, vtype="binary")
p.set_objective({"a": 6, "b": 5, "c": 4})
p.add_constraint("weight", {"a": 3, "b": 2, "c": 2}, "<=", 4)

print(tournament(p, ["highs", "dive"], seconds=5).text())
answer = solve_before(p, seconds=20)
print(answer["solution"], answer["objective"])

fixed = repair(p, {"a": 1, "b": 1, "c": 0}, pins={"a": 1})  # a person insists on a
print(fixed["before"], fixed["solution"], fixed["objective_after"])
```

`solve_before` returns a checked answer before the deadline or raises `DeadlineError`. `warm_start` and `reoptimize` always
compare with a cold start or a full solution, because an old plan does not always help.

## Data from outside

`read_rest` reads all pages of a service. Repeated requests and overlapping pages do not produce duplicates:

```python
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from sansqrit.fetch_a26 import SecretStore, from_env, read_rest

class Service(BaseHTTPRequestHandler):  # a small service on this computer, busy at the first request
    calls = 0
    def do_GET(self):
        Service.calls += 1
        busy, last = Service.calls == 1, "page=2" in self.path
        page = {"items": [{"id": 2}, {"id": 3}]} if last else {"items": [{"id": 1}, {"id": 2}], "next": "/orders?page=2"}
        self.send_response(429 if busy else 200)
        self.send_header("Retry-After", "0")
        self.end_headers()
        self.wfile.write(json.dumps(page).encode())
    def log_message(self, *args):
        pass

server = HTTPServer(("127.0.0.1", 0), Service)
threading.Thread(target=server.serve_forever, daemon=True).start()
os.environ["ERP_TOKEN"] = "only-for-this-example"
store = SecretStore({"erp": from_env("ERP_TOKEN")})
got = read_rest(f"http://127.0.0.1:{server.server_port}/orders", hosts=["127.0.0.1"], local=True, key="id", secret=store["erp"])
print(got["rows"], got["report"])
server.shutdown()
```

For a real service, name its host in `hosts`, use an `https` address and leave out `local=True`. `load_checked("prices.xlsx")`
reads a file only after looking for macros, archive bombs, formulas and content that does not match its name.

The host must be on your list and lead to the public internet. The credential is read again at each use, so it can be changed
while the program runs. `store.filter()` removes it from logs, and `store.check(data)` refuses data that contains it.

After an installation, this command runs a reference workload without a network and compares it with recorded results:

```bash
python -m sansqrit.fetch_a26
```

## Workflows that continue

```python
import tempfile
from pathlib import Path
from sansqrit.operate_a26 import Task, Trigger, Workflow

folder = Path(tempfile.mkdtemp())
flow = Workflow(folder / "flow.db", "orders", [
    Task("load", lambda inputs: [3, 5, 4]),
    Task("plan", lambda inputs, load: sorted(load), needs=("load",)),
    Task("send", lambda inputs, plan: f"sent {plan}", needs=("plan",), repeatable=False),
])
print(flow.run("2026-12-23")["ran"], flow.run("2026-12-23")["reused"])

trigger = Trigger(folder / "events.db", quiet=0, max_wait=0, min_interval=0)
trigger.event("order-1", {"item": 5})
with trigger.run() as events:
    print(events[0]["data"], trigger.why())
```

A finished step is not repeated. If the process dies during `send`, nobody knows whether the order went out, so the next run
stops until you call `settle` with what you found.

## Spending, value and claims

```python
from sansqrit.operate_a26 import check_claim

runs = [{"instance": f"case {k}", "size": 10, "seconds": 0.4 + k / 100, "baseline_seconds": 1.0, "cost": 5, "baseline_cost": 5, "valid": True, "baseline_valid": True}
        for k in range(12)]  # invented numbers, only to show the call
print(check_claim("faster", runs, baseline="HiGHS, default settings", machine="simulator", whole_time=True)["supported"])
for reason in check_claim("quantum advantage", runs, baseline="HiGHS, default settings", machine="simulator", whole_time=True)["reasons"]:
    print("-", reason)
```

`SpendGate` asks for a price first and for another person's approval above a limit. `ValueLedger` keeps forecasts apart from
values that were measured. None of them can check whether the entered numbers are true.

## Choosing an encoding

```python
from sansqrit.datasets_a26 import JobLimits, choose_encoding, plan_job

r = choose_encoding([0.2, 1.4, 0.9, 2.2])
for name, o in r["options"].items():
    print(name, o["qubits"], "qubits,", o["two_qubit_gates"], "two-qubit gates")
print(r["choice"], r["refused"])
print(plan_job(r["options"]["amplitude"]["circuit"], JobLimits(qubits=5, shots=10_000), shots=2000))
```

## Not covered

- Message brokers, cloud storage, vault products and databases other than SQLite: they need accounts or servers for a fair test.
- Names given to `SpendGate` and `ValueLedger` are not verified; use `Workspace` of 2.0.0a25 where people must sign in.
- No GPU, cloud account, cluster or quantum device was used, and no customer has tried these functions.
