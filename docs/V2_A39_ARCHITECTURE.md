# Alpha 39: Sansqrit as a service

This release puts the registered functions behind a service for several organisations. The same functions, input names and results are offered in Python, over REST and as tools for AI assistants. Every job has an owner, a price limit, an audit entry and a trace.

It runs on computers that you operate. It was tested on one computer, over the loopback address. It was not tested with a real identity provider, a load balancer, a real provider bill or in a cloud.

| Module | What it does | Checked against |
| --- | --- | --- |
| `contract_a39` | one description, from which REST, OpenAPI and MCP are made | the OpenAPI validator, a stored copy of contract 1.0 |
| `gateway_a39` | rights, limits, prices, jobs, audit, replay, traces | the library itself, crashes between two steps |
| `admission_a39` | plans requests in a limited process of its own | requests for a billion days or routes |
| `gateway_server_a39` | REST and MCP over HTTP or TLS, MCP over stdin | the official MCP client |
| `client_a39` | the same calls from Python, with safe repetition | a line that drops requests and answers |
| `identity_a39` | sign-in with company accounts | RFC 7515, PyJWT, 27 kinds of wrong tokens |
| `usage_a39` | budgets, charges, refunds, comparison with bills | independent sums |
| `operations_a39` | regions, service levels, backup, rollback, OpenTelemetry | the official definition of the trace format |
| `hybrid_a39` | runs that survive a crash, other places, deadlines, reuse | a killed process, a stand-in for IBM |
| `service_cases_a39` | measured cost and time of five situations | stated limits |

```mermaid
flowchart LR
  P[Python] --> C[one contract]
  R[REST] --> C
  M[MCP tools] --> C
  C --> A[rights, limits, price]
  A --> Q[job queue]
  Q --> W[one process per job]
  W --> S[result and passport]
  A --> U[budget]
  S --> U
  S --> T[audit, traces]
```

## Start

```text
python -m sansqrit.gateway_server_a39 add    --home service --tenant acme --name ana --role planner
python -m sansqrit.gateway_server_a39 budget --home service --tenant acme --amount 50
python -m sansqrit.gateway_server_a39 serve  --home service --port 8080 --price-per-second 0.002
```

The first command prints a token once. `/openapi.json` describes every address and needs no token. The same in one program:

```python
import secrets, tempfile
from sansqrit.client_a39 import Client
from sansqrit.gateway_a39 import Gateway
from sansqrit.gateway_server_a39 import GatewayServer
from sansqrit.usage_a39 import Tariff

folder = tempfile.mkdtemp()
with Gateway(folder, secrets.token_bytes(32), tariff=Tariff("2026-12", {"job": "0.01", "second": "0.002"})) as gate, GatewayServer(gate) as server:
    token = gate.workspace.add_actor("acme", "ana", ["planner"])
    gate.usage.set_budget("acme", "50")
    client = Client(server.url, token)
    bag = {"values": [6, 5], "weights": [3, 2], "capacity": 4}
    print(client.plan("optimization.knapsack", bag)["quote"])
    job = client.submit("optimization.knapsack", bag, key="order-17", project="depot")
    print(client.wait(job["id"])["solution"])
    assert client.submit("optimization.knapsack", bag, key="order-17", project="depot")["id"] == job["id"]
    print(client.usage()["rows"])
```

- A request is checked, planned, compared with the limits and priced before anything is stored. Jobs that are too large, too expensive or above the budget are refused.
- The highest possible price is held until the job ends; then the used seconds are charged, never more than the held price. The prices are those of the day of the order. Failed jobs are free. A job that is cancelled while it runs is charged by the second.
- The same `key` with the same request gives the same job. The client sends one with every submission, so a lost answer never leads to a second job.
- Inputs that name files are not offered, because a caller must not make the service open files of its computer. Tables with several keys are written as rows: `[["mon", "early", 2]]`.
- Hardware jobs are not offered over the network.
- Prices are kept in the folder. Later starts without prices use the stored ones.

## What one caller can use up

| Limit | Default | Where |
| --- | --- | --- |
| Time and memory to work out the size of a request | 5 s, 1 GiB, one request per person at a time | `Planner` |
| Size, time and memory of a job | 20 qubits, 20,000 variables, 120 s, 2 GiB | `Limits` |
| Unfinished jobs of an organisation, calls of a person | 100, 300 per minute | `Limits` |
| Open connections, from one address | 200, 50 | `GatewayServer` |
| Time to send a request | 30 s in total | `GatewayServer` |

- A request of a few bytes can ask for a plan over a billion days. Such a plan is worked out in a process of its own, which is ended at the limit. Until then it takes one of two places, and others wait in the order of arrival. Who sends such requests must pause: 10 seconds after the first, twice as long after each further one; an organisation from its fourth on.
- The memory limit of a process holds on Windows and Linux. macOS has none, there only the time limit works.
- 38 of the 113 functions take no `time_limit`. Their process is ended after the time of the job and 15 seconds for its start.
- Behind a gateway all callers have one address: raise `per_address`. Before anybody has signed in, only the limits for connections hold.
- Requests that two programs could read differently (doubled or folded headers, chunked bodies) are refused, and the connection is closed.

## Tools for AI assistants

`POST /mcp` speaks the [Model Context Protocol](https://modelcontextprotocol.io/specification/latest) of 2026-07-28 and the versions with a handshake from 2025-03-26 to 2025-11-25. Every function is one tool with the schema of the REST interface, 113 in this release, and three more read a job, cancel it and show the cost. A program that starts its tools itself can use stdin and stdout:

```text
SANSQRIT_TOKEN=... python -m sansqrit.gateway_server_a39 mcp --home service
```

The assistant gets the rights and the budget of the token. Give it an account of its own with a small budget.

## Company accounts

```python
import time
from sansqrit.identity_a39 import Grant, IdentityProvider, allows

groups = {"planners-north": Grant("acme", ("planner",), functions=("logistics.*",), projects=("north",)),
          "it-admins": Grant("acme", ("admin", "auditor"))}
provider = IdentityProvider("https://login.example.com", audience="sansqrit", keys=[], groups=groups)
try:
    provider.verify("not.a.token")
except Exception as error:
    print(error)
print(allows([[["logistics.*"], ["north"]]], "logistics.vehicle_routing", "north"))
```

`keys=fetch_keys("https://login.example.com")` loads the public keys of an OpenID Connect provider. RS256 and ES256 are accepted. Rights come from the list of groups here, never from the token, and are taken again at every call. An account that is switched off here stays off.

## A private network

Without a certificate the service listens on the loopback address only. With one it can use an address of a private network, and `--client-ca` also asks callers for a certificate:

```text
python -m sansqrit.gateway_server_a39 serve --home service --host 10.0.0.5 --port 8443 \
    --certificate service.pem --certificate-key service.key --client-ca company-ca.pem
```

Public addresses are refused. Put a gateway in front if the service must be reached from the internet. The service calls nobody, except the identity provider that you name.

`Residency("eu-west", {"acme": ("eu-west", "eu-north")})` refuses jobs, backups and providers outside the regions of a tenant. The region of the computer is what you state; a program cannot find out where it stands.

## Operation

```python
import secrets, tempfile
from pathlib import Path
from sansqrit.gateway_a39 import Gateway
from sansqrit.operations_a39 import Objective, Releases, backup, drill, otlp, service_levels

folder, key = Path(tempfile.mkdtemp()), secrets.token_bytes(32)
releases = Releases(folder / "releases.db")
releases.activate("optimization.knapsack", "1.0.0", by="ana", reason="first release")
with Gateway(folder / "service", key, releases=releases) as gate:
    ana = gate.sign_in(gate.workspace.add_actor("acme", "ana", ["planner", "auditor"]))
    job = gate.submit(ana, "optimization.knapsack", {"inputs": {"values": [6, 5], "weights": [3, 2], "capacity": 4}})
    gate.wait(ana, job["id"], 60)
    print(service_levels(gate, Objective(availability=0.99, seconds=30))["budget_used"])
    print(len(otlp(gate.spans())["resourceSpans"][0]["scopeSpans"][0]["spans"]), "spans")
    print(gate.replay(ana, job["id"]))
    backup(gate, folder / "monday")
print(drill(folder / "monday", key)["usable"])
```

- **Backup.** `backup` copies a running service without its key; keep the key somewhere else. `drill` restores into a temporary folder and reads everything: audit chains, stored files, results, accounts. It also says how old the backup is, which is what a loss would cost.
- **Service levels.** Wrong inputs and cancelled jobs do not count against the service. An alert needs a long and a short window that both burn the error budget too fast, so it starts soon and ends soon after the repair.
- **Releases.** `Releases` says which version of a function answers, with reasons and a complete history. `rollback` goes one release back. `check` says when numerical packages or a model differ from those of the release: an older function with a newer solver is not the old release.
- **Replay.** An auditor can run a finished job again and compare request and result with the audit record. Functions that stop at a time limit can end differently.
- **Traces.** Every span and log line has the cost and the ids of the stored files. `send_spans` sends them to an OpenTelemetry collector, only when you call it.

## Hybrid runs

```python
import tempfile
from pathlib import Path
from sansqrit.hybrid_a39 import Policy, SimulatorPlace, run_hybrid
from sansqrit.quantum import CircuitIR
from sansqrit.usage_a39 import UsageBook

folder = Path(tempfile.mkdtemp())
book = UsageBook(folder / "usage.db")
cheap, spare = SimulatorPlace("cheap", per_job="0.10"), SimulatorPlace("spare", per_job="0.20")
cheap.up = False                                  # out of service

def work(run):
    angle = 0.2
    for _ in range(4):
        counts = run.measure(CircuitIR(1, 1).ry(angle, 0).measure([0], [0]), shots=500)
        angle += counts.get("0", 0) / 1000        # the next circuit depends on the last counts
    return angle

print(run_hybrid(folder / "runs.db", "tune-7", work, places=[cheap, spare], policy=Policy(max_price=0.5), book=book, tenant="acme"))
print(book.report("acme")["charged"])
```

After a crash call `run_hybrid` again with the same name. Finished steps return their stored values. A job that was already sent is found by its tag and is not sent again. If it cannot be known whether a job arrived, the run stops with `UnclearSubmission` and keeps the money on hold until you say what you found.

`QueuePlace` uses the model of a device, `IBMPlace` your own IBM account. The IBM place was tested against a stand-in only; a real job costs quantum time of your account.

`plan_deadline` picks the cheapest place that ends in time with the wanted chance. It relies on a lower limit from the waits seen before, so for 90% it takes at least 29 of them. `CountStore` keeps measured counts per circuit, place and calibration and measures only missing shots.

## Measured

`python -m sansqrit.service_cases_a39` runs five cases. Prices, outages and waits are made up; times and bookkeeping are real. On a laptop with four cores:

| Case | Result |
| --- | --- |
| Reuse: grid search for QAOA, 36 points and a final one | 9% cheaper; a stored point takes 1 ms |
| Failover: 60 jobs, three places with outages | 57 finished instead of 33, at 0.142 instead of 0.100 each; 0.09 s of overhead |
| Deadlines: 7760 decisions on made-up waits | 99% in time (90% wanted) at 41% of the cost of the quickest place |
| Cancelling running jobs | process gone after 0.1 to 0.4 s, used seconds charged |
| Three tenants on one service | bills equal the traces within 0.000002; 0.03 s of bookkeeping |

- Reuse saves little here, because a search rarely asks twice for the same point. It saves most when a run is repeated.
- The planner is cautious: it reaches 99% where 90% was asked, and pays for it. It assumes that the next wait is like the past ones.
- Each job starts its own process, which takes up to four seconds before the work begins. For many tiny jobs use the library directly.

## Support and compatibility

- **Contract.** The version is in every answer (`Sansqrit-Contract`). Within version 1 answers may gain fields and functions may gain optional inputs; nothing is taken away. A test compares every build with the first document of version 1.0.
- **Client.** It refuses a service with another main version instead of guessing.
- **Data.** A service folder made by this release is stored with the tests and must open in every later 2.x release. A folder written by a newer format is refused by an older program.
- **Upgrade.** Make a backup, run a drill, install, start. **Way back:** install the old version and restore the backup into an empty folder. Jobs accepted since the backup are lost; what the backup knows as unfinished runs again without a second charge.
- **Support.** This is an alpha made by one project. There is no support contract and no promised time for repairs.

## Limits

- One computer. Several processes may share the folder on the same computer, not over a network drive.
- Budgets are per calendar month in UTC, in one currency.
- The rate limit is kept per process and starts again with it.
- `reconcile` compares charges with a bill you load. No real bill of a provider was available for a test.
- The public keys of an identity provider are loaded again every 15 minutes, so a withdrawn key can work that long. If the provider cannot be reached after that, company accounts get status 503.
- Signatures are checked in plain Python, a few milliseconds each. Only public data goes in, so the arithmetic is not hardened against timing.

## Review before publication

Before publication two reviews by AI models that had not written this code attacked the service. The first found 15 real faults, the second 9 more in the repaired version. Among them: a small request could stop the service for everybody, two requests with one key at the same moment could give a free job, 38 functions could not be called at all, and a hybrid run could get stuck after a crash just after its payment. All 24 were repaired, and each has a test. The last repairs were not reviewed again. This is no replacement for a security audit by people.

## Roadmap

This release closes 20 rows of the A20 backlog. 187 remain: 98 partial, 61 not available and 28 outside the package.

Sources: [Model Context Protocol](https://modelcontextprotocol.io/specification/latest), [JSON Web Signature, RFC 7515](https://www.rfc-editor.org/rfc/rfc7515), [OpenAPI 3.1](https://spec.openapis.org/oas/v3.1.0), [OpenTelemetry protocol](https://opentelemetry.io/docs/specs/otlp/).
