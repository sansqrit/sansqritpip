"""Measured cost and time of the service functions, each with its workload and the limits it must keep.

    python -m sansqrit.service_cases_a39            # all five, about a minute; ends with 1 if a limit is broken

The prices, outages and waiting times are made up and stated in each case; the calculations, the bookkeeping and the measured
times are real. Nothing here says what a real provider costs or how long its queue is.
"""
from __future__ import annotations

import json
import secrets
import sys
import tempfile
import time
from collections import Counter
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np

from .contracts import ExecutionMode, FunctionManifest, ParameterSpec, Plan, Result
from .hybrid_a39 import CountStore, HybridRun, PlaceUnavailable, Policy, SimulatorPlace, deadline_study
from .registry import REGISTRY, DecisionFunction
from .usage_a39 import Tariff, UsageBook

_SLEEP = "cases.wait"


def _case(workload: str, limits: dict[str, Any], measured: dict[str, Any], kept: dict[str, bool]) -> dict[str, Any]:
    return {"workload": workload, "limits": limits, "measured": measured, "kept": {k: bool(v) for k, v in kept.items()}, "passed": all(bool(v) for v in kept.values())}


def _median(values) -> float:
    return round(float(np.median(values)), 5)


# ------------------------------------------------------------------ reuse of measured points
def _ring(angles):
    """One layer of the usual circuit for the largest cut of a ring of six nodes."""
    from .quantum import CircuitIR
    n, (gamma, beta) = 6, angles
    c = CircuitIR(n, n)
    for q in range(n):
        c.h(q)
    for q in range(n):
        c.rzz(gamma, q, (q + 1) % n)
    for q in range(n):
        c.rx(2 * beta, q)
    return c.measure(list(range(n)), list(range(n)))


def _cut(counts) -> float:
    return sum(v * sum(k[q] != k[q - 1] for q in range(len(k))) for k, v in counts.items()) / sum(counts.values())


def reuse_case(folder) -> dict[str, Any]:
    """A search on a grid whose steps are halved: every finer grid contains points of the coarser one, and the best points are measured again."""
    shots, place = 1000, SimulatorPlace("lab", per_job="0.30", per_shot="0.0003", seed=3)
    store, asked, repeated, best = CountStore(Path(folder) / "counts.db"), 0.0, [], (0.0, (0.0, 0.0))
    exact: list[float] = []
    centre, step = (0.8, 0.4), 0.4
    for _ in range(4):
        for a in (-1, 0, 1):
            for b in (-1, 0, 1):
                point = (round(centre[0] + a * step, 6), round(centre[1] + b * step, 6))
                start = time.perf_counter()
                r = store.counts(_ring(point), None, place, shots=shots)
                if not r["measured_now"]:
                    repeated.append(time.perf_counter() - start)
                asked += place.price(shots)
                value = _cut(r["counts"])
                exact.append(abs(value - _exact_cut(point)))
                best = max(best, (value, point))
        centre, step = best[1], step / 2
    again = store.counts(_ring(best[1]), None, place, shots=4 * shots)  # four times the shots for the final point; a quarter is there already
    asked += place.price(4 * shots)
    paid = place.earned
    limits = {"share of the cost without reuse": 0.95, "seconds for a stored point (median)": 0.05, "largest error of a point, in cuts": 0.25}
    measured = {"asked": asked, "paid": paid, "share": round(paid / asked, 3), "points asked": 37, "points from the store": len(repeated), "seconds stored point": _median(repeated), "largest error": round(max(exact), 3), "best cut": round(_cut(again["counts"]), 3), "exact optimum of one layer": 4.5}
    return _case("QAOA with one layer on a ring of 6 nodes, grid search with 4 levels of 9 points, 1000 shots each, then 4000 shots for the best point. Price 0.30 per job and 0.0003 per shot.", limits, measured,
                 {"cost": paid <= 0.95 * asked, "time": measured["seconds stored point"] <= 0.05, "error": max(exact) <= 0.25, "same as independent": sum(again["counts"].values()) == 4 * shots})


def _exact_cut(point) -> float:
    from .quantum import CircuitIR
    c = _ring(point)
    gates = CircuitIR(c.n_qubits, 0, [i for i in c if i.is_gate])
    return _cut(gates.probabilities())


# ------------------------------------------------------------------ another place when one is down
def failover_case(folder, *, jobs: int = 60) -> dict[str, Any]:
    """Three places that are out of service or lose a job in a fixed random pattern."""
    from .quantum import CircuitIR
    rng = np.random.default_rng(11)
    down, lost = rng.random((jobs, 3)) < (0.25, 0.10, 0.10), rng.random((jobs, 3)) < (0.10, 0.05, 0.05)
    names, prices = ("cheap", "middle", "dear"), ("0.10", "0.20", "0.80")
    circuit = CircuitIR(2, 2).h(0).cx(0, 1).measure([0, 1], [0, 1])

    def run(which, label):
        places = [SimulatorPlace(names[k], per_job=prices[k], seed=k) for k in which]
        book = UsageBook(Path(folder) / f"{label}.db")
        h, done, times = HybridRun(Path(folder) / f"{label}-runs.db", label, places, policy=Policy(max_price=0.5, tries=1), book=book, tenant="case", sleep=lambda s: None), 0, []
        for n in range(jobs):
            for k, p in zip(which, places):
                p.up, p.fail = not down[n, k], bool(lost[n, k])
            start = time.perf_counter()
            try:
                r = h.measured(circuit, shots=100)
                done += 1
                assert set(r["counts"]) <= {"00", "11"}
            except PlaceUnavailable:
                pass  # nothing was paid; the next circuit is a new step
            times.append(time.perf_counter() - start)
        report = book.report("case", by=("function",))
        return {"done": done, "paid": report["charged"], "held": report["reserved"], "seconds": _median(times), "earned": round(sum(p.earned for p in places), 6), "dear jobs": sum(len(p.jobs) for p in places if p.name == "dear")}
    one, three = run((0,), "one"), run((0, 1, 2), "three")
    works = ~down & ~lost
    possible = {"one place": int(works[:, 0].sum()), "with failover": int(works[:, :2].any(axis=1).sum())}
    limits = {"jobs finished": "every one for which an allowed place works", "price per job": 0.5, "seconds of the policy per job (median)": 0.2}
    return _case(f"{jobs} Bell circuits. Places at 0.10, 0.20 and 0.80 per job; out of service for 25%, 10% and 10% of the jobs, and 10%, 5% and 5% of the jobs are lost. At most 0.50 per job is allowed, so the third place must never be used.", limits,
                 {"could be finished": possible, "one place": one, "with failover": three, "cost per finished job": {"one place": round(one["paid"] / one["done"], 4), "with failover": round(three["paid"] / three["done"], 4)}},
                 {"finished": three["done"] == possible["with failover"] and one["done"] == possible["one place"], "price limit": three["dear jobs"] == 0, "time": three["seconds"] <= 0.2, "paid only for results": three["paid"] == three["earned"] and three["held"] == 0 and one["paid"] == one["earned"]})


# ------------------------------------------------------------------ deadlines
def deadline_case() -> dict[str, Any]:
    """Waits with and without a daily rhythm. The rhythm breaks the assumption of the planner, and the case shows what that costs."""
    rng, hours = np.random.default_rng(21), np.arange(2000)
    base = {"a": rng.lognormal(5.0, 0.9, 2000), "b": rng.lognormal(4.0, 0.6, 2000), "c": rng.lognormal(2.0, 0.5, 2000)}
    rhythm = {k: v * (1 + 1.5 * (np.sin(2 * np.pi * hours / 24) > 0)) for k, v in base.items()}
    options = {"run_seconds": 5, "prices": {"a": 1.0, "b": 2.0, "c": 10.0}, "seconds": (60, 200, 900, 2000)}
    steady, daily = deadline_study(base, **options), deadline_study(rhythm, **options)
    p, fast = steady["planner"], steady["shortest wait"]
    limits = {"share in time": 0.9, "cost against always the shortest wait": 0.6}
    show = lambda r: {k: {"in time": round(r[k]["share_in_time"], 3), "mean cost": round(r[k]["mean_cost"], 2)} for k in ("planner", "cheapest", "shortest wait")}  # noqa: E731
    return _case("7760 decisions: three places at 1, 2 and 10 per job with log-normal waits (medians 148, 55 and 7 seconds), four deadlines from 60 to 2000 seconds, 60 past waits known.", limits,
                 {"steady": show(steady), "waits 2.5 times longer for half of each day": show(daily), "declined": steady["declined"]},
                 {"in time": p["share_in_time"] >= 0.9, "cost": p["mean_cost"] <= 0.6 * fast["mean_cost"], "in time with a daily rhythm": daily["planner"]["share_in_time"] >= 0.9})


# ------------------------------------------------------------------ cancelled jobs and tenants
class _Wait(DecisionFunction):
    """Waits. Only these cases use it."""

    manifest = FunctionManifest(name=_SLEEP, version="1.0.0", title="Wait", description="Internal", domain="cases", inputs=(ParameterSpec("seconds", "float"),))

    def plan(self, inputs, request):
        return Plan(function=_SLEEP, function_version="1.0.0", mode=ExecutionMode.CLASSICAL, solver="none", baseline_solver=None)

    def execute(self, inputs, request, plan):
        time.sleep(inputs["seconds"])
        return Result(function=_SLEEP, status="ok", solution=inputs["seconds"], feasible=True)


def register() -> None:
    if _SLEEP not in REGISTRY.names():
        REGISTRY.register(_Wait())


def service_case(folder) -> tuple[dict[str, Any], dict[str, Any]]:
    """Jobs of three tenants on one service: some are cancelled while they wait or run, one is refunded. Every amount is compared with the times in the traces."""
    from .gateway_a39 import Gateway, Limits
    price, tariff = Decimal("0.25"), Tariff("case", {"job": "0.05", "second": "0.25"})
    try:
        with Gateway(Path(folder) / "service", secrets.token_bytes(32), tariff=tariff, limits=Limits(seconds=20), workers=2, imports=("sansqrit.service_cases_a39:register",)) as g:
            people = {t: g.sign_in(g.workspace.add_actor(t, "x", ["planner"])) for t in ("north", "south", "west")}
            ask = lambda t, s, p: g.submit(people[t], _SLEEP, {"inputs": {"seconds": s}, "options": {"project": p}})["id"]  # noqa: E731
            running = [ask("north", 15.0, "stop"), ask("south", 15.0, "stop")]
            while any(g.job(people[t], j)["state"] != "running" for t, j in zip(("north", "south"), running)):
                time.sleep(0.02)
            waiting = ask("west", 15.0, "stop")
            time.sleep(0.5)
            g.cancel(people["west"], waiting)
            stops = []
            for t, j in zip(("north", "south"), running):
                start = time.perf_counter()
                g.cancel(people[t], j)
                end = g.wait(people[t], j, 15)
                stops.append(time.perf_counter() - start)
                assert end["state"] == "cancelled"
            jobs = [(t, ask(t, 0.2, p)) for t in people for p in ("p1", "p2")]
            for t, j in jobs:
                assert g.wait(people[t], j, 60)["state"] == "done"
            time.sleep(0.2)
            charged_before = g.usage.report("north")["charged"]
            call = g._query("SELECT call FROM calls WHERE id=?", jobs[0][1])[0]["call"]
            for _ in range(2):  # the same refund is asked for twice
                g.usage.refund("north", call, "0.05", reason="late result", key="r1")
            spans = g.spans()
            expected: Counter = Counter()
            for s in spans:
                if s["name"].startswith("job "):
                    own = [x for x in spans if x["parent"] == s["span"]]
                    seconds = Decimal(repr(max(0.0, own[-1]["end"] - own[-1]["start"]))) if own else Decimal(0)
                    expected[s["about"]["tenant"]] += ((Decimal("0.05") if s["ok"] else 0) + price * seconds) if own else 0
            reports = {t: g.usage.report(t) for t in people}
            books = []
            for k in range(20):
                start = time.perf_counter()
                g.usage.reserve("west", f"t{k}", "0.01")
                g.usage.settle("west", f"t{k}", charge="0")
                books.append(time.perf_counter() - start)
    finally:
        REGISTRY._entries.pop(_SLEEP, None)
    refunds = {"north": 0.05, "south": 0.0, "west": 0.0}
    gap = {t: abs(reports[t]["charged"] + refunds[t] - float(expected[t])) for t in people}
    cancel = _case("Two running jobs and one waiting job of 15 seconds are cancelled; one finished job is refunded twice with the same key. Price 0.05 per job and 0.25 per second.", {"seconds from the request to the end of the process": 3.0, "charge for a job that never ran": 0, "left on hold": 0},
                   {"seconds to stop": [round(x, 3) for x in stops], "charged for cancelled running jobs": [next(r["charged"] for r in reports[t]["rows"] if r["project"] == "stop") for t in ("north", "south")], "charged for the waiting job": next(r["charged"] for r in reports["west"]["rows"] if r["project"] == "stop"),
                    "refunded": round(charged_before - reports["north"]["charged"], 6)},
                   {"time": max(stops) <= 3.0, "never ran": next(r["charged"] for r in reports["west"]["rows"] if r["project"] == "stop") == 0, "nothing on hold": all(r["reserved"] == 0 for r in reports.values()), "refund once": round(charged_before - reports["north"]["charged"], 6) == 0.05})
    tenants = _case("Nine jobs of three tenants in two projects on two workers, among them three cancelled ones. The bill of each tenant is computed a second time from the start and end times in the traces.", {"difference per tenant": 0.00001, "seconds of bookkeeping per job (median)": 0.1},
                    {"charged": {t: reports[t]["charged"] for t in people}, "from the traces": {t: round(float(expected[t]) - refunds[t], 6) for t in people}, "largest difference": round(max(gap.values()), 7), "seconds of bookkeeping": _median(books)},
                    {"difference": max(gap.values()) <= 1e-5, "time": _median(books) <= 0.1, "lines add up": all(abs(sum(x["charged"] for x in r["rows"]) - r["charged"]) < 1e-9 for r in reports.values())})
    return cancel, tenants


def run_cases(folder=None) -> dict[str, dict[str, Any]]:
    """All cases. ``folder`` takes the databases of the run; without it a temporary one is used."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as t:
        where = Path(folder or t)
        cancel, tenants = service_case(where)
        return {"reuse": reuse_case(where), "failover": failover_case(where), "deadline": deadline_case(), "cancel": cancel, "tenants": tenants}


if __name__ == "__main__":
    cases = run_cases()
    print(json.dumps(cases, indent=1))
    sys.exit(0 if all(c["passed"] for c in cases.values()) else 1)

__all__ = ["reuse_case", "failover_case", "deadline_case", "service_case", "run_cases", "register"]
