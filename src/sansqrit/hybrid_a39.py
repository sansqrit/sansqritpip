"""Hybrid runs that survive a crash, move to another device when one is down, meet a deadline and do not measure twice.

    def work(run):                                             # an ordinary function with classical and quantum steps
        angle = 0.1
        for k in range(20):
            counts = run.measure(circuit(angle), shots=1000)   # kept: after a restart the stored counts come back at once
            angle = better(angle, counts)
        return angle

    run_hybrid("runs.db", "calibration-7", work, places=[QueuePlace("lab", queue), IBMPlace("ibm", client, "ibm_fez", ...)], book=book, tenant="acme")

After an interruption call it again with the same name. The function starts from its beginning, but every finished step returns
its stored value, and a job that was already sent is found again by its tag instead of being sent a second time. The function
must therefore do the same as before: everything random or taken from outside belongs into ``run.keep``.

The places of this module are models on this computer, or IBM with your own account. The IBM place was tested against a local
stand-in only.
"""
from __future__ import annotations

import hashlib
import json
import re
import math
import sqlite3
import threading
import time
import uuid
from contextlib import closing
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Protocol, Sequence

from .errors import ResourceLimitExceeded, JobStateError, JobTimeoutError, SansqritError, ValidationError, VerificationError
from .governance_a25 import _name
from .usage_a39 import UsageBook, micros, money


class PlaceUnavailable(SansqritError):
    """The place did not take the job. It is certain that no job exists there."""

    code = "SQ-604"
    default_remediation = "Try again later or allow another place."


class UnclearSubmission(SansqritError):
    """A job was sent, but it is not known whether it exists. It is never sent again automatically."""

    code = "SQ-605"
    default_remediation = "Look for the tag in the list of jobs of the provider, then call settle_unclear with what you found."


class Place(Protocol):
    """Where circuits run. ``submit`` raises ``PlaceUnavailable`` if surely nothing was stored, any other error means it is unclear."""

    name: str
    region: str
    complete: bool  # whether ``find`` surely knows every job as soon as it is stored; a list that lags behind is not complete

    def price(self, shots: int) -> float: ...
    def online(self) -> bool: ...
    def calibration(self) -> str: ...
    def submit(self, circuit: Any, shots: int, tag: str) -> str: ...
    def find(self, tag: str) -> str | None: ...
    def state(self, job: str) -> str: ...
    def counts(self, job: str) -> dict[str, int]: ...
    def charge(self, job: str, shots: int) -> float: ...
    def cancel(self, job: str) -> None: ...


def _seed(seed: int, tag: str) -> int:
    """The seed of a simulated job: the same for the same step of a run of the same name, whatever the random id of the run is."""
    step = re.sub("-[0-9a-f]{12}(-[0-9]+-[0-9]+-[0-9a-f]{8})$", r"\1", tag)
    return int(hashlib.sha256(f"{seed}:{step}".encode()).hexdigest()[:7], 16)


class QueuePlace:
    """The model of a device from ``devices_a32``, with prices that you state. It works on its jobs while somebody waits for them."""

    complete = True

    def __init__(self, name: str, queue: Any, *, region: str = "local", per_job: Any = 0, per_shot: Any = 0, seed: int = 0):
        self.name, self.region, self.queue, self.seed = _name(name, "a place"), _name(region, "a region"), queue, seed
        self._job, self._shot = micros(per_job), micros(per_shot)

    def price(self, shots):
        return money(self._job + self._shot * shots)

    def online(self):
        return self.queue.online

    def calibration(self):
        return self.queue.device.manifest()["sha256"]

    def submit(self, circuit, shots, tag):
        if not self.queue.online:
            raise PlaceUnavailable(f"{self.name} is out of service")
        try:
            return self.queue.submit(circuit, shots=shots, key=tag, seed=_seed(self.seed, tag))
        except ResourceLimitExceeded as exc:  # its line is full, or the circuit is too large for it
            raise PlaceUnavailable(f"{self.name}: {exc.message}") from None

    def find(self, tag):
        with self.queue.database._lock:
            row = self.queue.database._conn.execute("SELECT id FROM queue WHERE key=?", (tag,)).fetchone()
        return row[0] if row else None

    def state(self, job):
        s = self.queue.status(job)["state"]
        if s in ("queued", "running"):
            self.queue.work_one()
            s = self.queue.status(job)["state"]
        return s

    def counts(self, job):
        return {r["bits"]: r["count"] for r in self.queue.result(job)["results"] if r["count"]}

    def charge(self, job, shots):
        return self.price(shots)

    def cancel(self, job):
        if self.queue.status(job)["state"] in ("queued", "running"):
            self.queue.cancel(job)


class SimulatorPlace:
    """The exact simulator of this process as a place, with prices that you state. Its jobs end with the process.

    ``up`` and ``fail`` make it refuse or lose jobs, to try out a policy before real places are involved.
    """

    complete = True

    def __init__(self, name: str = "simulator", *, region: str = "local", per_job: Any = 0, per_shot: Any = 0, seed: int = 0):
        self.name, self.region, self.seed, self.up, self.fail = _name(name, "a place"), _name(region, "a region"), seed, True, False
        self._job, self._shot, self._earned, self.jobs = micros(per_job), micros(per_shot), 0, {}

    @property
    def earned(self) -> float:
        """What all finished jobs have cost."""
        return money(self._earned)

    def price(self, shots):
        return money(self._job + self._shot * shots)

    def online(self):
        return self.up

    def calibration(self):
        return "exact"

    def submit(self, circuit, shots, tag):
        from .quantum.simulator import run_counts
        if not self.up:
            raise PlaceUnavailable(f"{self.name} is out of service")
        job = f"{self.name}-{uuid.uuid4().hex[:16]}"
        self.jobs[job] = {"tag": tag, "counts": None if self.fail else run_counts(circuit, shots=shots, seed=_seed(self.seed, tag))}
        self._earned += 0 if self.fail else self._job + self._shot * shots
        return job

    def find(self, tag):
        return next((k for k, j in self.jobs.items() if j["tag"] == tag), None)

    def state(self, job):
        return "failed" if job not in self.jobs or self.jobs[job]["counts"] is None else "done"  # unknown: it ended with an earlier process

    def counts(self, job):
        return self.jobs[job]["counts"]

    def charge(self, job, shots):
        return self.price(shots)

    def cancel(self, job):
        pass


class IBMPlace:
    """A device of IBM Quantum, used through ``ibm_a32.IBMQuantum`` with your own account.

    ``per_second`` is the price in your contract; the charge is an estimate from ``max_seconds`` until you compare it with the bill.
    """

    complete = False

    def __init__(self, name: str, client: Any, backend: str, *, region: str, per_second: Any, max_seconds: int = 60):
        self.name, self.region, self.client, self.backend, self.max_seconds, self._second = _name(name, "a place"), _name(region, "a region"), client, backend, max_seconds, micros(per_second)

    def price(self, shots):
        return money(self._second * self.max_seconds)

    def online(self):
        return any(b["name"] == self.backend and b["status"] == "online" for b in self.client.backends())

    def calibration(self):
        return f"{self.backend}:{time.strftime('%Y-%m-%d', time.gmtime())}"

    def submit(self, circuit, shots, tag):
        from .ibm_a32 import IBMCredentialsError, IBMLimitError
        try:
            return self.client.submit(circuit, backend=self.backend, shots=shots, max_seconds=self.max_seconds, name=tag)["job"]
        except (IBMCredentialsError, IBMLimitError) as exc:  # IBM said no, so there is no job
            raise PlaceUnavailable(f"{self.name}: {exc.message}") from None

    def find(self, tag):
        return next((j["job"] for j in self.client.jobs() if j["name"] == tag), None)

    def state(self, job):
        return self.client.status(job)["state"]

    def counts(self, job):
        return self.client.fetch(job)["programs"][0]["counts"]

    def charge(self, job, shots):
        return self.price(shots)

    def cancel(self, job):
        self.client.cancel(job)


@dataclass(frozen=True)
class Policy:
    """When to use another place, and what is never allowed."""

    max_price: float | None = None  # per measurement
    regions: tuple[str, ...] | None = None
    max_wait: float = 3600.0  # seconds for one job, then it is cancelled and another place is asked
    other_place: bool = True  # False: stay where the run began, so that all numbers come from one device
    tries: int = 3

    def __post_init__(self):
        if not self.max_wait > 0 or type(self.tries) is not int or not 1 <= self.tries <= 20 or isinstance(self.regions, str):
            raise ValidationError("a policy needs a waiting time above 0, 1 to 20 tries and a list of regions")


_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs(name TEXT PRIMARY KEY, id TEXT NOT NULL, state TEXT NOT NULL, owner TEXT, until REAL, result TEXT);
CREATE TABLE IF NOT EXISTS steps(run TEXT, step INTEGER, kind TEXT NOT NULL, digest TEXT NOT NULL, value TEXT, PRIMARY KEY(run, step));
CREATE TABLE IF NOT EXISTS sent(tag TEXT PRIMARY KEY, run TEXT NOT NULL, step INTEGER NOT NULL, attempt INTEGER NOT NULL, place TEXT NOT NULL, shots INTEGER NOT NULL, price REAL NOT NULL, state TEXT NOT NULL, job TEXT, at REAL NOT NULL, note TEXT, ended REAL, result TEXT);
"""
_LEASE = 60.0


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


class HybridRun:
    """What the function of ``run_hybrid`` gets. Every call of ``measure`` and ``keep`` is one numbered step."""

    def __init__(self, path, name: str, places: Sequence[Place], *, policy: Policy | None = None, book: UsageBook | None = None, tenant: str = "local", project: str = "default", residency: Any = None, sleep: Callable[[float], None] = time.sleep):
        self.path, self.name, self.places, self.policy = str(path), _name(name, "a run"), {p.name: p for p in places}, policy or Policy()
        if len(self.places) != len(places) or not places:
            raise ValidationError("give at least one place, each with its own name")
        self.book, self.tenant, self.project, self.residency, self._sleep, self._step, self._owner = book, tenant, project, residency, sleep, 0, uuid.uuid4().hex
        with closing(self._db()) as db, db:
            db.executescript(_SCHEMA)

    def _db(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        return db

    def _hold(self) -> None:
        """Take or renew the right to work on this run, so that two processes never do it at the same time."""
        now = time.time()
        with closing(self._db()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("INSERT OR IGNORE INTO runs VALUES(?,?,'open',NULL,NULL,NULL)", (self.name, uuid.uuid4().hex))
            if not db.execute("UPDATE runs SET owner=?, until=? WHERE name=? AND (owner IS NULL OR owner=? OR until<?)", (self._owner, now + _LEASE, self.name, self._owner, now)).rowcount:
                raise JobStateError(f"another process works on the run {self.name!r}", remediation="Wait until it ends; after a crash the run is free within a minute.")

    def _free(self) -> None:
        with closing(self._db()) as db, db:
            db.execute("UPDATE runs SET owner=NULL, until=NULL WHERE name=? AND owner=?", (self.name, self._owner))

    def _next(self, kind: str, request: Any) -> tuple[int, str, Any]:
        self._hold()
        self._step += 1
        digest = _digest(request)
        with closing(self._db()) as db:
            old = db.execute("SELECT * FROM steps WHERE run=? AND step=?", (self.name, self._step)).fetchone()
        if old is not None and (old["kind"], old["digest"]) != (kind, digest):
            raise VerificationError(f"step {self._step} of the run {self.name!r} is not the same as before the interruption", remediation="Put random and outside values into run.keep, or start a run with another name.")
        return self._step, digest, json.loads(old["value"]) if old is not None else None

    def _store(self, step: int, kind: str, digest: str, value: Any) -> Any:
        text = json.dumps(value, allow_nan=False)
        with closing(self._db()) as db, db:
            db.execute("INSERT OR IGNORE INTO steps VALUES(?,?,?,?,?)", (self.name, step, kind, digest, text))
        return json.loads(text)

    # -------------------------------------------------------------- steps
    def keep(self, name: str, make: Callable[[], Any]) -> Any:
        """The value of ``make()``, computed once in the life of the run. It must be plain JSON data."""
        step, digest, old = self._next("keep", name)
        return old["value"] if old is not None else self._store(step, "keep", digest, {"value": make()})["value"]

    def measure(self, circuit: Any, *, shots: int = 1024) -> dict[str, int]:
        """Counts of a circuit from the first place that can deliver them. Paid at most once."""
        return self.measured(circuit, shots=shots)["counts"]

    def measured(self, circuit: Any, *, shots: int = 1024) -> dict[str, Any]:
        """Like ``measure``, with the place, the job, the price and why other places were passed over."""
        from .interop import as_ir
        c = as_ir(circuit)
        if type(shots) is not int or shots < 1:
            raise ValidationError("give at least one shot")
        step, digest, old = self._next("measure", [json.loads(c.to_json()), shots])
        if old is not None:
            return old
        passed: list[dict[str, str]] = []
        with closing(self._db()) as db:
            rows = [dict(r) for r in db.execute("SELECT * FROM sent WHERE run=? AND step=? ORDER BY attempt", (self.name, step))]
            first = db.execute("SELECT place FROM sent WHERE run=? AND state='done' ORDER BY step, attempt LIMIT 1", (self.name,)).fetchone()
        for r in rows:  # what an earlier process began comes first
            if r["state"] in ("failed", "refused"):
                self._let_go(r, r["note"] or r["state"])  # in case the last process ended just before this
                passed.append({"place": r["place"], "why": r["note"] or r["state"]})
                continue
            out = self._follow(r, c, shots, passed)
            if out is not None:
                return self._store(step, "measure", digest, out)
        attempt = len(rows)
        for round_ in range(self.policy.tries):
            for p in self.places.values():
                if not self.policy.other_place and first is not None and p.name != first["place"]:
                    continue
                why = self._why_not(p, shots)
                if why:
                    if round_ == 0:
                        passed.append({"place": p.name, "why": why})
                    continue
                attempt += 1
                with closing(self._db()) as db, db:
                    # the random id keeps two runs of the same name in different files apart, also at a place that both use
                    id = db.execute("SELECT id FROM runs WHERE name=?", (self.name,)).fetchone()["id"]
                    r = {"tag": f"{self.name}-{id[:12]}-{step}-{attempt}-{digest[:8]}", "run": self.name, "step": step, "attempt": attempt, "place": p.name, "shots": shots, "price": p.price(shots), "state": "intended", "job": None, "at": time.time(), "note": None, "result": None}
                    db.execute("INSERT INTO sent VALUES(:tag,:run,:step,:attempt,:place,:shots,:price,:state,:job,:at,:note,NULL,:result)", r)
                out = self._follow(r, c, shots, passed, new=True)
                if out is not None:
                    return self._store(step, "measure", digest, out)
            if round_ + 1 < self.policy.tries:
                self._sleep(min(30.0, 0.5 * 2 ** round_))
                self._hold()
        raise PlaceUnavailable("no place could run the circuit: " + "; ".join(f"{x['place']}: {x['why']}" for x in passed[-6:]), details={"passed": passed})

    def _why_not(self, p: Place, shots: int) -> str | None:
        if self.policy.regions is not None and p.region not in self.policy.regions:
            return f"region {p.region} is not allowed"
        if self.residency is not None:
            try:
                self.residency.check(self.tenant, p.region)
            except SansqritError as exc:
                return exc.message
        if self.policy.max_price is not None and p.price(shots) > self.policy.max_price:
            return f"costs {p.price(shots):.6g}, allowed are {self.policy.max_price:.6g}"
        try:
            return None if p.online() else "out of service"
        except SansqritError as exc:
            return exc.message
        except OSError as exc:
            return type(exc).__name__

    def _mark(self, r: dict[str, Any], state: str, *, job: str | None = None, note: str | None = None) -> None:
        r.update(state=state, job=job or r["job"], note=note)
        with closing(self._db()) as db, db:
            db.execute("UPDATE sent SET state=?, job=?, note=?, ended=? WHERE tag=?", (state, r["job"], note, time.time() if state == "done" else None, r["tag"]))

    def _let_go(self, r: dict[str, Any], note: str) -> None:
        """Free the held amount of a job that brings nothing. Repeating it changes nothing."""
        if self.book is not None and self.book.known(self.tenant, r["tag"]):
            self.book.release(self.tenant, r["tag"], reason=note)

    def _drop(self, r: dict[str, Any], state: str, note: str, passed: list) -> None:
        self._mark(r, state, note=note)  # first: a job must never be sent again after its money was freed
        self._let_go(r, note)
        passed.append({"place": r["place"], "why": note})

    def _follow(self, r: dict[str, Any], c: Any, shots: int, passed: list, *, new: bool = False) -> dict[str, Any] | None:
        """Bring one intended or sent job to its end. None means: surely no result from there, ask another place."""
        p = self.places.get(r["place"])
        if p is None:
            raise ValidationError(f"the run needs the place {r['place']!r}, where a job was sent before the interruption")
        if r["state"] == "intended":
            job = None if new else p.find(r["tag"])
            if job is None:
                if not new and not p.complete:  # it may still appear there; do not guess
                    self._mark(r, "unclear")
                    raise UnclearSubmission(f"it is not known whether the job {r['tag']} reached {p.name}", details={"tag": r["tag"], "place": p.name})
                if self.book is not None:
                    try:  # repeated after a crash this changes nothing
                        held = self.book.reserve(self.tenant, r["tag"], r["price"], project=self.project, function=f"measure:{p.name}")
                    except SansqritError as exc:
                        self._mark(r, "refused", note=exc.message[:300])
                        raise
                    if held["state"] != "open":
                        raise JobStateError(f"the account of {r['tag']} is {held['state']} although the job was not sent")
                try:
                    job = p.submit(c, shots, r["tag"])
                except (PlaceUnavailable, ValidationError) as exc:  # refused before anything was stored
                    self._drop(r, "refused", exc.message[:300], passed)
                    return None
                except Exception as exc:
                    try:
                        job, sure = p.find(r["tag"]), p.complete
                    except Exception:
                        job, sure = None, False
                    if job is None and sure:  # the place knows all its jobs, and this is none of them
                        self._drop(r, "refused", f"did not take the job ({type(exc).__name__})", passed)
                        return None
                    if job is None:
                        self._mark(r, "unclear")
                        raise UnclearSubmission(f"it is not known whether the job {r['tag']} reached {p.name} ({type(exc).__name__})", details={"tag": r["tag"], "place": p.name}) from None
            self._mark(r, "sent", job=job)
        elif r["state"] == "unclear":
            raise UnclearSubmission(f"it is still not known whether the job {r['tag']} reached {p.name}", details={"tag": r["tag"], "place": p.name})
        if self.book is not None:
            self.book.sent(self.tenant, r["tag"], p.name, r["job"])
        end, pause, stopping = time.monotonic() + self.policy.max_wait, 0.02, False
        while True:
            if r["result"]:  # read by a process that ended before the step was complete; the place may have forgotten the job
                state, known = "done", json.loads(r["result"])
            else:
                state, known = p.state(r["job"]), None
            if known:
                counts, cost = known["counts"], known["cost"]
            elif state == "done":
                counts = {str(k): int(v) for k, v in p.counts(r["job"]).items()}
                if sum(counts.values()) != shots:
                    raise VerificationError(f"{p.name} returned {sum(counts.values())} instead of {shots} shots")
                cost = p.charge(r["job"], shots)
                r["result"] = json.dumps({"counts": counts, "cost": cost})
                with closing(self._db()) as db, db:  # before the payment, so that what is paid can always be delivered
                    db.execute("UPDATE sent SET result=? WHERE tag=?", (r["result"], r["tag"]))
            if state == "done":
                if self.book is not None:
                    self.book.settle(self.tenant, r["tag"], charge=cost)
                self._mark(r, "done")
                return {"counts": counts, "shots": shots, "place": p.name, "job": r["job"], "cost": cost, "passed_over": passed}
            if state in ("failed", "cancelled"):
                self._drop(r, "failed", "took too long and was cancelled" if stopping else f"the job {state}", passed)
                return None
            if not stopping and time.monotonic() > end:
                stopping, end = True, time.monotonic() + 60
                p.cancel(r["job"])
                continue
            if stopping and time.monotonic() > end:
                raise JobTimeoutError(f"{p.name} neither finishes nor cancels the job {r['job']}; no second job is sent while this one may still cost money")
            self._hold()
            self._sleep(pause)
            pause = min(5.0, pause * 1.5)

    def settle_unclear(self, tag: str, job: str | None) -> None:
        """Say what became of an unclear submission: the id of the job at the provider, or None if you made sure that there is none."""
        with closing(self._db()) as db:
            row = db.execute("SELECT * FROM sent WHERE tag=? AND run=?", (tag, self.name)).fetchone()
        if row is None or row["state"] != "unclear":
            raise ValidationError("there is no unclear submission with this tag")
        r = dict(row)
        if job is None:
            self._drop(r, "failed", "did not reach the place", [])
        else:
            self._mark(r, "sent", job=job)
            if self.book is not None:
                self.book.sent(self.tenant, tag, r["place"], job)

    def report(self) -> dict[str, Any]:
        """Steps, jobs and cost of the run. ``one_device`` is False if the numbers come from different places."""
        with closing(self._db()) as db:
            steps = [json.loads(r["value"]) for r in db.execute("SELECT value FROM steps WHERE run=? AND kind='measure' ORDER BY step", (self.name,))]
            sent = [dict(r) for r in db.execute("SELECT tag, step, place, state, job, note FROM sent WHERE run=? ORDER BY step, attempt", (self.name,))]
        used = sorted({s["place"] for s in steps})
        return {"measurements": len(steps), "shots": sum(s["shots"] for s in steps), "cost": money(sum(micros(s["cost"]) for s in steps)), "places": used, "one_device": len(used) < 2, "jobs": sent}


def run_hybrid(path, name: str, work: Callable[[HybridRun], Any], *, places: Sequence[Place], **options: Any) -> Any:
    """Run ``work`` to its end, or go on where an earlier call was interrupted. A finished run returns its stored result."""
    run = HybridRun(path, name, places, **options)
    with closing(run._db()) as db:
        row = db.execute("SELECT state, result FROM runs WHERE name=?", (run.name,)).fetchone()
    if row is not None and row["state"] == "done":
        return json.loads(row["result"])
    run._hold()
    over = threading.Event()

    def renew() -> None:  # a long classical step must not look like a crash
        while not over.wait(_LEASE / 4):
            try:
                run._hold()
            except (SansqritError, sqlite3.Error):
                return
    beat = threading.Thread(target=renew, daemon=True)
    beat.start()
    try:
        out = json.dumps(work(run), allow_nan=False)
        with closing(run._db()) as db, db:
            db.execute("UPDATE runs SET state='done', result=? WHERE name=?", (out, run.name))
        return json.loads(out)
    finally:
        over.set()
        beat.join()
        run._free()


# ------------------------------------------------------------------ deadlines
@dataclass(frozen=True)
class Offer:
    """A place with the waiting times seen there, in seconds, the time the job itself needs, and its price."""

    name: str
    waits: tuple[float, ...]
    run_seconds: float
    price: float
    online: bool = True


def seen_waits(path, place: str, *, last: int = 200) -> tuple[float, ...]:
    """Seconds from sending to the end of the last finished jobs at a place, from the file of ``run_hybrid``. They contain the run time, so use ``run_seconds=0``."""
    with closing(sqlite3.connect(str(path), timeout=30)) as db:
        return tuple(r[0] for r in db.execute("SELECT ended - at FROM sent WHERE place=? AND state='done' AND ended IS NOT NULL ORDER BY ended DESC LIMIT ?", (place, last)))


def chance_in_time(offer: Offer, seconds: float, *, confidence: float = 0.95) -> dict[str, float]:
    """Share of past waits that would have met the limit, and the share that can be relied on with the given confidence (Clopper-Pearson)."""
    from scipy.stats import beta
    n = len(offer.waits)
    good = sum(w + offer.run_seconds <= seconds for w in offer.waits)
    return {"observed": good / n if n else 0.0, "at_least": float(beta.ppf(1 - confidence, good, n - good + 1)) if good else 0.0, "waits": n}


def plan_deadline(offers: Sequence[Offer], seconds: float, *, chance: float = 0.9, budget: float | None = None, confidence: float = 0.95) -> dict[str, Any]:
    """The cheapest place that ends within ``seconds`` with at least the wanted chance.

    The chance is a lower limit from the waits that were seen, so a place with few observations is not trusted: for 0.9 it
    takes 29 waits, all in time. If no place is good enough the answer says so and names the most likely one. It assumes
    that the coming wait is like the past ones.
    """
    if not 0 < chance < 1 or not seconds > 0 or not offers or len({o.name for o in offers}) != len(offers):
        raise ValidationError("give a time, a chance between 0 and 1 and offers with different names")
    table = []
    for o in offers:
        if any(not (math.isfinite(w) and w >= 0) for w in o.waits) or not o.run_seconds >= 0 or not o.price >= 0:
            raise ValidationError(f"the offer {o.name} has times or prices that are not usable")
        e = chance_in_time(o, seconds, confidence=confidence)
        why = "out of service" if not o.online else f"costs {o.price:.6g}, the budget is {budget:.6g}" if budget is not None and o.price > budget else f"only {e['at_least']:.2f} can be relied on" if e["at_least"] < chance else None
        table.append({"name": o.name, "price": o.price, **e, "why_not": why})
    good = [t for t in table if t["why_not"] is None]
    possible = [t for t, o in zip(table, offers) if o.online and (budget is None or o.price <= budget)]
    pick = min(good, key=lambda t: (t["price"], -t["at_least"], t["name"])) if good else max(possible, key=lambda t: (t["at_least"], -t["price"]), default=None)
    return {"place": pick["name"] if pick else None, "meets": bool(good), "price": pick["price"] if pick else None, "table": table}


def deadline_study(waits: Mapping[str, Sequence[float]], *, run_seconds: float, prices: Mapping[str, float], seconds: Sequence[float], chance: float = 0.9, known: int = 60) -> dict[str, Any]:
    """Test the planner on recorded waits: it sees the ``known`` ones before each job and is judged by the wait that came next.

    For comparison: always the cheapest place, and always the place with the shortest mean wait.
    """
    names, length = sorted(waits), min(len(w) for w in waits.values())
    if length <= known:
        raise ValidationError("more waits are needed than the planner may see")
    rows = {k: {"jobs": 0, "in_time": 0, "cost": 0.0} for k in ("planner", "cheapest", "shortest wait")}
    declined = 0
    for limit in seconds:
        for t in range(known, length):
            past = {n: tuple(waits[n][t - known:t]) for n in names}
            plan = plan_deadline([Offer(n, past[n], run_seconds, prices[n]) for n in names], limit, chance=chance)
            if not plan["meets"]:
                declined += 1
                continue
            for who, n in (("planner", plan["place"]), ("cheapest", min(names, key=lambda n: prices[n])), ("shortest wait", min(names, key=lambda n: sum(past[n])))):
                r = rows[who]
                r["jobs"] += 1
                r["in_time"] += int(waits[n][t] + run_seconds <= limit)
                r["cost"] += prices[n]
    for r in rows.values():
        r["share_in_time"], r["mean_cost"] = (r["in_time"] / r["jobs"], r["cost"] / r["jobs"]) if r["jobs"] else (None, None)
    return {"wanted": chance, "declined": declined, **rows}


# ------------------------------------------------------------------ reuse
@dataclass
class Reuse:
    """Totals of a ``CountStore``."""

    asked: int = 0
    measured: int = 0
    saved_cost: float = 0.0
    seconds: list[float] = field(default_factory=list)


class CountStore:
    """Keeps counts of circuits with their angles, so that a point that was measured before is not measured and paid again.

    Counts are used again only for the same circuit, the same place and the same calibration, and only for ``max_age`` seconds.
    If more shots are wanted than are stored, only the missing ones are measured. Counts that are used twice carry the same
    statistical error twice: for independent repetitions use ``fresh=True``.
    """

    def __init__(self, path, *, max_age: float = 86400.0):
        self.path, self.max_age, self.total = str(path), float(max_age), Reuse()
        with closing(sqlite3.connect(self.path, timeout=30)) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS counts(key TEXT, at REAL NOT NULL, shots INTEGER NOT NULL, counts TEXT NOT NULL)")
            db.execute("CREATE INDEX IF NOT EXISTS counts_key ON counts(key, at)")

    def counts(self, circuit: Any, values: Mapping[str, float] | None, place: Place, *, shots: int, fresh: bool = False, max_wait: float = 3600.0, sleep: Callable[[float], None] = time.sleep) -> dict[str, Any]:
        """``{"counts", "shots", "measured_now", "cost"}`` of a circuit template bound to ``values``."""
        from .interop import as_ir
        start = time.perf_counter()
        c = as_ir(circuit)
        c = c.bind({k: float(v) for k, v in values.items()}) if values else c
        if not c.is_bound():
            raise ValidationError("give every parameter a value")
        if type(shots) is not int or shots < 1:
            raise ValidationError("give at least one shot")
        key = _digest([json.loads(c.to_json()), place.name, place.calibration()])
        have: dict[str, int] = {}
        if not fresh:
            with closing(sqlite3.connect(self.path, timeout=30)) as db:
                for (text,) in db.execute("SELECT counts FROM counts WHERE key=? AND at>? ORDER BY at", (key, time.time() - self.max_age)):
                    for k, v in json.loads(text).items():
                        have[k] = have.get(k, 0) + v
        missing, cost = max(0, shots - sum(have.values())), 0.0
        if missing:
            tag, end, pause = f"store-{uuid.uuid4().hex}", time.monotonic() + max_wait, 0.02
            job = place.submit(c, missing, tag)
            while (state := place.state(job)) not in ("done", "failed", "cancelled"):
                if time.monotonic() > end:
                    place.cancel(job)
                    raise JobTimeoutError(f"{place.name} did not finish within {max_wait:g} seconds; the job was cancelled")
                sleep(pause)
                pause = min(5.0, pause * 1.5)
            if state != "done":
                raise JobStateError(f"the job at {place.name} {state}")
            new, cost = place.counts(job), place.charge(job, missing)
            if sum(new.values()) != missing:
                raise VerificationError(f"{place.name} returned {sum(new.values())} instead of {missing} shots")
            with closing(sqlite3.connect(self.path, timeout=30)) as db, db:
                db.execute("INSERT INTO counts VALUES(?,?,?,?)", (key, time.time(), missing, json.dumps(new)))
            for k, v in new.items():
                have[k] = have.get(k, 0) + v
        self.total.asked += shots
        self.total.measured += missing
        self.total.saved_cost += max(0.0, place.price(shots) - cost)
        self.total.seconds.append(time.perf_counter() - start)
        return {"counts": have, "shots": sum(have.values()), "measured_now": missing, "cost": cost}


__all__ = ["Place", "QueuePlace", "SimulatorPlace", "IBMPlace", "Policy", "HybridRun", "run_hybrid", "PlaceUnavailable", "UnclearSubmission", "Offer", "seen_waits", "chance_in_time", "plan_deadline", "deadline_study", "CountStore", "Reuse"]
