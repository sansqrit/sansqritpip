"""Running decisions every day: bounded queues, triggers, workflows that resume, monitoring, spending, value and claims.

Everything is a local library on SQLite files. Names of people are taken as given here; use ``Workspace`` where they must sign in.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import sqlite3
import sys
import tempfile
import threading
import time
from collections import deque
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping, Sequence

from .contracts import stable_hash
from .data_io import Schema
from .errors import BudgetExceededError, JobStateError, ResourceLimitExceeded, SecurityError, ValidationError


def _number(x: Any, what: str, low: float = -math.inf) -> float:
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or x < low:
        raise ValidationError(f"{what} must be a finite number" + (f" of at least {low:g}" if low > -math.inf else ""))
    return float(x)


def _text(x: Any, what: str) -> str:
    if not isinstance(x, str) or not x.strip() or len(x) > 2000:
        raise ValidationError(f"{what} must be a text")
    return x.strip()


def _dump(x: Any) -> str:
    try:
        return json.dumps(x, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError, RecursionError):
        raise ValidationError("only JSON data can be stored") from None


class _Db:
    def __init__(self, path, script: str):
        self.path = str(path)
        with self.open() as c:
            c.executescript(script)

    @contextmanager
    def open(self) -> Iterator[sqlite3.Connection]:
        """One transaction that takes the write lock at its start."""
        with closing(sqlite3.connect(self.path, timeout=30, isolation_level=None)) as c:
            c.row_factory = sqlite3.Row
            c.execute("PRAGMA synchronous=FULL")
            c.execute("BEGIN IMMEDIATE")
            try:
                yield c
            except BaseException:
                if c.in_transaction:
                    c.execute("ROLLBACK")
                raise
            if c.in_transaction:
                c.execute("COMMIT")


@contextmanager
def _exclusive(path: str) -> Iterator[bool]:
    """True for one holder at a time among all processes on this computer. The system frees it when the holder ends or crashes."""
    with closing(sqlite3.connect(path, timeout=0, isolation_level=None)) as c:
        try:
            c.execute("BEGIN EXCLUSIVE")
        except sqlite3.OperationalError as exc:
            if "locked" not in str(exc):
                raise
            yield False
            return
        yield True


# ------------------------------------------------------------------ backpressure
class ByteQueue:
    """A queue between threads that holds at most ``max_bytes`` of messages, so that a burst cannot fill the memory.

    When it is full, ``put`` waits (``full="wait"``) or raises ResourceLimitExceeded (``full="refuse"``). Nothing is dropped
    silently. The bound covers the stored messages with their object overhead, not what producers hold themselves.
    """

    def __init__(self, max_bytes: int, *, full: str = "wait"):
        if type(max_bytes) is not int or max_bytes < 1024 or full not in ("wait", "refuse"):
            raise ValidationError("a queue needs at least 1024 bytes, and full must be 'wait' or 'refuse'")
        self.max_bytes, self.full = max_bytes, full
        self._items: deque[bytes] = deque()
        self._size = self._peak = self._in = self._refused = 0
        self._closed = False
        self._cond = threading.Condition()

    def put(self, message: Any, *, timeout: float | None = None) -> None:
        data = _dump(message).encode()
        size = sys.getsizeof(data) + 16
        with self._cond:
            if size > self.max_bytes:
                self._refused += 1
                raise ResourceLimitExceeded(f"one message of {size} bytes is larger than the queue")
            fits = lambda: self._closed or self._size + size <= self.max_bytes
            if not fits() and (self.full == "refuse" or not self._cond.wait_for(fits, timeout)):
                self._refused += 1
                raise ResourceLimitExceeded("the queue is full; the message was not taken")
            if self._closed:
                raise JobStateError("the queue is closed")
            self._items.append(data)
            self._size += size
            self._in += 1
            self._peak = max(self._peak, self._size)
            self._cond.notify_all()

    def close(self) -> None:
        """No more messages; those in the queue can still be read."""
        with self._cond:
            self._closed = True
            self._cond.notify_all()

    def __iter__(self) -> Iterator[Any]:
        while True:
            with self._cond:
                self._cond.wait_for(lambda: self._items or self._closed)
                if not self._items:
                    return
                data = self._items.popleft()
                self._size -= sys.getsizeof(data) + 16
                self._cond.notify_all()
            yield json.loads(data)

    def stats(self) -> dict[str, int]:
        with self._cond:
            return {"messages": len(self._items), "bytes": self._size, "peak_bytes": self._peak, "accepted": self._in, "refused": self._refused, "max_bytes": self.max_bytes}


def summarise_csv(path, *, by: str, value: str, max_groups: int = 50_000, max_line: int = 1 << 20) -> Iterator[dict[str, Any]]:
    """Count, sum, smallest and largest ``value`` per ``by`` of a CSV file of any length, in the order of ``by``.

    The file is read line by line. At most ``max_groups`` groups are held in memory; further ones go to a temporary file.
    Sums are floating-point sums. Rows with an empty or invalid number are an error that names the line.
    """
    if type(max_groups) is not int or max_groups < 1:
        raise ValidationError("max_groups must be positive")

    def lines(f):
        while line := f.readline(max_line + 1):
            if len(line) > max_line:
                raise ResourceLimitExceeded(f"a line is longer than {max_line} characters")
            yield line

    with tempfile.TemporaryDirectory() as d, closing(sqlite3.connect(str(Path(d) / "groups.db"), isolation_level=None)) as c:
        c.execute("PRAGMA journal_mode=OFF")
        c.execute("PRAGMA cache_size=-4096")
        c.execute("CREATE TABLE g(k TEXT PRIMARY KEY, n INTEGER, s REAL, lo REAL, hi REAL) WITHOUT ROWID")
        groups: dict[str, list[float]] = {}

        def flush():
            c.execute("BEGIN")
            c.executemany("INSERT INTO g VALUES(?,?,?,?,?) ON CONFLICT(k) DO UPDATE SET n=n+excluded.n, s=s+excluded.s, lo=min(lo,excluded.lo), hi=max(hi,excluded.hi)", ((k, *v) for k, v in groups.items()))
            c.execute("COMMIT")
            groups.clear()

        with open(path, encoding="utf-8-sig", newline="") as f:
            reader = csv.reader(lines(f), strict=True)
            head = next(reader, [])
            if head.count(by) != 1 or head.count(value) != 1:
                raise ValidationError(f"the file needs exactly one column {by!r} and one column {value!r}")
            i, j = head.index(by), head.index(value)
            try:
                for row in reader:
                    if not row:
                        continue
                    if len(row) != len(head):
                        raise ValidationError(f"line {reader.line_num} has {len(row)} fields instead of {len(head)}")
                    try:
                        x = float(row[j])
                    except ValueError:
                        x = math.nan
                    if not math.isfinite(x):
                        raise ValidationError(f"line {reader.line_num}: {value} is not a number")
                    g = groups.get(row[i])
                    if g is None:
                        if len(groups) >= max_groups:
                            flush()
                        groups[row[i]] = [1, x, x, x]
                    else:
                        g[0] += 1
                        g[1] += x
                        g[2] = min(g[2], x)
                        g[3] = max(g[3], x)
            except csv.Error as exc:
                raise ValidationError(f"line {reader.line_num}: {exc}") from None
        flush()
        for k, n, s, lo, hi in c.execute("SELECT * FROM g ORDER BY k"):
            yield {by: k, "count": n, "sum": s, "min": lo, "max": hi}


# ------------------------------------------------------------------ schema changes
def compare_schemas(old: Schema, new: Schema) -> dict[str, Any]:
    """What changes between two versions of a schema, and whether data and programs of the old version keep their meaning.

    ``compatible``: only optional fields were added, or whole numbers became decimals. ``review``: a description or an alias
    changed, which may mean another meaning. ``breaking``: everything else, such as a new unit, type, default or limit.
    """
    a, b = {f.name: f for f in old.fields}, {f.name: f for f in new.fields}
    out: list[dict[str, str]] = []
    add = lambda name, what, level: out.append({"field": name, "change": what, "level": level})
    for name in sorted(a.keys() - b.keys()):
        renamed = [f.name for f in new.fields if name in f.aliases and f.name not in a]
        add(name, f"renamed to {renamed[0]}" if renamed else "removed", "breaking")
    for name in sorted(b.keys() - a.keys()):
        f = b[name]
        taken = [o.name for o in old.fields if name in o.aliases]
        if taken:
            add(name, f"added, but it was another name of {taken[0]}", "breaking")
        else:
            add(name, "added as required" if f.required else "added as optional", "breaking" if f.required else "compatible")
    for name in sorted(a.keys() & b.keys()):
        f, g = a[name], b[name]
        if f.type != g.type:
            add(name, f"type {f.type} became {g.type}", "compatible" if (f.type, g.type) == ("int", "float") else "breaking")
        if f.unit != g.unit:
            add(name, f"unit {f.unit} became {g.unit}", "breaking")
        if f.required != g.required:
            add(name, "became required" if g.required else "became optional", "breaking")
        if f.default != g.default or type(f.default) is not type(g.default):
            add(name, f"default {f.default!r} became {g.default!r}", "breaking")
        if (f.minimum, f.maximum) != (g.minimum, g.maximum):
            add(name, f"limits {f.minimum}..{f.maximum} became {g.minimum}..{g.maximum}", "breaking")
        if f.description != g.description or f.aliases != g.aliases:
            add(name, "description or aliases changed", "review")
    levels = {c["level"] for c in out}
    return {"changes": out, "verdict": next((x for x in ("breaking", "review", "compatible") if x in levels), "same")}


def accept_rows(rows: Iterable[Mapping[str, Any]], schema: Schema) -> dict[str, Any]:
    """Check arriving rows against the agreed schema. New fields are reported and left out; nothing is converted or guessed.

    A missing required field, another type, a value outside the limits or a known field under one of its aliases is an error:
    the sender changed something that may carry another meaning.
    """
    known = {f.name: f for f in schema.fields}
    alias = {a: f.name for f in schema.fields for a in f.aliases if a not in known}
    types = {"float": (int, float), "int": (int,), "str": (str,), "bool": (bool,), "list": (list, tuple)}
    out, new, defaults = [], {}, {}
    for i, r in enumerate(rows):
        for k in r.keys() - known.keys():
            if k in alias:
                raise ValidationError(f"row {i}: {alias[k]!r} arrived as {k!r}; confirm that the meaning is the same", code="SQ-258")
            new.setdefault(k, set()).add(type(r[k]).__name__)
        o = {}
        for name, f in known.items():
            v = r.get(name)
            if v is None:
                if f.required:
                    raise ValidationError(f"row {i}: the required field {name!r} is missing", code="SQ-258")
                if f.default is not None:
                    defaults[name] = defaults.get(name, 0) + 1
                o[name] = f.default
                continue
            if not isinstance(v, types[f.type]) or isinstance(v, bool) != (f.type == "bool") or isinstance(v, float) and not math.isfinite(v):
                raise ValidationError(f"row {i}: {name!r} is {type(v).__name__}, not {f.type}", code="SQ-258")
            if f.minimum is not None and v < f.minimum or f.maximum is not None and v > f.maximum:
                raise ValidationError(f"row {i}: {name!r} = {v} is outside {f.minimum}..{f.maximum}", code="SQ-258")
            o[name] = v
        out.append(o)
    return {"rows": out, "new_fields": {k: sorted(v) for k, v in sorted(new.items())}, "defaults_used": defaults}


# ------------------------------------------------------------------ triggers
class Trigger:
    """Decides when collected events start a run: never two at once, and never a storm of runs.

        with trigger.run() as events:
            if events: ...            # None when no run is due

    A run is due when there are events, none arrived for ``quiet`` seconds (or the first one waits for ``max_wait``), the last
    start is ``min_interval`` ago and there were fewer than ``max_per_hour`` starts. Events that arrive during a run belong to the
    next one. If a run fails or its process dies, its events stay and are delivered again, so actions must tolerate repetition.
    """

    def __init__(self, path, *, quiet: float = 5.0, max_wait: float = 60.0, min_interval: float = 30.0, max_per_hour: int = 60, max_pending: int = 100_000, clock: Callable[[], float] = time.time):
        for x, what in ((quiet, "quiet"), (max_wait, "max_wait"), (min_interval, "min_interval")):
            _number(x, what, 0)
        if type(max_per_hour) is not int or max_per_hour < 1 or type(max_pending) is not int or max_pending < 1 or max_wait < quiet:
            raise ValidationError("max_per_hour and max_pending must be positive, and max_wait at least as long as quiet")
        self.quiet, self.max_wait, self.min_interval, self.max_per_hour, self.max_pending, self.clock = quiet, max_wait, min_interval, max_per_hour, max_pending, clock
        self._db = _Db(path, "CREATE TABLE IF NOT EXISTS events(n INTEGER PRIMARY KEY AUTOINCREMENT, id TEXT UNIQUE NOT NULL, data TEXT NOT NULL, at REAL NOT NULL, done REAL);"
                             "CREATE TABLE IF NOT EXISTS starts(at REAL NOT NULL, outcome TEXT NOT NULL);")

    def event(self, id: str, data: Any = None) -> bool:
        """Store an event. False if this id was already stored in the last seven days."""
        text, now = _dump(data), self.clock()
        with self._db.open() as c:
            c.execute("DELETE FROM events WHERE done < ?", (now - 7 * 86400,))
            old = c.execute("SELECT data FROM events WHERE id=?", (_text(id, "the id"),)).fetchone()
            if old:
                if old["data"] != text:
                    raise ValidationError(f"event {id!r} was already stored with other data")
                return False
            if c.execute("SELECT count(*) FROM events WHERE done IS NULL").fetchone()[0] >= self.max_pending:
                raise ResourceLimitExceeded(f"{self.max_pending} events are waiting")
            c.execute("INSERT INTO events(id, data, at) VALUES(?,?,?)", (id, text, now))
        return True

    def _due(self, c, now: float) -> tuple[str, int]:
        n, first, last, top = c.execute("SELECT count(*), min(at), max(at), max(n) FROM events WHERE done IS NULL").fetchone()
        if not n:
            return "no events", 0
        if now - last < self.quiet and now - first < self.max_wait:
            return "waiting for more events", 0
        start = c.execute("SELECT max(at) FROM starts").fetchone()[0]
        if start is not None and now - start < self.min_interval:
            return "the last run started too recently", 0
        if c.execute("SELECT count(*) FROM starts WHERE at > ?", (now - 3600,)).fetchone()[0] >= self.max_per_hour:
            return "the limit of runs per hour is reached", 0
        return "due", top

    def why(self) -> str:
        """Why the next run starts or does not start now."""
        with self._db.open() as c:
            return self._due(c, self.clock())[0]

    @contextmanager
    def run(self) -> Iterator[list[dict[str, Any]] | None]:
        with _exclusive(self._db.path + ".run") as mine:
            if not mine:
                yield None
                return
            now = self.clock()
            with self._db.open() as c:
                state, top = self._due(c, now)
                if state == "due":
                    rows = c.execute("SELECT id, data, at FROM events WHERE done IS NULL AND n <= ? ORDER BY n", (top,)).fetchall()
                    c.execute("DELETE FROM starts WHERE at < ?", (now - 86400,))
                    start = c.execute("INSERT INTO starts VALUES(?, 'started')", (now,)).lastrowid
            if state != "due":
                yield None
                return
            try:
                yield [{"id": r["id"], "data": json.loads(r["data"]), "at": r["at"]} for r in rows]
            except BaseException:
                with self._db.open() as c:
                    c.execute("UPDATE starts SET outcome='failed' WHERE rowid=?", (start,))
                raise
            with self._db.open() as c:
                c.execute("UPDATE events SET done=? WHERE done IS NULL AND n <= ?", (self.clock(), top))
                c.execute("UPDATE starts SET outcome='done' WHERE rowid=?", (start,))


# ------------------------------------------------------------------ workflows
class NotDone(Exception):
    """Raised by an action to say that it certainly had no effect, so that it may be repeated."""


@dataclass(frozen=True)
class Task:
    """One step of a workflow. ``call`` receives the results of ``needs`` by name, and ``inputs``, and returns JSON data.

    ``repeatable=False`` marks actions with an outside effect, such as an order. Raise ``version`` when the code changes meaning.
    """
    id: str
    call: Callable[..., Any]
    needs: tuple[str, ...] = ()
    repeatable: bool = True
    version: str = "1"


class Workflow:
    """Steps whose results are stored, so that a run continues after a failure or crash where it stopped.

    Finished steps are not repeated while their version, the inputs and the results they use are the same. If an action that must
    not be repeated was interrupted, nobody knows whether it took effect: the run stops until ``settle`` says what happened.
    An empty lock file per run stays beside the database.
    """

    def __init__(self, path, name: str, tasks: Sequence[Task]):
        self.name, self.tasks = _text(name, "the name"), list(tasks)
        seen: set[str] = set()
        for t in self.tasks:
            if t.id in seen or t.id == "inputs" or not str(t.id).isidentifier() or set(t.needs) - seen:
                raise ValidationError(f"step {t.id!r}: names must be unique identifiers, and needed steps must come before")
            seen.add(t.id)
        self._db = _Db(path, "CREATE TABLE IF NOT EXISTS steps(flow TEXT, run TEXT, step TEXT, digest TEXT, state TEXT, result TEXT, starts INTEGER, seconds REAL, PRIMARY KEY(flow, run, step));")

    def _row(self, run: str, step: str):
        with self._db.open() as c:
            return c.execute("SELECT * FROM steps WHERE flow=? AND run=? AND step=?", (self.name, run, step)).fetchone()

    def _save(self, run: str, t: Task, digest: str, state: str, result: str | None = None, seconds: float | None = None) -> None:
        with self._db.open() as c:
            c.execute("INSERT INTO steps VALUES(?,?,?,?,?,?,1,?) ON CONFLICT(flow, run, step) DO UPDATE SET digest=excluded.digest, state=excluded.state, result=excluded.result, seconds=excluded.seconds, starts=starts+(excluded.state='running')",
                      (self.name, run, t.id, digest, state, result, seconds))

    def run(self, run: str, inputs: Any = None) -> dict[str, Any]:
        """Run or continue ``run``. Returns the results by step, and which steps were run now or taken from before."""
        _text(run, "the run")
        lock = f"{self._db.path}.{stable_hash([self.name, run])[-16:]}.run"
        with _exclusive(lock) as mine:
            if not mine:
                raise JobStateError(f"run {run!r} is active in another process")
            inputs = json.loads(_dump(inputs))
            results: dict[str, Any] = {}
            digests: dict[str, str] = {}
            done, reused = [], []
            for t in self.tasks:
                digest = stable_hash([t.id, t.version, inputs, [[n, digests[n], results[n]] for n in t.needs]])
                old = self._row(run, t.id)
                if old and old["state"] == "done" and old["digest"] == digest:
                    results[t.id], digests[t.id] = json.loads(old["result"]), digest
                    reused.append(t.id)
                    continue
                if old and not t.repeatable:
                    if old["state"] == "done":
                        raise JobStateError(f"step {t.id!r} already took effect with other inputs; start a new run")
                    if old["state"] == "running":
                        raise JobStateError(f"step {t.id!r} was interrupted and may have taken effect; find out and call settle()", details={"run": run, "step": t.id})
                self._save(run, t, digest, "running")
                start = time.perf_counter()
                try:
                    # Copies, so that a step cannot change what later steps and a resumed run see.
                    result = _dump(t.call(inputs=json.loads(_dump(inputs)), **{n: json.loads(_dump(results[n])) for n in t.needs}))
                except NotDone:
                    self._save(run, t, digest, "failed")
                    raise
                except BaseException:
                    if t.repeatable:
                        self._save(run, t, digest, "failed")
                    raise
                self._save(run, t, digest, "done", result, time.perf_counter() - start)
                results[t.id], digests[t.id] = json.loads(result), digest
                done.append(t.id)
            return {"results": results, "ran": done, "reused": reused}

    def settle(self, run: str, step: str, *, happened: bool, result: Any = None) -> None:
        """Record what became of an interrupted action: it took effect with ``result``, or it did not and may run again."""
        text = _dump(result)
        with self._db.open() as c:
            n = c.execute("UPDATE steps SET state=?, result=? WHERE flow=? AND run=? AND step=? AND state='running'", ("done" if happened else "failed", text if happened else None, self.name, run, step)).rowcount
        if not n:
            raise JobStateError(f"step {step!r} of run {run!r} is not interrupted")

    def status(self, run: str) -> list[dict[str, Any]]:
        out = []
        for t in self.tasks:
            r = self._row(run, t.id)
            out.append({"step": t.id, "state": r["state"] if r else "waiting", "starts": r["starts"] if r else 0, "seconds": r["seconds"] if r else None})
        return out


# ------------------------------------------------------------------ monitoring
def percentile(values: Sequence[float], p: float) -> float | None:
    """Nearest-rank percentile, or None if there are too few values to have one above it (100 are needed for the 99th)."""
    if not 0 < p < 100:
        raise ValidationError("a percentile is between 0 and 100")
    n = len(values)
    if n * (100 - p) < 100 - 1e-9:
        return None
    return sorted(values)[math.ceil(n * p / 100 - 1e-12) - 1]


def job_times(status: Mapping[str, Any], result: Any = None) -> dict[str, float]:
    """Where the time of an ended job of ``JobQueue`` went, from its stored events. The parts add up to the time since ``submit``.

    ``queue`` is waiting for a worker, ``failed attempts`` and ``retry wait`` the cost of failures, ``compute`` the time of the
    function itself, and ``transfer`` the rest of the successful attempt: starting the process, passing inputs, storing results.
    Without ``result`` the last two are reported together as ``last attempt``.
    """
    out = {"queue": 0.0, "retry wait": 0.0, "failed attempts": 0.0}
    waiting, since = "queue", None
    for e in status["events"]:
        if e["event"] in ("submitted", "requeued", "retry", "dead", "done", "started", "cancelled"):
            if since is not None:
                key = waiting if e["event"] != "done" else "last attempt"
                out[key] = out.get(key, 0.0) + max(0.0, e["at"] - since)
            waiting = {"started": "failed attempts", "retry": "retry wait"}.get(e["event"], "queue")
            since = e["at"]
    if status["state"] not in ("done", "dead", "cancelled"):
        raise JobStateError(f"job {status['id']} has not ended")
    if result is not None and "last attempt" in out:
        whole = out.pop("last attempt")
        out["compute"] = min(whole, float(result.passport.runtime_seconds))
        out["transfer"] = whole - out["compute"]
    return out


@dataclass
class Rule:
    """Raise an alert when ``metric`` is above ``above`` for ``times`` checks in a row; it ends at or below ``clear``."""
    metric: str
    above: float
    clear: float | None = None
    times: int = 1
    _count: int = field(default=0, repr=False)
    _active: bool = field(default=False, repr=False)

    def __post_init__(self):
        _number(self.above, "above")
        self.clear = self.above if self.clear is None else _number(self.clear, "clear")
        if self.clear > self.above or type(self.times) is not int or self.times < 1:
            raise ValidationError("clear must not be higher than above, and times must be positive")


class Monitor:
    """Times of the parts of each decision, percentiles from event to decision, and alerts.

        with monitor.decision(since=event_time) as d:
            with d.stage("queue"): ...
            with d.stage("compute"): ...
        monitor.report()

    ``since`` is a time of ``clock``, so waiting before the work counts. Failed decisions are counted and included. The newest
    ``window`` decisions are kept. ``send`` receives alerts; if it fails, the alert is offered again at the next check.
    """

    def __init__(self, *, rules: Sequence[Rule] = (), send: Callable[[dict[str, Any]], None] | None = None, target_seconds: float | None = None, window: int = 10_000, clock: Callable[[], float] = time.time):
        self.rules, self.send, self.target, self.clock = list(rules), send, target_seconds, clock
        self._done: deque[dict[str, Any]] = deque(maxlen=window)
        self._unsent: deque[dict[str, Any]] = deque(maxlen=1000)
        self._lock = threading.Lock()

    @contextmanager
    def decision(self, *, since: float | None = None):
        start = self.clock()
        if since is not None and since > start:
            raise ValidationError("the event lies in the future; the clocks differ")
        clock = self.clock
        entry: dict[str, Any] = {"stages": {}, "ok": False}

        class Timing:
            @contextmanager
            def stage(self, name: str):
                t = clock()
                try:
                    yield
                finally:
                    entry["stages"][name] = entry["stages"].get(name, 0.0) + clock() - t

        try:
            yield Timing()
            entry["ok"] = True
        finally:
            entry["total"] = clock() - (start if since is None else since)
            if since is not None:
                entry["stages"]["before start"] = start - since
            with self._lock:
                self._done.append(entry)

    def record(self, stages: Mapping[str, float], *, ok: bool = True) -> None:
        """Add a decision that was timed elsewhere, such as ``job_times(queue.status(job), queue.result(job))``."""
        times = {str(k): _number(v, k, 0) for k, v in stages.items()}
        with self._lock:
            self._done.append({"stages": times, "ok": ok, "total": math.fsum(times.values())})

    def report(self) -> dict[str, Any]:
        with self._lock:
            done = list(self._done)
        total = [e["total"] for e in done]
        names = sorted({n for e in done for n in e["stages"]})
        table = lambda v: {f"p{p}": percentile(v, p) for p in (50, 90, 95, 99)} | {"max": max(v, default=None)}
        out = {"decisions": len(done), "failed": sum(not e["ok"] for e in done), "end_to_end": table(total), "stages": {n: table([e["stages"].get(n, 0.0) for e in done]) for n in names}}
        out["other"] = table([e["total"] - sum(e["stages"].values()) for e in done])
        if self.target is not None:
            out["within_target"] = sum(e["ok"] and e["total"] <= self.target for e in done) / len(done) if done else None
        return out

    def metrics(self) -> dict[str, float]:
        r = self.report()
        out = {"failed_share": r["failed"] / r["decisions"]} if r["decisions"] else {}
        out |= {k: v for k, v in r["end_to_end"].items() if v is not None}
        return out | {f"{n}.{k}": v for n, t in r["stages"].items() for k, v in t.items() if v is not None}

    def check(self, extra: Mapping[str, float] | None = None) -> list[dict[str, Any]]:
        """Apply the rules to the current metrics and to ``extra``. An unknown metric is reported as an alert as well."""
        now, values, out = self.clock(), {**self.metrics(), **(extra or {})}, []
        with self._lock:
            for r in self.rules:
                v = values.get(r.metric)
                bad = v is None or not math.isfinite(v) or v > r.above
                r._count = r._count + 1 if bad else 0
                if not r._active and r._count >= r.times:
                    r._active = True
                    out.append({"metric": r.metric, "state": "alert" if v is not None else "no data", "value": v, "limit": r.above, "at": now})
                elif r._active and v is not None and v <= r.clear:
                    r._active = False
                    out.append({"metric": r.metric, "state": "ended", "value": v, "limit": r.clear, "at": now})
            self._unsent.extend(out)
            while self.send and self._unsent:
                try:
                    self.send(self._unsent[0])
                except Exception:  # the receiver is down: keep the alert for the next check
                    break
                self._unsent.popleft()
        return out

    @property
    def unsent(self) -> int:
        return len(self._unsent)


# ------------------------------------------------------------------ spending and value
class SpendGate:
    """Paid work needs a price first, and a second person's approval above a limit.

    ``order`` asks the tariff table for a price. ``run`` starts the action once, and only if the price is at most ``free_up_to``
    or approved, unchanged, and fits into ``total`` with everything already spent or reserved.
    """

    def __init__(self, path, *, free_up_to: float, total: float, currency: str = "USD"):
        self.free, self.total, self.currency = _number(free_up_to, "free_up_to", 0), _number(total, "total", 0), currency
        self._db = _Db(path, "CREATE TABLE IF NOT EXISTS orders(id INTEGER PRIMARY KEY AUTOINCREMENT, by TEXT, purpose TEXT, request TEXT, price REAL, basis TEXT, state TEXT, approver TEXT, spent REAL);")

    def _quote(self, request: Mapping[str, Any]):
        from .preflight import quote
        q = quote(**request)
        if q.currency != self.currency:
            raise ValidationError(f"the price is in {q.currency}, the budget in {self.currency}")
        return q

    def order(self, by: str, purpose: str, **request: Any) -> dict[str, Any]:
        """``request`` holds the arguments of ``preflight.quote``: provider, device, shots, tasks and so on."""
        for k in ("shots", "tasks", "minutes", "one_qubit_gates", "two_qubit_gates"):
            if request.get(k) is not None:
                _number(request[k], k, 0)
        q = self._quote(request)
        state = "ready" if q.amount <= self.free else "needs approval"
        with self._db.open() as c:
            id = c.execute("INSERT INTO orders(by, purpose, request, price, basis, state) VALUES(?,?,?,?,?,?)", (_text(by, "the name"), _text(purpose, "the purpose"), _dump(request), q.amount, q.basis, state)).lastrowid
        return self.status(id)

    def status(self, id: int) -> dict[str, Any]:
        with self._db.open() as c:
            r = c.execute("SELECT * FROM orders WHERE id=?", (id,)).fetchone()
        if r is None:
            raise ValidationError(f"there is no order {id}")
        return dict(r) | {"request": json.loads(r["request"])}

    def decide(self, id: int, by: str, *, approve: bool, price: float) -> dict[str, Any]:
        """``price`` is the amount the approver saw; another amount than the order's is refused."""
        r = self.status(id)
        if _text(by, "the name").casefold() == r["by"].casefold():
            raise SecurityError("nobody approves their own order", code="SQ-705")
        if price != r["price"]:
            raise ValidationError(f"the price of the order is {r['price']}, not {price}")
        with self._db.open() as c:
            if not c.execute("UPDATE orders SET state=?, approver=? WHERE id=? AND state='needs approval'", ("ready" if approve else "refused", by.strip(), id)).rowcount:
                raise JobStateError(f"order {id} does not wait for approval")
        return self.status(id)

    def spent(self) -> dict[str, float]:
        with self._db.open() as c:
            done, open_ = c.execute("SELECT coalesce(sum(spent), 0), coalesce(sum(CASE WHEN spent IS NULL AND state='started' THEN price END), 0) FROM orders").fetchone()
        return {"spent": done, "reserved": open_, "left": self.total - done - open_}

    def run(self, id: int, action: Callable[[], tuple[Any, float]]) -> Any:
        """``action`` returns its result and the amount charged. An order starts once; after a crash its price stays reserved."""
        r = self.status(id)
        if r["state"] == "needs approval":
            raise BudgetExceededError(f"order {id} costs {r['price']:.2f} {self.currency} and needs approval above {self.free:.2f}")
        if self._quote(r["request"]).amount != r["price"]:
            raise JobStateError("the price has changed since the order; order again")
        with self._db.open() as c:
            used = c.execute("SELECT coalesce(sum(coalesce(spent, price)), 0) FROM orders WHERE state IN ('started', 'done')").fetchone()[0]
            if used + r["price"] > self.total + 1e-9:
                raise BudgetExceededError(f"{r['price']:.2f} does not fit into the remaining {self.total - used:.2f} {self.currency}")
            if not c.execute("UPDATE orders SET state='started' WHERE id=? AND state='ready'", (id,)).rowcount:
                raise JobStateError(f"order {id} is {r['state']} and cannot start")
        result, charged = action()
        charged = _number(charged, "the charged amount", 0)
        with self._db.open() as c:
            c.execute("UPDATE orders SET state='done', spent=? WHERE id=?", (charged, id))
        return result


class ValueLedger:
    """Expected and measured value of each use case, kept apart.

    A forecast is a range with its basis. A realized value is computed from a measured baseline and a measured result over a
    period, with the digest of the evidence. Entries are not changed; ``replaces`` corrects an earlier one. Totals never mix both.
    """

    def __init__(self, path):
        self._db = _Db(path, "CREATE TABLE IF NOT EXISTS entries(id INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT, usecase TEXT, currency TEXT, low REAL, amount REAL, high REAL, start TEXT, stop TEXT, basis TEXT, evidence TEXT, by TEXT, replaces INTEGER UNIQUE);")

    def _add(self, *row: Any) -> int:
        with self._db.open() as c:
            replaces = row[-1]
            if replaces is not None:
                old = c.execute("SELECT kind, usecase FROM entries WHERE id=?", (replaces,)).fetchone()
                if old is None or tuple(old) != (row[0], row[1]):
                    raise ValidationError("an entry can only replace one of the same kind and use case")
            if row[0] == "realized":
                for r in c.execute("SELECT id, start, stop FROM entries WHERE kind='realized' AND usecase=? AND id NOT IN (SELECT replaces FROM entries WHERE replaces IS NOT NULL)", (row[1],)):
                    if r["id"] != replaces and row[6] < r["stop"] and r["start"] < row[7]:
                        raise ValidationError(f"the period overlaps with entry {r['id']}; value would be counted twice")
            try:
                return c.execute("INSERT INTO entries(kind, usecase, currency, low, amount, high, start, stop, basis, evidence, by, replaces) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)", row).lastrowid
            except sqlite3.IntegrityError:
                raise ValidationError(f"entry {replaces} was already replaced") from None

    @staticmethod
    def _period(start: str, stop: str) -> tuple[str, str]:
        from datetime import date
        try:
            a, b = date.fromisoformat(start), date.fromisoformat(stop)
        except (TypeError, ValueError):
            raise ValidationError("dates are written as YYYY-MM-DD") from None
        if a >= b:
            raise ValidationError("the period must end after its start")
        return a.isoformat(), b.isoformat()

    def forecast(self, usecase: str, *, low: float, expected: float, high: float, start: str, stop: str, basis: str, by: str, currency: str = "USD", replaces: int | None = None) -> int:
        if not _number(low, "low") <= _number(expected, "expected") <= _number(high, "high"):
            raise ValidationError("low, expected and high must be in order")
        return self._add("forecast", _text(usecase, "the use case"), currency, low, expected, high, *self._period(start, stop), _text(basis, "the basis"), None, _text(by, "the name"), replaces)

    def realized(self, usecase: str, *, baseline_cost: float, measured_cost: float, running_cost: float, start: str, stop: str, basis: str, evidence: bytes, by: str, currency: str = "USD", replaces: int | None = None) -> int:
        """Value = baseline cost - measured cost - cost of running the solution. It may be negative."""
        if not isinstance(evidence, bytes) or not evidence:
            raise ValidationError("a realized value needs the bytes of its evidence, such as the report it was read from")
        from datetime import date
        a, b = self._period(start, stop)
        if b > date.today().isoformat():
            raise ValidationError("the period has not ended; use forecast()")
        value = _number(baseline_cost, "baseline_cost", 0) - _number(measured_cost, "measured_cost", 0) - _number(running_cost, "running_cost", 0)
        return self._add("realized", _text(usecase, "the use case"), currency, None, value, None, a, b, _text(basis, "the basis"), hashlib.sha256(evidence).hexdigest(), _text(by, "the name"), replaces)

    def entries(self) -> list[dict[str, Any]]:
        with self._db.open() as c:
            return [dict(r) for r in c.execute("SELECT * FROM entries ORDER BY id")]

    def report(self) -> list[dict[str, Any]]:
        """Per use case and currency: the forecast range and, separately, the realized value with its number of measured periods."""
        rows = self.entries()
        gone = {r["replaces"] for r in rows}
        out: dict[tuple[str, str], dict[str, Any]] = {}
        for r in rows:
            if r["id"] in gone:
                continue
            o = out.setdefault((r["usecase"], r["currency"]), {"usecase": r["usecase"], "currency": r["currency"], "forecast": None, "realized": None, "periods_measured": 0})
            if r["kind"] == "forecast":
                f = o["forecast"] or [0.0, 0.0, 0.0]
                o["forecast"] = [f[0] + r["low"], f[1] + r["amount"], f[2] + r["high"]]
            else:
                o["realized"] = (o["realized"] or 0.0) + r["amount"]
                o["periods_measured"] += 1
        return [out[k] for k in sorted(out)]


# ------------------------------------------------------------------ claims
CLAIMS = ("faster", "better", "quantum advantage")


def _sign_test(wins: int, losses: int) -> float:
    """One-sided probability of at least this many wins if both sides were equal."""
    n = wins + losses
    return sum(math.comb(n, k) for k in range(wins, n + 1)) / 2 ** n if n else 1.0


def check_claim(claim: str, runs: Sequence[Mapping[str, Any]], *, baseline: str, machine: str, whole_time: bool, reproduced_by: str | None = None, job_ids: Sequence[str] = (), level: float = 0.01) -> dict[str, Any]:
    """Whether measured, paired runs support a claim, and which reasons speak against it.

    Each run is one ``instance``, whose name occurs once, with ``size``, ``seconds``, ``baseline_seconds``, ``cost``, ``baseline_cost`` (lower is better), ``valid``
    and ``baseline_valid``. ``machine`` is "quantum", "simulator" or "classical"; ``whole_time`` says that preparation, queue and
    post-processing are included. "quantum advantage" also needs a quantum computer with its job ids, at least three sizes with ten
    instances each, a lead that does not shrink with size, and an independent reproduction. The check trusts the numbers it is
    given and covers only the tested instances and the named baseline.
    """
    if claim not in CLAIMS or machine not in ("quantum", "simulator", "classical"):
        raise ValidationError(f"claims are {CLAIMS}; machines are quantum, simulator or classical")
    _text(baseline, "the baseline")
    reasons: list[str] = []
    rows = []
    names = [str(r.get("instance", "")).strip() for r in runs]
    if "" in names or len(set(names)) != len(names):
        raise ValidationError("every run needs the name of its instance, and each instance counts once; combine repeated runs first")
    for i, r in enumerate(runs):
        try:
            rows.append({**{k: _number(r[k], k, 0) for k in ("size", "seconds", "baseline_seconds")}, **{k: _number(r[k], k) for k in ("cost", "baseline_cost")}, "valid": r["valid"] is True, "baseline_valid": r["baseline_valid"] is True})
        except KeyError as exc:
            raise ValidationError(f"run {i} has no {exc.args[0]!r}") from None
    if not rows:
        return {"claim": claim, "supported": False, "reasons": ["there are no runs"], "runs": 0}
    if not whole_time:
        reasons.append("the times leave out parts of the work")
    if not all(r["valid"] for r in rows):
        reasons.append(f"{sum(not r['valid'] for r in rows)} of {len(rows)} results break rules")
    if not all(r["baseline_valid"] for r in rows):
        reasons.append("the baseline has no valid result on some instances, so it is not a fair comparison")
    tol = lambda r: 1e-9 * max(1.0, abs(r["baseline_cost"]))
    worse = sum(r["cost"] > r["baseline_cost"] + tol(r) for r in rows)
    better = sum(r["cost"] < r["baseline_cost"] - tol(r) for r in rows)
    fast, slow = (sum(r["seconds"] < r["baseline_seconds"] for r in rows), sum(r["seconds"] > r["baseline_seconds"] for r in rows))
    p_fast, p_better = _sign_test(fast, slow), _sign_test(better, worse)
    if claim in ("faster", "quantum advantage"):
        if worse:
            reasons.append(f"results are worse than the baseline on {worse} instances")
        if p_fast > level:
            reasons.append(f"it was faster on {fast} of {len(rows)} instances, which is not enough evidence (p = {p_fast:.3g})")
    else:
        if p_better > level:
            reasons.append(f"it was better on {better} and worse on {worse} of {len(rows)} instances, which is not enough evidence (p = {p_better:.3g})")
        if any(r["seconds"] > r["baseline_seconds"] * 1.05 for r in rows):
            reasons.append("the baseline was given less time on some instances")
    ratios = {}
    for size in sorted({r["size"] for r in rows}):
        v = sorted(r["seconds"] / max(r["baseline_seconds"], 1e-12) for r in rows if r["size"] == size)
        ratios[size] = (v[(len(v) - 1) // 2] + v[len(v) // 2]) / 2
    if claim == "quantum advantage":
        if machine != "quantum":
            reasons.append(f"it ran on a {machine} computer" if machine == "classical" else "it ran on a simulator, which is a classical program")
        elif not job_ids:
            reasons.append("there are no job ids of the quantum computer")
        if len(ratios) < 3 or any(sum(r["size"] == s for r in rows) < 10 for s in ratios):
            reasons.append("at least three sizes with ten instances each are needed")
        lead = list(ratios.values())
        if any(b > a for a, b in zip(lead, lead[1:])):
            reasons.append("the lead shrinks when instances grow")
        if not (isinstance(reproduced_by, str) and reproduced_by.strip()):
            reasons.append("no independent group reproduced it")
    return {"claim": claim, "supported": not reasons, "reasons": reasons, "runs": len(rows), "baseline": baseline, "machine": machine, "faster_on": fast, "better_on": better, "worse_on": worse,
            "p_faster": p_fast, "p_better": p_better, "time_ratio_by_size": ratios, "scope": "the tested instances against the named baseline, as measured by whoever entered the numbers"}


def require_claim(claim: str, runs: Sequence[Mapping[str, Any]], **options: Any) -> dict[str, Any]:
    """``check_claim``, raising ValidationError with every reason if the claim is not supported."""
    out = check_claim(claim, runs, **options)
    if not out["supported"]:
        raise ValidationError(f"the claim {claim!r} is not supported: " + "; ".join(out["reasons"]), code="SQ-259", details=out)
    return out


__all__ = ["ByteQueue", "summarise_csv", "compare_schemas", "accept_rows", "Trigger", "NotDone", "Task", "Workflow", "percentile", "job_times", "Rule", "Monitor", "SpendGate", "ValueLedger", "CLAIMS", "check_claim", "require_claim"]
