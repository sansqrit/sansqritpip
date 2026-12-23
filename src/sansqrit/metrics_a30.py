"""A stream of measurements from running jobs that survives restarts.

    log = MetricLog("metrics.db")
    w = log.writer("team-a", "job-1")
    w.emit("loss", 0.42, step=1)
    for event in log.follow("team-a", "job-1"): ...

Every event of a job has the next whole number, also after a restart and from another process. A reader keeps its own place with
``commit``. When the slowest registered reader falls too far behind, readings that only show the present value are thinned out and
counted, while counters and state changes wait. A tenant sees its own jobs only; the name of a foreign job looks unknown.
"""
from __future__ import annotations

import json
import math
import os
import re
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Iterator

from .errors import JobStateError, ResourceLimitExceeded, ValidationError

_SCHEMA = """
CREATE TABLE IF NOT EXISTS metric_jobs (tenant TEXT, job TEXT, writer TEXT, cancelled INTEGER NOT NULL DEFAULT 0, ended INTEGER NOT NULL DEFAULT 0,
    state TEXT, state_seq INTEGER, PRIMARY KEY (tenant, job));
CREATE TABLE IF NOT EXISTS metric_events (tenant TEXT, job TEXT, seq INTEGER, at REAL NOT NULL, kind TEXT NOT NULL, name TEXT NOT NULL, value TEXT NOT NULL, step INTEGER,
    skipped INTEGER NOT NULL DEFAULT 0, PRIMARY KEY (tenant, job, seq)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS metric_readers (tenant TEXT, job TEXT, reader TEXT, seq INTEGER NOT NULL, PRIMARY KEY (tenant, job, reader));
"""
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,99}")
KINDS = ("gauge", "counter", "state")


def _name(value: Any, what: str) -> str:
    if not isinstance(value, str) or not _NAME.fullmatch(value):
        raise ValidationError(f"{what} must be 1 to 100 letters, digits or _.:- and start with a letter or digit")
    return value


@dataclass(frozen=True)
class MetricEvent:
    """``gauge`` is a present value, ``counter`` an amount to add up, ``state`` a word. ``skipped`` counts gauges left out before this one."""

    seq: int
    at: float
    kind: str
    name: str
    value: float | int | str
    step: int | None = None
    skipped: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {"seq": self.seq, "at": self.at, "kind": self.kind, "name": self.name, "value": self.value, "step": self.step, "skipped": self.skipped}


class MetricLog:
    def __init__(self, path: str | os.PathLike, *, max_ahead: int = 1000, max_events: int = 100_000):
        """``max_ahead`` is how far a writer may be ahead of the slowest registered reader; ``max_events`` is the limit per job."""
        if type(max_ahead) is not int or type(max_events) is not int or not 1 <= max_ahead <= max_events <= 10_000_000:
            raise ValidationError("limits must satisfy 1 <= max_ahead <= max_events <= 10,000,000")
        self.path, self.max_ahead, self.max_events = str(path), max_ahead, max_events
        self._lock = threading.RLock()
        self._db = sqlite3.connect(self.path, timeout=30, isolation_level=None, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        with self._lock:
            self._db.execute("PRAGMA journal_mode=WAL")
            self._db.execute("PRAGMA synchronous=NORMAL")
            self._db.executescript(_SCHEMA)

    def close(self) -> None:
        with self._lock:
            self._db.close()

    @contextmanager
    def _write(self):
        with self._lock:
            self._db.execute("BEGIN IMMEDIATE")
            try:
                yield self._db
            except BaseException:
                self._db.execute("ROLLBACK")
                raise
            self._db.execute("COMMIT")

    def _job(self, tenant: str, job: str) -> sqlite3.Row:
        with self._lock:
            row = self._db.execute("SELECT * FROM metric_jobs WHERE tenant = ? AND job = ?", (_name(tenant, "tenant"), _name(job, "job"))).fetchone()
        if row is None:
            raise JobStateError(f"no job {job}")
        return row

    # ---- writing
    def writer(self, tenant: str, job: str, *, patience: float = 30.0) -> "MetricWriter":
        """Start or take over a job. An earlier writer of the same job can no longer write."""
        token = uuid.uuid4().hex
        _name(tenant, "tenant"), _name(job, "job")
        if not 0 <= patience <= 3600:
            raise ValidationError("patience must lie between 0 and 3600 seconds")
        with self._write() as db:
            old = db.execute("SELECT ended FROM metric_jobs WHERE tenant = ? AND job = ?", (tenant, job)).fetchone()
            if old is not None and old["ended"]:
                raise JobStateError(f"job {job} has ended")
            db.execute("INSERT INTO metric_jobs (tenant, job, writer) VALUES (?,?,?) ON CONFLICT (tenant, job) DO UPDATE SET writer = excluded.writer", (tenant, job, token))
        w = MetricWriter(self, tenant, job, token, patience)
        if old is not None:
            w.emit("restarted", str(self._job(tenant, job)["state_seq"] or 0), kind="state")
        return w

    def cancel(self, tenant: str, job: str) -> None:
        """Ask the writer to stop: its next call raises ``JobStateError``."""
        self._job(tenant, job)
        with self._write() as db:
            db.execute("UPDATE metric_jobs SET cancelled = 1 WHERE tenant = ? AND job = ?", (tenant, job))

    # ---- reading
    def read(self, tenant: str, job: str, *, after: int = 0, limit: int = 1000) -> list[MetricEvent]:
        """Events with a number above ``after``, oldest first."""
        if type(after) is not int or after < 0 or type(limit) is not int or not 1 <= limit <= 10_000:
            raise ValidationError("after must not be negative and limit must lie between 1 and 10,000")
        self._job(tenant, job)
        with self._lock:
            rows = self._db.execute("SELECT seq, at, kind, name, value, step, skipped FROM metric_events WHERE tenant = ? AND job = ? AND seq > ? ORDER BY seq LIMIT ?", (tenant, job, after, limit)).fetchall()
        return [MetricEvent(r["seq"], r["at"], r["kind"], r["name"], json.loads(r["value"]), r["step"], r["skipped"]) for r in rows]

    def follow(self, tenant: str, job: str, *, after: int = 0, seconds: float = 3600.0, poll: float = 0.05) -> Iterator[MetricEvent]:
        """Yield events as they come, until the job has ended or ``seconds`` have passed."""
        end = time.monotonic() + seconds
        while True:
            ended = self._job(tenant, job)["ended"]
            events = self.read(tenant, job, after=after)
            for e in events:
                after = e.seq
                yield e
            if not events:
                if ended or time.monotonic() > end:
                    return
                time.sleep(poll)

    def commit(self, tenant: str, job: str, reader: str, seq: int) -> None:
        """Remember that ``reader`` has dealt with everything up to ``seq``. The first commit registers it, also with 0."""
        self._job(tenant, job)
        _name(reader, "reader")
        with self._write() as db:
            top = db.execute("SELECT COALESCE(MAX(seq), 0) FROM metric_events WHERE tenant = ? AND job = ?", (tenant, job)).fetchone()[0]
            old = db.execute("SELECT seq FROM metric_readers WHERE tenant = ? AND job = ? AND reader = ?", (tenant, job, reader)).fetchone()
            if type(seq) is not int or not (old["seq"] if old else 0) <= seq <= top:
                raise ValidationError(f"a reader moves forward only, up to {top}")
            db.execute("INSERT INTO metric_readers VALUES (?,?,?,?) ON CONFLICT (tenant, job, reader) DO UPDATE SET seq = excluded.seq", (tenant, job, reader, seq))

    def position(self, tenant: str, job: str, reader: str) -> int:
        self._job(tenant, job)
        with self._lock:
            row = self._db.execute("SELECT seq FROM metric_readers WHERE tenant = ? AND job = ? AND reader = ?", (tenant, job, _name(reader, "reader"))).fetchone()
        return row["seq"] if row else 0

    def leave(self, tenant: str, job: str, reader: str) -> None:
        """Forget a reader, so that it no longer holds the writer back."""
        self._job(tenant, job)
        with self._write() as db:
            db.execute("DELETE FROM metric_readers WHERE tenant = ? AND job = ? AND reader = ?", (tenant, job, _name(reader, "reader")))


class MetricWriter:
    def __init__(self, log: MetricLog, tenant: str, job: str, token: str, patience: float):
        self.log, self.tenant, self.job, self.token, self.patience = log, tenant, job, token, patience
        self._waiting: dict[str, tuple[Any, int | None, int]] = {}  # gauges held back: name -> value, step, how many were left out

    def _mine(self, db) -> sqlite3.Row:
        row = db.execute("SELECT * FROM metric_jobs WHERE tenant = ? AND job = ?", (self.tenant, self.job)).fetchone()
        if row["writer"] != self.token:
            raise JobStateError(f"another process has taken over job {self.job}")
        if row["ended"]:
            raise JobStateError(f"job {self.job} has ended")
        if row["cancelled"]:
            raise JobStateError(f"job {self.job} was cancelled")
        return row

    def _put(self, db, kind: str, name: str, value: Any, step: int | None, skipped: int) -> int:
        seq = 1 + db.execute("SELECT COALESCE(MAX(seq), 0) FROM metric_events WHERE tenant = ? AND job = ?", (self.tenant, self.job)).fetchone()[0]
        if seq > self.log.max_events:
            raise ResourceLimitExceeded(f"job {self.job} has reached its limit of {self.log.max_events} events")
        db.execute("INSERT INTO metric_events VALUES (?,?,?,?,?,?,?,?,?)", (self.tenant, self.job, seq, time.time(), kind, name, json.dumps(value), step, skipped))
        return seq

    def _room(self, db) -> int:
        slowest = db.execute("SELECT MIN(seq) FROM metric_readers WHERE tenant = ? AND job = ?", (self.tenant, self.job)).fetchone()[0]
        if slowest is None:
            return self.log.max_ahead
        top = db.execute("SELECT COALESCE(MAX(seq), 0) FROM metric_events WHERE tenant = ? AND job = ?", (self.tenant, self.job)).fetchone()[0]
        return self.log.max_ahead - (top - slowest)

    def emit(self, name: str, value: float | int | str, *, kind: str = "gauge", step: int | None = None) -> int | None:
        """Write one event and return its number. A gauge that is held back returns None; its latest value follows when there is room."""
        _name(name, "the name of a measurement")
        good = isinstance(value, str) and len(value) <= 1000 if kind == "state" else type(value) is int if kind == "counter" else type(value) in (int, float) and math.isfinite(value)
        if kind not in KINDS or not good or kind == "counter" and value < 0 or step is not None and type(step) is not int:
            raise ValidationError("a gauge is a finite number, a counter a whole number from 0, a state a short text, and a step a whole number")
        end = time.monotonic() + self.patience
        while True:
            with self.log._write() as db:
                self._mine(db)
                room = self._room(db)
                need = len([k for k in self._waiting if k != name or kind != "gauge"]) + 1
                if room >= need:
                    for held, (v, s, skipped) in list(self._waiting.items()):
                        if held != name or kind != "gauge":
                            self._put(db, "gauge", held, v, s, skipped)
                    skipped = self._waiting[name][2] + 1 if kind == "gauge" and name in self._waiting else 0
                    seq = self._put(db, kind, name, value, step, skipped)
                    self._waiting.clear()
                    return seq
                if kind == "gauge":
                    self._waiting[name] = (value, step, self._waiting[name][2] + 1 if name in self._waiting else 0)
                    return None
            if time.monotonic() > end:
                raise ResourceLimitExceeded(f"the readers of job {self.job} are more than {self.log.max_ahead} events behind")
            time.sleep(0.01)

    def checkpoint(self, state: Any) -> int:
        """Store data to go on from after a restart, together with the number of the last event that belongs to it."""
        text = json.dumps(state, sort_keys=True, allow_nan=False)
        if len(text) > 1 << 24:
            raise ResourceLimitExceeded("a checkpoint may hold 16 MB")
        with self.log._write() as db:
            self._mine(db)
            top = db.execute("SELECT COALESCE(MAX(seq), 0) FROM metric_events WHERE tenant = ? AND job = ?", (self.tenant, self.job)).fetchone()[0]
            db.execute("UPDATE metric_jobs SET state = ?, state_seq = ? WHERE tenant = ? AND job = ?", (text, top, self.tenant, self.job))
        return top

    def restore(self) -> Any:
        """The last checkpoint, or None."""
        row = self.log._job(self.tenant, self.job)
        return None if row["state"] is None else json.loads(row["state"])

    def end(self, outcome: str = "done") -> int:
        """Write held-back values and the outcome, and close the job for writing. This never waits for readers."""
        with self.log._write() as db:
            row = db.execute("SELECT * FROM metric_jobs WHERE tenant = ? AND job = ?", (self.tenant, self.job)).fetchone()
            if row["writer"] != self.token or row["ended"]:
                raise JobStateError(f"job {self.job} has ended or belongs to another process")
            for name, (v, s, skipped) in self._waiting.items():
                self._put(db, "gauge", name, v, s, skipped)
            self._waiting.clear()
            seq = self._put(db, "state", "ended", str(outcome)[:1000], None, 0)
            db.execute("UPDATE metric_jobs SET ended = 1 WHERE tenant = ? AND job = ?", (self.tenant, self.job))
        return seq


__all__ = ["MetricEvent", "MetricLog", "MetricWriter"]
