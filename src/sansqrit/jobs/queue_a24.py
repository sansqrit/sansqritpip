"""Durable job queue for one machine: timeouts, leases, retries with backoff, cancellation and dead letters.

    queue = JobQueue()
    job = queue.submit("optimization.knapsack", {"values": [6, 5], "weights": [3, 2], "capacity": 4}, key="order-17", timeout=60)
    queue.run_until_empty()          # or call it in as many worker processes as you like
    queue.result(job).solution

Every attempt runs in its own process, so a time limit or a crash ends only that attempt. A worker holds a lease that it renews
while it works; if the worker disappears the lease runs out and another worker repeats the attempt. An attempt can therefore
run more than once, but only the holder of the current lease can record an outcome.

Errors that would come back every time (bad input, no solution, missing permission, spend cap) are not repeated. Time limits, lost
processes and unexpected errors are repeated up to ``max_attempts`` and then kept as dead letters until ``requeue``.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

from ..contracts import ErrorInfo, Result, to_jsonable
from ..errors import JobStateError, JobTimeoutError, SansqritError, ValidationError, VerificationError, WorkerLostError
from .manager import TERMINAL, JobManager, JobState, request_from_dict, result_from_dict
from .store import ArtifactStore, StateStore, add_tenant

_SCHEMA = """
CREATE TABLE IF NOT EXISTS queue (
    seq INTEGER PRIMARY KEY AUTOINCREMENT, id TEXT UNIQUE NOT NULL, key TEXT UNIQUE, function TEXT NOT NULL, input_hash TEXT NOT NULL,
    request_json TEXT NOT NULL, state TEXT NOT NULL, attempts INTEGER NOT NULL DEFAULT 0, max_attempts INTEGER NOT NULL,
    timeout REAL NOT NULL, backoff REAL NOT NULL, not_before REAL NOT NULL, token TEXT, lease_until REAL, cancel INTEGER NOT NULL DEFAULT 0,
    job_id TEXT, error_json TEXT
);
CREATE INDEX IF NOT EXISTS queue_ready ON queue (state, not_before);
CREATE TABLE IF NOT EXISTS queue_events (seq INTEGER PRIMARY KEY AUTOINCREMENT, id TEXT NOT NULL, at REAL NOT NULL, event TEXT NOT NULL, detail TEXT);
"""
_ENDED = {"done", "dead", "cancelled"}


class JobQueue:
    def __init__(self, path: str | os.PathLike | None = None, *, lease_seconds: float = 15.0, imports: tuple[str, ...] = ()) -> None:
        """``imports`` names modules that every attempt imports first, to register functions that are not built in. ``module:function`` also calls the function."""
        if str(path) == ":memory:" or not 0.5 <= lease_seconds <= 3600:
            raise ValidationError("the queue needs a database file and a lease between 0.5 and 3600 seconds")
        self.state = StateStore(path)
        self.artifacts = ArtifactStore(Path(self.state.path).parent / "artifacts", state=self.state) if path else ArtifactStore(state=self.state)
        self.jobs = JobManager(self.state, self.artifacts)
        self.lease_seconds, self.imports = float(lease_seconds), tuple(imports)
        self.child: subprocess.Popen | None = None  # process of the last attempt made here
        with self.state._lock:
            self.state._conn.executescript(_SCHEMA)
        with self.state._write():
            add_tenant(self.state._conn, "queue", "queue_events")
        with self.state._lock:
            self.state._conn.execute("CREATE TRIGGER IF NOT EXISTS queue_events_tenant AFTER INSERT ON queue_events BEGIN UPDATE queue_events SET tenant = COALESCE((SELECT tenant FROM queue WHERE id = NEW.id), '') WHERE rowid = NEW.rowid; END")

    # ---- small helpers; the callers hold a write transaction
    def _event(self, job: str, event: str, detail: Any = "", at: float | None = None) -> None:
        self.state._conn.execute("INSERT INTO queue_events (id, at, event, detail) VALUES (?,?,?,?)", (job, time.time() if at is None else at, event, detail if isinstance(detail, str) else json.dumps(detail)))

    def _row(self, job: str, tenant: str | None = None) -> dict[str, Any]:
        """The stored job. With ``tenant`` a job of another tenant is reported exactly like one that does not exist."""
        with self.state._lock:
            row = self.state._conn.execute("SELECT * FROM queue WHERE id = ?", (job,)).fetchone()
        if row is None or (tenant is not None and row["tenant"] != tenant):
            raise JobStateError(f"no queued job {job}")
        return dict(row)

    def _failed(self, row: dict[str, Any], error: dict[str, Any], retry: bool) -> str:
        if row["cancel"]:
            state, event, wait = "cancelled", "cancelled", 0.0
        elif retry and row["attempts"] < row["max_attempts"]:
            spread = int(hashlib.sha256(f"{row['id']}:{row['attempts']}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
            wait = min(row["backoff"] * 2 ** (row["attempts"] - 1), 3600.0) * (1 + 0.25 * spread)  # spread keeps failed jobs apart
            state, event = "waiting", "retry"
        else:
            state, event, wait = "dead", "dead", 0.0
        now = time.time()
        self.state._conn.execute("UPDATE queue SET state = ?, token = NULL, lease_until = NULL, not_before = ?, error_json = ? WHERE id = ?",
                                 (state, now + wait, json.dumps(error), row["id"]))
        self._event(row["id"], event, {"attempt": row["attempts"], "code": error["code"], "message": error["message"][:300], "wait": round(wait, 3)}, now)  # the same clock reading as not_before
        return state

    # ---- callers
    def submit(self, function: str, inputs: Any = None, *, key: str | None = None, timeout: float = 300.0, max_attempts: int = 3, backoff: float = 1.0, tenant: str = "", **options: Any) -> str:
        """Store a job and return its id. The same ``key`` with the same request returns the first id; with another request it is refused.

        ``tenant`` is stored with the job and everything recorded for it. A key in use by one tenant is refused to another."""
        if not isinstance(tenant, str) or len(tenant) > 200:
            raise ValidationError("a tenant is a text of at most 200 characters")
        from ..registry import REGISTRY
        if type(max_attempts) is not int or not 1 <= max_attempts <= 100 or not all(isinstance(x, (int, float)) and math.isfinite(x) for x in (timeout, backoff)) or not 0 < timeout <= 7 * 86400 or not 0 <= backoff <= 3600:
            raise ValidationError("max_attempts must be 1 to 100, timeout up to 7 days and backoff up to one hour")
        request = REGISTRY.build_request(function, inputs, **options)
        try:
            text = json.dumps(to_jsonable(request.to_dict()), sort_keys=True)
        except (TypeError, ValueError) as exc:
            raise ValidationError(f"queued inputs must be plain data: {exc}") from None
        job = "q_" + uuid.uuid4().hex[:16]
        with self.state._write():
            old = self.state._conn.execute("SELECT * FROM queue WHERE key = ?", (key,)).fetchone() if key else None
            if old:
                if old["tenant"] != tenant:
                    raise ValidationError("this key is already in use", remediation="Use a new key for a new request.")
                if old["request_json"] != text:
                    raise ValidationError(f"key {key!r} already belongs to job {old['id']} with a different request", remediation="Use a new key for a new request.")
                return old["id"]
            self.state._conn.execute("INSERT INTO queue (id, key, function, input_hash, request_json, state, max_attempts, timeout, backoff, not_before, tenant) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                                     (job, key, request.function, request.input_hash(), text, "waiting", max_attempts, float(timeout), float(backoff), time.time(), tenant))
            self._event(job, "submitted", {"function": request.function})
        return job

    def cancel(self, job: str, *, tenant: str | None = None) -> None:
        """Cancel a waiting job now, or ask the worker to stop the running attempt."""
        with self.state._write():
            row = self._row(job, tenant)
            if row["state"] in _ENDED:
                raise JobStateError(f"job {job} is already {row['state']}")
            self.state._conn.execute("UPDATE queue SET cancel = 1, state = CASE state WHEN 'waiting' THEN 'cancelled' ELSE state END WHERE id = ?", (job,))
            self._event(job, "cancelled" if row["state"] == "waiting" else "cancel requested")

    def requeue(self, job: str, *, tenant: str | None = None) -> None:
        """Give a dead letter a new set of attempts."""
        with self.state._write():
            if self._row(job, tenant)["state"] != "dead":
                raise JobStateError(f"job {job} is not a dead letter")
            self.state._conn.execute("UPDATE queue SET state = 'waiting', attempts = 0, not_before = ?, error_json = NULL WHERE id = ?", (time.time(), job))
            self._event(job, "requeued")

    def status(self, job: str, *, tenant: str | None = None) -> dict[str, Any]:
        """State, attempts, last error and the full list of events."""
        row = self._row(job, tenant)
        with self.state._lock:
            events = self.state._conn.execute("SELECT at, event, detail FROM queue_events WHERE id = ? ORDER BY seq", (job,)).fetchall()
        return {"id": job, "function": row["function"], "state": row["state"], "attempts": row["attempts"], "max_attempts": row["max_attempts"], "job_id": row["job_id"],
                "error": json.loads(row["error_json"]) if row["error_json"] else None, "events": [dict(e) for e in events]}

    def dead_letters(self, *, tenant: str | None = None) -> list[dict[str, Any]]:
        with self.state._lock:
            ids = [r["id"] for r in self.state._conn.execute("SELECT id FROM queue WHERE state = 'dead' AND (? IS NULL OR tenant = ?) ORDER BY seq", (tenant, tenant)).fetchall()]
        return [self.status(i) for i in ids]

    def result(self, job: str, *, tenant: str | None = None) -> Result:
        row = self._row(job, tenant)
        if row["state"] != "done":
            raise JobStateError(f"job {job} is {row['state']}", details={"error": json.loads(row["error_json"]) if row["error_json"] else None})
        return result_from_dict(self.jobs.get(row["job_id"]).result, job_id=row["job_id"])  # type: ignore[arg-type]

    # ---- workers
    def _may_start(self) -> bool:
        """Asked inside the transaction that hands out a job. A queue for a device allows one job at a time."""
        return True

    def _claim(self) -> dict[str, Any] | None:
        now = time.time()
        with self.state._write():
            for lost in self.state._conn.execute("SELECT * FROM queue WHERE state = 'leased' AND lease_until < ?", (now,)).fetchall():
                self._failed(dict(lost), WorkerLostError("the worker stopped renewing its lease").to_dict(), True)
                self._close_attempt(dict(lost))
            row = self.state._conn.execute("SELECT * FROM queue WHERE state = 'waiting' AND not_before <= ? ORDER BY seq LIMIT 1", (now,)).fetchone() if self._may_start() else None
            if row is None:
                return None
            token = uuid.uuid4().hex
            self.state._conn.execute("UPDATE queue SET state = 'leased', attempts = attempts + 1, token = ?, lease_until = ? WHERE id = ?", (token, now + self.lease_seconds, row["id"]))
            self._event(row["id"], "started", {"attempt": row["attempts"] + 1, "worker": os.getpid()})
            return {**dict(row), "token": token, "attempts": row["attempts"] + 1}

    def _close_attempt(self, row: dict[str, Any]) -> None:
        """The job record of an attempt whose process is gone must not stay open."""
        found = self.state.find_by_idempotency_key(f"{row['id']}:{row['token']}")
        if found and JobState(found["state"]) not in TERMINAL:
            now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            self.state._conn.execute("UPDATE jobs SET state = 'failed', updated_at = ? WHERE id = ?", (now, found["id"]))
            self.state._conn.execute("INSERT INTO transitions (job_id, from_state, to_state, note, at) VALUES (?,?,?,?,?)", (found["id"], found["state"], "failed", "its process ended", now))

    def work_one(self) -> dict[str, Any] | None:
        """Run one attempt of one ready job. Returns its new status, or None if nothing is ready."""
        row = self._claim()
        if row is None:
            return None
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            out = Path(folder) / "outcome.json"
            order = {"path": self.state.path, "artifacts": str(self.artifacts.root), "request": json.loads(row["request_json"]), "key": f"{row['id']}:{row['token']}", "imports": self.imports, "out": str(out), "tenant": row["tenant"]}
            env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(Path(__file__).resolve().parents[2]), *filter(None, [os.environ.get("PYTHONPATH")])])}
            errors = (Path(folder) / "stderr.txt").open("w+b")
            self.child = child = subprocess.Popen([sys.executable, "-c", "from sansqrit.jobs.queue_a24 import _attempt; _attempt()"], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=errors, env=env)
            try:
                error, retry, held = self._watch(child, row, json.dumps(order).encode())
            finally:
                if child.poll() is None:
                    child.kill()
                child.wait()
                errors.seek(max(0, errors.seek(0, os.SEEK_END) - 500))
                message = errors.read().decode("utf-8", "replace").strip()
                errors.close()
            outcome = None
            if error is None and held:
                try:
                    outcome = json.loads(out.read_text(encoding="utf-8"))
                    error, retry = outcome["error"], outcome["retry"]
                except (OSError, ValueError, KeyError):
                    error, retry = WorkerLostError(f"the process of the attempt ended with code {child.returncode}: {message}").to_dict(), True
        with self.state._write():
            now = self._row(row["id"])
            self._close_attempt(row)
            if now["token"] != row["token"]:  # another worker owns the job by now, so this outcome does not count
                self._event(row["id"], "outcome ignored", {"attempt": row["attempts"]})
            elif error is not None:
                self._failed(now, error, retry)
            else:
                self.state._conn.execute("UPDATE queue SET state = 'done', token = NULL, lease_until = NULL, error_json = NULL, job_id = ? WHERE id = ?", (outcome["job_id"], row["id"]))
                self._event(row["id"], "done", {"attempt": row["attempts"], "job_id": outcome["job_id"]})
        return self.status(row["id"])

    def _watch(self, child, row, order: bytes):
        """Wait for the process, renewing the lease. Returns (error, retry, lease still held)."""
        try:
            child.stdin.write(order)
            child.stdin.close()
        except OSError:
            pass  # it died at once; its exit code says so
        end, renew = time.monotonic() + row["timeout"], 0.0
        while child.poll() is None:
            if time.monotonic() > end:
                return JobTimeoutError(f"the attempt passed its limit of {row['timeout']:g} seconds").to_dict(), True, True
            if time.monotonic() > renew:
                renew = time.monotonic() + min(self.lease_seconds / 4, 1.0)
                with self.state._write():
                    held = self.state._conn.execute("UPDATE queue SET lease_until = ? WHERE id = ? AND token = ?", (time.time() + self.lease_seconds, row["id"], row["token"])).rowcount
                    cancel = held and self._row(row["id"])["cancel"]
                if not held:
                    return None, False, False
                if cancel:
                    return JobStateError("cancelled by the user").to_dict(), False, True
            try:
                child.wait(0.05)
            except subprocess.TimeoutExpired:
                pass
        return None, False, True

    def run_until_empty(self, *, max_seconds: float = 3600.0) -> int:
        """Work until every job has ended, waiting for retries and for other workers. Returns the number of attempts made here."""
        end, count = time.monotonic() + max_seconds, 0
        while time.monotonic() < end:
            if self.work_one() is not None:
                count += 1
                continue
            with self.state._lock:
                left = self.state._conn.execute("SELECT COUNT(*) FROM queue WHERE state IN ('waiting', 'leased')").fetchone()[0]
            if not left:
                break
            time.sleep(0.05)
        return count


def _attempt() -> None:
    """Entry point of the process of one attempt."""
    order = json.loads(sys.stdin.buffer.read())
    outcome: dict[str, Any] = {"job_id": None, "error": None, "retry": False}
    try:
        for name in order["imports"]:
            module, _, function = name.partition(":")
            loaded = importlib.import_module(module)
            if function:
                getattr(loaded, function)()
        state = StateStore(order["path"])
        state.tenant = order["tenant"]
        manager = JobManager(state, ArtifactStore(order["artifacts"], state=state))
        result = manager.run(request_from_dict(order["request"]), idempotency_key=order["key"])
        outcome["job_id"] = result.job_id
        if manager.get(result.job_id).state != JobState.SUCCEEDED:
            outcome["error"] = VerificationError("the result did not pass its check").to_dict()
    except Exception as exc:
        outcome.update(error=ErrorInfo.from_exception(exc).to_dict(), retry=not isinstance(exc, SansqritError))
    part = Path(order["out"] + ".part")
    part.write_text(json.dumps(to_jsonable(outcome)), encoding="utf-8")
    part.replace(order["out"])


__all__ = ["JobQueue"]
