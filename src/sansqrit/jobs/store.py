"""Local state, artifact and audit stores (layer 8; gaps G-01, G-02, G-24; register V2-160, COM-022).

* :class:`StateStore`   SQLite database of jobs, state transitions and an append-only audit log.
* :class:`ArtifactStore` content-addressed blobs (SHA-256) for problem IRs, circuits, results and passports.

Both live under ``SANSQRIT_HOME`` (default ``~/.sansqrit``). Service mode would swap
these for Postgres and object storage behind the same interface.
"""
from __future__ import annotations

import gzip
import json
import os
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from ..contracts import stable_hash, to_jsonable, utcnow
from ..errors import JobStateError, ValidationError


def sansqrit_home() -> Path:
    p = Path(os.environ.get("SANSQRIT_HOME", "~/.sansqrit")).expanduser()
    p.mkdir(parents=True, exist_ok=True)
    return p


_SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    function TEXT NOT NULL,
    state TEXT NOT NULL,
    idempotency_key TEXT UNIQUE,
    input_hash TEXT,
    request_json TEXT,
    plan_json TEXT,
    result_json TEXT,
    error_json TEXT,
    attempts INTEGER DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS transitions (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id TEXT NOT NULL,
    from_state TEXT,
    to_state TEXT NOT NULL,
    note TEXT,
    at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS audit (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    at TEXT NOT NULL,
    actor TEXT,
    action TEXT NOT NULL,
    subject TEXT,
    detail_json TEXT,
    prev_hash TEXT,
    hash TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS artifacts (
    id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    size INTEGER NOT NULL,
    job_id TEXT,
    created_at TEXT NOT NULL,
    meta_json TEXT
);
"""


def add_tenant(conn: sqlite3.Connection, *tables: str) -> None:
    """Give tables of an older file the ``tenant`` column; rows that have none keep the empty tenant of local use. Call inside a write transaction."""
    for table in tables:
        if "tenant" not in [r[1] for r in conn.execute(f"PRAGMA table_info({table})")]:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN tenant TEXT NOT NULL DEFAULT ''")


# a record that belongs to a job takes the tenant of that job, whichever code writes it
_OWNERS = "".join(f"CREATE TRIGGER IF NOT EXISTS {table}_tenant AFTER INSERT ON {table} BEGIN UPDATE {table} SET tenant = COALESCE((SELECT tenant FROM jobs WHERE id = NEW.{column}), '') WHERE rowid = NEW.rowid; END;\n"
                  for table, column in (("transitions", "job_id"), ("artifacts", "job_id"), ("audit", "subject")))


class StateStore:
    """Thread-safe SQLite store. ``path=':memory:'`` gives an ephemeral store for tests."""

    def __init__(self, path: str | os.PathLike | None = None) -> None:
        self.path = str(path) if path else str(sansqrit_home() / "state.db")
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None, timeout=30)
        self._conn.row_factory = sqlite3.Row
        self.tenant = ""  # of the jobs written through this object; empty for local use
        with self._lock:
            self._conn.executescript(_SCHEMA)
        with self._write():
            add_tenant(self._conn, "jobs", "transitions", "audit", "artifacts")
        with self._lock:
            self._conn.executescript(_OWNERS)

    @contextmanager
    def _write(self):
        """One write transaction that also excludes other processes using the same file, from its first read on."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
            self._conn.execute("COMMIT")

    # ------------------------------------------------------------- jobs
    def insert_job(self, job_id: str, function: str, state: str, *, idempotency_key: str | None,
                   input_hash: str, request: Any) -> None:
        now = utcnow()
        with self._write():
            self._conn.execute(
                "INSERT INTO jobs (id, function, state, idempotency_key, input_hash, request_json, created_at, updated_at, tenant)"
                " VALUES (?,?,?,?,?,?,?,?,?)",
                (job_id, function, state, idempotency_key, input_hash, json.dumps(to_jsonable(request), default=str), now, now, self.tenant))
            self._conn.execute("INSERT INTO transitions (job_id, from_state, to_state, note, at) VALUES (?,?,?,?,?)",
                               (job_id, None, state, "created", now))

    def update_job(self, job_id: str, *, state: str | None = None, from_state: str | None = None, note: str = "",
                   **fields: Any) -> None:
        sets, vals = ["updated_at = ?"], [utcnow()]
        if state:
            sets.append("state = ?"); vals.append(state)
        for k, v in fields.items():
            if k not in {"plan_json", "result_json", "error_json", "attempts"}:
                raise ValidationError(f"unknown job field {k}")
            sets.append(f"{k} = ?")
            vals.append(v if k == "attempts" else json.dumps(to_jsonable(v), default=str))
        with self._write():
            row = self._conn.execute("SELECT state FROM jobs WHERE id = ?", (job_id,)).fetchone()
            if row is None or (state and from_state and row["state"] != from_state):
                raise JobStateError(f"job {job_id} is {row['state'] if row else 'missing'}, not {from_state}: another caller changed it")
            self._conn.execute(f"UPDATE jobs SET {', '.join(sets)} WHERE id = ?", (*vals, job_id))
            if state:
                self._conn.execute("INSERT INTO transitions (job_id, from_state, to_state, note, at) VALUES (?,?,?,?,?)",
                                   (job_id, from_state, state, note, utcnow()))

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        return self._row(row) if row else None

    def find_by_idempotency_key(self, key: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM jobs WHERE idempotency_key = ?", (key,)).fetchone()
        return self._row(row) if row else None

    def list_jobs(self, *, function: str | None = None, state: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        q, args = "SELECT * FROM jobs", []
        conds = []
        if function:
            conds.append("function = ?"); args.append(function)
        if state:
            conds.append("state = ?"); args.append(state)
        if conds:
            q += " WHERE " + " AND ".join(conds)
        q += " ORDER BY created_at DESC LIMIT ?"
        args.append(limit)
        with self._lock:
            rows = self._conn.execute(q, args).fetchall()
        return [self._row(r) for r in rows]

    def transitions(self, job_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM transitions WHERE job_id = ? ORDER BY seq", (job_id,)).fetchall()
        return [dict(r) for r in rows]

    @staticmethod
    def _row(row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        for k in ("request_json", "plan_json", "result_json", "error_json"):
            if d.get(k):
                d[k[:-5]] = json.loads(d[k])
            else:
                d[k[:-5]] = None
            d.pop(k, None)
        return d

    # ------------------------------------------------------------ audit
    def audit(self, action: str, *, subject: str = "", actor: str = "local-user", detail: Any = None) -> str:
        """Append a hash-chained audit record; returns its hash (tamper evident)."""
        with self._write():
            prev = self._conn.execute("SELECT hash FROM audit ORDER BY seq DESC LIMIT 1").fetchone()
            prev_hash = prev["hash"] if prev else ""
            at = utcnow()
            detail_json = json.dumps(to_jsonable(detail), default=str, sort_keys=True)
            h = stable_hash([prev_hash, at, actor, action, subject, detail_json])
            self._conn.execute("INSERT INTO audit (at, actor, action, subject, detail_json, prev_hash, hash) VALUES (?,?,?,?,?,?,?)",
                               (at, actor, action, subject, detail_json, prev_hash, h))
        return h

    def audit_log(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM audit ORDER BY seq DESC LIMIT ?", (limit,)).fetchall()
        return [dict(r) for r in rows]

    def verify_audit_chain(self) -> bool:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM audit ORDER BY seq").fetchall()
        prev = ""
        for r in rows:
            if r["prev_hash"] != prev:
                return False
            if stable_hash([r["prev_hash"], r["at"], r["actor"], r["action"], r["subject"], r["detail_json"]]) != r["hash"]:
                return False
            prev = r["hash"]
        return True

    def record_artifact(self, artifact_id: str, kind: str, size: int, job_id: str | None, meta: Any) -> None:
        with self._write():
            self._conn.execute("INSERT OR IGNORE INTO artifacts (id, kind, size, job_id, created_at, meta_json) VALUES (?,?,?,?,?,?)",
                               (artifact_id, kind, size, job_id, utcnow(), json.dumps(to_jsonable(meta), default=str)))

    def artifacts_for(self, job_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM artifacts WHERE job_id = ? ORDER BY created_at", (job_id,)).fetchall()
        return [dict(r) for r in rows]

    def close(self) -> None:
        with self._lock:
            self._conn.close()


class ArtifactStore:
    """Content-addressed blob store: ``id = sha256(bytes)``; identical content is stored once."""

    def __init__(self, root: str | os.PathLike | None = None, state: StateStore | None = None) -> None:
        self.root = Path(root) if root else sansqrit_home() / "artifacts"
        self.root.mkdir(parents=True, exist_ok=True)
        self.state = state

    def _path(self, artifact_id: str) -> Path:
        if len(artifact_id) != 64 or any(c not in "0123456789abcdef" for c in artifact_id):
            raise ValidationError(f"invalid artifact id {artifact_id!r}")
        return self.root / artifact_id[:2] / (artifact_id[2:] + ".gz")

    def put_bytes(self, data: bytes, *, kind: str = "blob", job_id: str | None = None, meta: Any = None) -> str:
        import hashlib
        aid = hashlib.sha256(data).hexdigest()
        p = self._path(aid)
        if not p.exists():
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_suffix(f".{os.getpid()}-{threading.get_ident()}.tmp")
            tmp.write_bytes(gzip.compress(data))
            tmp.replace(p)
        if self.state is not None:
            self.state.record_artifact(aid, kind, len(data), job_id, meta)
        return aid

    def put_json(self, obj: Any, *, kind: str = "json", job_id: str | None = None, meta: Any = None) -> str:
        data = json.dumps(to_jsonable(obj), sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
        return self.put_bytes(data, kind=kind, job_id=job_id, meta=meta)

    def get_bytes(self, artifact_id: str, *, max_bytes: int = 1 << 30) -> bytes:
        import hashlib

        from ..security import gunzip
        p = self._path(artifact_id)
        if not p.exists():
            raise ValidationError(f"artifact {artifact_id} not found")
        from ..errors import VerificationError
        try:
            data = gunzip(p.read_bytes(), max_bytes)
        except (OSError, ValidationError) as exc:
            raise VerificationError(f"artifact {artifact_id} is corrupted and cannot be read ({exc})",
                                    remediation="Re-run the job; do not use this artifact.") from None
        if hashlib.sha256(data).hexdigest() != artifact_id:
            raise VerificationError(f"artifact {artifact_id} failed its checksum (corrupted store)",
                                    remediation="Re-run the job; do not use this artifact.")
        return data

    def get_json(self, artifact_id: str) -> Any:
        return json.loads(self.get_bytes(artifact_id).decode("utf-8"))

    def exists(self, artifact_id: str) -> bool:
        return self._path(artifact_id).exists()

    def __iter__(self) -> Iterator[str]:
        for d in sorted(self.root.iterdir()):
            if d.is_dir():
                for f in sorted(d.glob("*.gz")):
                    yield d.name + f.name[:-3]
