"""A workspace for several tenants: signed-in access, runs with an audit record, approval before writeback, and retention.

    ws = Workspace("work.db", key)                      # key: at least 32 random bytes, kept outside the file
    token = ws.add_actor("acme", "ana", ["planner"])    # shown once; only a hash is stored
    ana = ws.sign_in(token)
    run = ana.run("optimization.knapsack", {"values": [6, 5], "weights": [3, 2], "capacity": 4}, keep_days=30)
    change = ana.request_change(run["id"], "erp", [{"item": 0, "take": 1}])
    # someone else with the role "reviewer": session.approve(change, "checked against the order list")
    # someone with the role "operator":      session.apply(change)

Everything goes through a session that belongs to one actor of one tenant, so there is no call that names another tenant.
The audit record holds digests, versions and decisions, never inputs or results, and each entry is chained to the one before.

Limits: whoever can read the file and has the key can read the stored inputs; protect both with the operating system. Rows
already written to a target system are not removed by retention. This is a library, not a server or an identity provider.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import re
import secrets
import shutil
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from typing import Any, Iterable, Mapping, Protocol, Sequence

from .errors import JobStateError, ResourceLimitExceeded, SansqritError, SecurityError, ValidationError

ROLES = {"planner": "run functions and request changes", "reviewer": "approve or reject requests of others", "operator": "apply approved changes",
         "auditor": "read and verify the audit record", "admin": "manage actors, retention and deletion"}
HIGH_STAKES = ("health.", "insurance.", "finance.credit_risk", "finance.counterparty", "finance.market_risk", "aerospace.", "chemistry.drug", "energy.grid", "public.emergency")
REVIEW_FIELDS = ("purpose", "data", "validation", "limits", "monitoring")
_MAX_JSON = 4 << 20
_SCHEMA = """
CREATE TABLE IF NOT EXISTS actors(id TEXT PRIMARY KEY, tenant TEXT NOT NULL, name TEXT NOT NULL, token TEXT UNIQUE NOT NULL, roles TEXT NOT NULL, active INTEGER NOT NULL, UNIQUE(tenant, name));
CREATE TABLE IF NOT EXISTS runs(tenant TEXT, id TEXT, actor TEXT, function TEXT, version TEXT, options TEXT, inputs TEXT, input_digest TEXT, result TEXT, result_digest TEXT, created REAL, expires REAL, PRIMARY KEY(tenant, id));
CREATE INDEX IF NOT EXISTS reuse ON runs(tenant, function, version, input_digest);
CREATE TABLE IF NOT EXISTS requests(tenant TEXT, id TEXT, kind TEXT, run TEXT, target TEXT, payload TEXT, digest TEXT, state TEXT, requester TEXT, reviewer TEXT, reason TEXT, receipt TEXT, created REAL, expires REAL, PRIMARY KEY(tenant, id));
CREATE TABLE IF NOT EXISTS files(tenant TEXT, id TEXT, run TEXT, name TEXT, digest TEXT, PRIMARY KEY(tenant, id));
CREATE TABLE IF NOT EXISTS audit(tenant TEXT, seq INTEGER, at REAL, actor TEXT, event TEXT, subject TEXT, details TEXT, mac TEXT, PRIMARY KEY(tenant, seq));
"""


def _json(value: Any) -> str:
    try:
        text = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValidationError("the value must be plain JSON data") from exc
    if len(text) > _MAX_JSON:
        raise ResourceLimitExceeded(f"the value is larger than {_MAX_JSON >> 20} MiB")
    return text


def _name(value: Any, what: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.@-]{0,99}", value):
        raise ValidationError(f"{what} must have 1 to 100 letters, digits or any of _ . @ -")
    return value


def _version() -> str:
    from . import __version__
    return __version__


def denied(message: str) -> SecurityError:
    return SecurityError(message, code="SQ-705")


# ------------------------------------------------------------------ writeback targets
class Target(Protocol):
    def write(self, key: str, rows: Sequence[Mapping[str, Any]]) -> str:
        """Write the rows once. A second call with the same key must change nothing and return the same receipt."""


class SqliteTarget:
    """Appends rows to a table of another SQLite database. Rows and receipt are written in one transaction."""

    def __init__(self, path, table: str, columns: Sequence[str]):
        for x in (table, *columns):
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,62}", x):
                raise ValidationError(f"{x!r} is not a plain table or column name")
        if not columns or len(set(columns)) != len(columns):
            raise ValidationError("columns must be different names")
        self.path, self.table, self.columns = str(path), table, tuple(columns)

    def write(self, key, rows):
        digest = hashlib.sha256(_json(list(rows)).encode()).hexdigest()
        if any(set(r) != set(self.columns) for r in rows):
            raise ValidationError(f"every row needs exactly the columns {list(self.columns)}")
        with closing(sqlite3.connect(self.path, timeout=30)) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS sansqrit_receipts(key TEXT PRIMARY KEY, digest TEXT NOT NULL)")
            db.execute("BEGIN IMMEDIATE")
            old = db.execute("SELECT digest FROM sansqrit_receipts WHERE key=?", (key,)).fetchone()
            if old is None:
                marks = ",".join("?" * len(self.columns))
                db.executemany(f'INSERT INTO "{self.table}"({",".join(chr(34) + c + chr(34) for c in self.columns)}) VALUES({marks})', [[r[c] for c in self.columns] for r in rows])
                db.execute("INSERT INTO sansqrit_receipts VALUES(?,?)", (key, digest))
            elif old[0] != digest:
                raise SecurityError("the key was already used for other rows", code="SQ-706")
        return digest


class FileTarget:
    """Writes one JSON file per change; the file appears complete or not at all."""

    def __init__(self, folder):
        self.folder = Path(folder)

    def write(self, key, rows):
        text = _json(list(rows)).encode()
        digest = hashlib.sha256(text).hexdigest()
        self.folder.mkdir(parents=True, exist_ok=True)
        path = self.folder / f"{hashlib.sha256(key.encode()).hexdigest()[:32]}.json"
        if path.exists():
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise SecurityError("the key was already used for other rows", code="SQ-706")
            return digest
        part = path.with_suffix(f".{secrets.token_hex(4)}.part")
        with part.open("wb") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(part, path)
        return digest


# ------------------------------------------------------------------ logs
class RedactingFilter(logging.Filter):
    """Removes restricted fields and things that look like credentials from log records.

    ``fields`` are names whose values never appear, in ``name=value``, ``"name": value`` and in dictionaries passed as arguments.
    """

    _SECRETS = re.compile(r"(?i)\b(?:bearer|basic)\s+[A-Za-z0-9+/=_.-]{8,}|\beyJ[\w-]+\.[\w-]+\.[\w-]+|\b(?:AKIA|ASIA)[A-Z0-9]{16}\b|\bgh[pousr]_[A-Za-z0-9]{20,}|\bsqt_[A-Za-z0-9_-]{20,}|-----BEGIN [A-Z ]*PRIVATE KEY-----.*?(?:-----END [A-Z ]*PRIVATE KEY-----|\Z)", re.S)
    ALWAYS = ("password", "passwd", "secret", "token", "api_key", "apikey", "authorization", "private_key", "credentials")

    def __init__(self, fields: Iterable[str] = ()):
        super().__init__()
        self.fields = {f.lower() for f in (*fields, *self.ALWAYS)}
        names = "|".join(sorted(map(re.escape, self.fields), key=len, reverse=True))
        value = r"\[[^\]]*\]|\{[^}]*\}|\([^)]*\)|\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*'|[^\s,;&}\])]+"
        self._pairs = re.compile(rf"(?is)([\"']?\b(?:{names})\b[\"']?\s*[:=]\s*)(?:{value})")

    def clean(self, value: Any) -> Any:
        if isinstance(value, Mapping):
            return {k: "[removed]" if str(k).lower() in self.fields else self.clean(v) for k, v in value.items()}
        if isinstance(value, (list, tuple, set, frozenset)):
            return type(value)(self.clean(v) for v in value) if not hasattr(value, "_fields") else tuple(self.clean(v) for v in value)
        if isinstance(value, (bool, int, float, type(None))):
            return value
        return self._pairs.sub(r"\1[removed]", self._SECRETS.sub("[removed]", str(value)))

    def filter(self, record: logging.LogRecord) -> bool:
        args = record.args
        if args:
            record.args = self.clean(args) if isinstance(args, Mapping) else tuple(self.clean(a) for a in args)
        try:
            record.msg, record.args = self.clean(record.getMessage()), ()
        except (TypeError, ValueError):  # a broken format string must not leak its arguments either
            record.msg, record.args = "[log message with wrong arguments removed]", ()
        if record.exc_info:
            record.exc_text = f"{record.exc_info[0].__name__ if record.exc_info[0] else 'error'} [details removed]"
            record.exc_info = None
        elif record.exc_text:
            record.exc_text = self.clean(record.exc_text)
        return True


# ------------------------------------------------------------------ workspace
class Workspace:
    """One SQLite file with the data of all tenants. ``targets`` names the systems to which approved changes may be written."""

    def __init__(self, path, key: bytes, *, targets: Mapping[str, Target] | None = None, high_stakes: Sequence[str] = HIGH_STAKES, session_seconds: float = 8 * 3600):
        if not isinstance(key, bytes) or len(key) < 32:
            raise ValidationError("the key must be at least 32 random bytes, for example secrets.token_bytes(32)")
        self.path, self._key = str(path), key
        self.targets = {_name(k, "a target name"): v for k, v in (targets or {}).items()}
        self.high_stakes, self.session_seconds = tuple(high_stakes), float(session_seconds)
        self.files = Path(self.path + ".files")
        with closing(self._db()) as db, db:
            db.executescript(_SCHEMA)

    def _db(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=30)
        db.execute("PRAGMA secure_delete=ON")  # deleted rows are overwritten with zeros
        return db

    def _mac(self, purpose: str, tenant: str, text: str) -> str:
        sub = hmac.new(self._key, f"{purpose}\0{tenant}".encode(), hashlib.sha256).digest()
        return hmac.new(sub, text.encode(), hashlib.sha256).hexdigest()

    def _hash(self, token: str) -> str:
        return self._mac("token", "", token)

    def _audit(self, db, tenant: str, actor: str, event: str, subject: str, **details: Any) -> None:
        last = db.execute("SELECT seq, mac FROM audit WHERE tenant=? ORDER BY seq DESC LIMIT 1", (tenant,)).fetchone() or (0, "")
        row = [tenant, last[0] + 1, time.time(), actor, event, subject, _json(details)]
        db.execute("INSERT INTO audit VALUES(?,?,?,?,?,?,?,?)", (*row, self._mac("audit", tenant, _json([last[1], *row]))))

    def add_actor(self, tenant: str, name: str, roles: Iterable[str]) -> str:
        """Create an actor and return its token, which is not stored and cannot be shown again. For the owner of the workspace key."""
        tenant, name, roles = _name(tenant, "a tenant"), _name(name, "an actor name"), sorted(set(roles))
        if not roles or not set(roles) <= set(ROLES):
            raise ValidationError(f"roles must be some of {sorted(ROLES)}")
        token = "sqt_" + secrets.token_urlsafe(32)
        with closing(self._db()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT 1 FROM actors WHERE tenant=? AND name=?", (tenant, name)).fetchone():
                raise ValidationError(f"{name!r} exists already")
            db.execute("INSERT INTO actors VALUES(?,?,?,?,?,1)", (secrets.token_hex(8), tenant, name, self._hash(token), ",".join(roles)))
            self._audit(db, tenant, "workspace", "actor added", name, roles=roles)
        return token

    def sign_in(self, token: str) -> "Session":
        with closing(self._db()) as db:
            row = db.execute("SELECT id, tenant, name FROM actors WHERE token=? AND active=1", (self._hash(token) if isinstance(token, str) else "",)).fetchone()
        if row is None:
            raise denied("the token is not valid")
        return Session(self, *row)


class Session:
    """What one actor may do in their own tenant. Rights are read again for every call, so removing them takes effect at once."""

    def __init__(self, workspace: Workspace, id: str, tenant: str, name: str):
        self._ws, self._id, self._tenant, self._actor, self._end = workspace, id, tenant, name, time.monotonic() + workspace.session_seconds

    tenant = property(lambda self: self._tenant)
    actor = property(lambda self: self._actor)

    def _allow(self, db, *roles: str) -> None:
        row = db.execute("SELECT roles FROM actors WHERE id=? AND tenant=? AND active=1", (self._id, self._tenant)).fetchone()
        if row is None or time.monotonic() > self._end:
            raise denied("the session has ended")
        if roles and not set(roles) & set(row[0].split(",")):
            raise denied(f"this needs the role {' or '.join(roles)}")

    def _log(self, db, event: str, subject: str, **details: Any) -> None:
        self._ws._audit(db, self._tenant, self._actor, event, subject, **details)

    # -------------------------------------------------------------- data
    def minimise(self, rows: Iterable[Mapping[str, Any]], *, keep: Sequence[str], pseudonymise: Sequence[str] = ()) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Keep only the named columns and replace identifiers by keyed pseudonyms, which differ between tenants."""
        if set(keep) & set(pseudonymise):
            raise ValidationError("a column can be kept or pseudonymised, not both")
        out, dropped = [], set()
        for r in rows:
            missing = (set(keep) | set(pseudonymise)) - set(r)
            if missing:
                raise ValidationError(f"columns are missing: {sorted(missing)}")
            dropped |= set(r) - set(keep) - set(pseudonymise)
            out.append({**{c: r[c] for c in keep}, **{c: "p" + self._ws._mac(f"name:{c}", self._tenant, _json(r[c]))[:20] for c in pseudonymise}})
        return out, {"rows": len(out), "kept": list(keep), "pseudonymised": list(pseudonymise), "dropped": sorted(dropped)}

    def run(self, function: str, inputs: Mapping[str, Any], *, keep_days: float, options: Mapping[str, Any] | None = None, reuse: bool = True) -> dict[str, Any]:
        """Run a registered function. The same inputs give the stored result again, within this tenant only."""
        from .registry import REGISTRY
        from .contracts import to_jsonable
        if not 0 < keep_days <= 3660:
            raise ValidationError("keep_days must be between 0 and 3660")
        options = dict(options or {})
        with closing(self._ws._db()) as db, db:
            self._allow(db, "planner")
        about = REGISTRY.describe(function)
        name, version = about["name"], about["version"]
        text, chosen = _json(dict(inputs)), _json(options)
        digest = self._ws._mac("inputs", self._tenant, text + "\0" + chosen)
        now, expires = time.time(), time.time() + keep_days * 86400
        if reuse:
            with closing(self._ws._db()) as db, db:
                db.execute("BEGIN IMMEDIATE")
                old = db.execute("SELECT id, result, expires FROM runs WHERE tenant=? AND function=? AND version=? AND input_digest=? AND expires>? AND result IS NOT NULL", (self._tenant, name, version, digest, now)).fetchone()
                if old:
                    self._log(db, "result reused", old[0], function=name, version=version)
                    return {"id": old[0], "function": name, "version": version, "reused": True, "expires": old[2], **json.loads(old[1])}
        id = secrets.token_hex(12)
        with closing(self._ws._db()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("INSERT INTO runs VALUES(?,?,?,?,?,?,?,?,NULL,NULL,?,?)", (self._tenant, id, self._actor, name, version, chosen, text, digest, now, expires))
            self._log(db, "run started", id, function=name, version=version, package=_version(), input_digest=digest, options=sorted(options), expires=expires)
        try:
            r = REGISTRY.run(f"{name}@{version}", **json.loads(text), **json.loads(chosen))
        except Exception as exc:  # the message may quote inputs, so the record gets only the kind of error
            with closing(self._ws._db()) as db, db:
                db.execute("BEGIN IMMEDIATE")
                self._log(db, "run failed", id, error=type(exc).__name__, code=getattr(exc, "code", None))
            raise
        result = to_jsonable({"solution": r.solution, "objective": r.objective, "feasible": bool(r.feasible)})
        body = _json(result)
        with closing(self._ws._db()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            out = self._ws._mac("result", self._tenant, body)
            db.execute("UPDATE runs SET result=?, result_digest=? WHERE tenant=? AND id=?", (body, out, self._tenant, id))
            self._log(db, "run finished", id, solver=r.passport.solver, solver_status=r.passport.solver_status, verified=r.passport.verified, result_digest=out)
        return {"id": id, "function": name, "version": version, "reused": False, "expires": expires, **result}

    def _run(self, db, id: str) -> dict[str, Any]:
        row = db.execute("SELECT id, actor, function, version, options, inputs, input_digest, result, result_digest, created, expires FROM runs WHERE tenant=? AND id=? AND expires>?", (self._tenant, id, time.time())).fetchone()
        if row is None:
            raise ValidationError("there is no such run, or it has expired")
        return dict(zip(("id", "actor", "function", "version", "options", "inputs", "input_digest", "result", "result_digest", "created", "expires"), row))

    def result(self, id: str) -> dict[str, Any]:
        with closing(self._ws._db()) as db, db:
            self._allow(db)
            r = self._run(db, id)
            if r["result"] is None:
                raise JobStateError("the run has no result")
            return json.loads(r["result"])

    def replay(self, id: str) -> dict[str, Any]:
        """Run the recorded version again on the stored inputs and compare the result with the audit record."""
        from .contracts import to_jsonable
        from .registry import REGISTRY
        with closing(self._ws._db()) as db, db:
            self._allow(db, "auditor", "planner")
            r = self._run(db, id)
        if r["result"] is None:
            raise JobStateError("the run has no result")
        same_inputs = hmac.compare_digest(self._ws._mac("inputs", self._tenant, r["inputs"] + "\0" + r["options"]), self.explain(id)["input_digest"])
        x = REGISTRY.run(f"{r['function']}@{r['version']}", **json.loads(r["inputs"]), **json.loads(r["options"]))
        body = _json(to_jsonable({"solution": x.solution, "objective": x.objective, "feasible": bool(x.feasible)}))
        same = hmac.compare_digest(self._ws._mac("result", self._tenant, body), self.explain(id)["result_digest"])
        with closing(self._ws._db()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            self._log(db, "run replayed", id, same_inputs=same_inputs, same_result=same)
        return {"id": id, "same_inputs": same_inputs, "same_result": same}

    def save_file(self, run: str, name: str, data: bytes) -> str:
        """Store a report or another file made from a run. It is deleted together with the run."""
        name = _name(name, "a file name")
        if not isinstance(data, bytes) or len(data) > 64 << 20:
            raise ResourceLimitExceeded("files are bytes of at most 64 MiB")
        id = secrets.token_hex(12)
        with closing(self._ws._db()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            self._allow(db, "planner")
            self._run(db, run)
            digest = hashlib.sha256(data).hexdigest()
            folder = self._ws.files / self._ws._mac("folder", self._tenant, "")[:32]
            folder.mkdir(parents=True, exist_ok=True)
            (folder / id).write_bytes(data)
            db.execute("INSERT INTO files VALUES(?,?,?,?,?)", (self._tenant, id, run, name, digest))
            self._log(db, "file saved", run, file=id, digest=digest)
        return id

    def read_file(self, id: str) -> bytes:
        with closing(self._ws._db()) as db, db:
            self._allow(db)
            row = db.execute("SELECT f.digest FROM files f JOIN runs r ON r.tenant=f.tenant AND r.id=f.run WHERE f.tenant=? AND f.id=? AND r.expires>?", (self._tenant, id, time.time())).fetchone()
            if row is None:
                raise ValidationError("there is no such file, or it has expired")
        data = (self._ws.files / self._ws._mac("folder", self._tenant, "")[:32] / id).read_bytes()
        if hashlib.sha256(data).hexdigest() != row[0]:
            raise SecurityError("the file was changed", code="SQ-706")
        return data

    # -------------------------------------------------------------- requests
    def _request(self, db, kind, run, target, payload, days) -> str:
        id, text = secrets.token_hex(12), _json(payload)
        digest = self._ws._mac("request", self._tenant, _json([id, kind, run, target, text]))
        if not 0 < days <= 366:
            raise ValidationError("a request can be open for at most 366 days")
        db.execute("INSERT INTO requests VALUES(?,?,?,?,?,?,?,'pending',?,NULL,NULL,NULL,?,?)", (self._tenant, id, kind, run, target, text, digest, self._actor, time.time(), time.time() + days * 86400))
        self._log(db, f"{kind} requested", id, run=run, target=target, digest=digest)
        return id

    def request_change(self, run: str, target: str, rows: Sequence[Mapping[str, Any]], *, days: float = 14) -> str:
        """Ask for rows to be written to a target system. Nothing is written before someone else approves."""
        if target not in self._ws.targets:
            raise ValidationError(f"unknown target {target!r}; choose from {sorted(self._ws.targets)}")
        if not rows or any(not isinstance(r, Mapping) for r in rows):
            raise ValidationError("rows must be a list of dictionaries with at least one row")
        with closing(self._ws._db()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            self._allow(db, "planner")
            self._run(db, run)
            return self._request(db, "change", run, target, [dict(r) for r in rows], days)

    def request_release(self, function: str, review: Mapping[str, str], *, days: float = 14) -> str:
        """Ask for a function to be released for decisions with high stakes. The review text must cover ``REVIEW_FIELDS``."""
        from .registry import REGISTRY
        about = REGISTRY.describe(function)
        thin = [f for f in REVIEW_FIELDS if not isinstance(review.get(f), str) or len(review[f].split()) < 5]
        if thin or set(review) != set(REVIEW_FIELDS):
            raise ValidationError(f"the review needs {list(REVIEW_FIELDS)}, each with at least five words; incomplete: {thin or sorted(set(review) ^ set(REVIEW_FIELDS))}")
        with closing(self._ws._db()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            self._allow(db, "planner")
            return self._request(db, "release", None, f"{about['name']}@{about['version']}", dict(review), days)

    def inbox(self) -> list[dict[str, Any]]:
        """Open requests that this reviewer may decide on, oldest first, with everything needed to decide."""
        with closing(self._ws._db()) as db, db:
            self._allow(db, "reviewer")
            rows = db.execute("SELECT q.id, q.kind, q.target, q.payload, q.requester, q.created, q.expires, q.run, r.function, r.version FROM requests q LEFT JOIN runs r ON r.tenant=q.tenant AND r.id=q.run "
                              "WHERE q.tenant=? AND q.state='pending' AND q.requester<>? AND q.expires>? ORDER BY q.created, q.rowid", (self._tenant, self._actor, time.time())).fetchall()
            out = []
            for id, kind, target, payload, who, created, expires, run, function, version in rows:
                item = {"id": id, "kind": kind, "target": target, "content": json.loads(payload), "requested_by": who, "created": created, "expires": expires, "run": run, "function": f"{function}@{version}" if function else target}
                item["high_stakes"] = item["function"].startswith(self._ws.high_stakes)
                item["released"] = self._released(db, item["function"]) if kind == "change" else None
                out.append(item)
            return out

    def _released(self, db, function: str) -> bool:
        ids = db.execute("SELECT id FROM requests WHERE tenant=? AND kind='release' AND target=? AND state='approved'", (self._tenant, function)).fetchall()
        return any(self._approval(db, self._open(db, id)) for id, in ids)

    def _approval(self, db, r: Mapping[str, Any]) -> bool:
        """Whether a signed audit entry says that someone else than the requester approved exactly this request."""
        if not r["reviewer"] or r["reviewer"] == r["requester"]:
            return False
        for row in db.execute("SELECT tenant, seq, at, actor, event, subject, details, mac FROM audit WHERE tenant=? AND event=? AND subject=? AND actor=?", (self._tenant, f"{r['kind']} approved", r["id"], r["reviewer"])).fetchall():
            before = db.execute("SELECT mac FROM audit WHERE tenant=? AND seq=?", (self._tenant, row[1] - 1)).fetchone() or ("",)
            if json.loads(row[6]) == {"digest": r["digest"]} and hmac.compare_digest(self._ws._mac("audit", self._tenant, _json([before[0], *row[:7]])), row[7]):
                return True
        return False

    def _decide(self, id: str, state: str, reason: str) -> None:
        if not isinstance(reason, str) or len(reason.split()) < 2:
            raise ValidationError("give a reason of at least two words")
        with closing(self._ws._db()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            self._allow(db, "reviewer")
            r = self._open(db, id)
            if r["requester"] == self._actor:
                raise denied("a request is decided by someone else than its requester")
            if r["state"] != "pending":
                raise JobStateError(f"the request is already {r['state']}")
            db.execute("UPDATE requests SET state=?, reviewer=?, reason=? WHERE tenant=? AND id=?", (state, self._actor, reason[:2000], self._tenant, id))
            self._log(db, f"{r['kind']} {state}", id, digest=r["digest"])

    def approve(self, id: str, reason: str) -> None:
        self._decide(id, "approved", reason)

    def reject(self, id: str, reason: str) -> None:
        self._decide(id, "rejected", reason)

    def _open(self, db, id: str) -> dict[str, Any]:
        names = ("id", "kind", "run", "target", "payload", "digest", "state", "requester", "reviewer", "reason", "receipt", "created", "expires")
        row = db.execute(f"SELECT {','.join(names)} FROM requests WHERE tenant=? AND id=?", (self._tenant, id)).fetchone()
        if row is None:
            raise ValidationError("there is no such request")
        r = dict(zip(names, row))
        if not hmac.compare_digest(self._ws._mac("request", self._tenant, _json([id, r["kind"], r["run"], r["target"], r["payload"]])), r["digest"]):
            raise SecurityError("the request was changed after it was made", code="SQ-706")
        if r["expires"] <= time.time() and (r["state"] == "pending" or r["state"] == "approved" and r["kind"] == "change"):  # a release stays valid
            raise JobStateError("the request has expired")
        return r

    def status(self, id: str) -> dict[str, Any]:
        with closing(self._ws._db()) as db, db:
            self._allow(db)
            r = self._open(db, id)
        return {k: r[k] for k in ("id", "kind", "target", "state", "requester", "reviewer", "reason", "receipt")}

    def apply(self, id: str) -> dict[str, Any]:
        """Write an approved change. After a crash or an error, call it again: the target recognises the key and writes nothing twice."""
        with closing(self._ws._db()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            self._allow(db, "operator")
            r = self._open(db, id)
            if r["kind"] != "change":
                raise ValidationError("only a change can be applied")
            if r["state"] == "done":
                return {"id": id, "receipt": r["receipt"], "written_now": False}
            if r["state"] not in ("approved", "writing"):
                raise denied(f"the change is {r['state']}, not approved")
            if not self._approval(db, r):
                raise denied("the audit record holds no approval of this change")
            if r["state"] == "approved":
                run = self._run(db, r["run"])
                function = f"{run['function']}@{run['version']}"
                if function.startswith(self._ws.high_stakes) and not self._released(db, function):
                    self._log(db, "change blocked", id, reason="no approved review of the function", function=function)
                    db.commit()
                    raise denied(f"{function} is used for decisions with high stakes and has no approved review; see request_release")
                db.execute("UPDATE requests SET state='writing' WHERE tenant=? AND id=?", (self._tenant, id))
                self._log(db, "writeback started", id, target=r["target"])
        if r["target"] not in self._ws.targets:
            raise ValidationError(f"the target {r['target']!r} is not configured")
        receipt = self._ws.targets[r["target"]].write(f"{self._ws._mac('key', self._tenant, id)}", json.loads(r["payload"]))
        with closing(self._ws._db()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("UPDATE requests SET state='done', receipt=? WHERE tenant=? AND id=? AND state='writing'", (str(receipt), self._tenant, id)).rowcount:
                self._log(db, "writeback finished", id, receipt=str(receipt))
        return {"id": id, "receipt": str(receipt), "written_now": True}

    # -------------------------------------------------------------- audit
    def audit(self) -> list[dict[str, Any]]:
        with closing(self._ws._db()) as db, db:
            self._allow(db, "auditor", "admin")
            return self._entries(db)

    def _entries(self, db) -> list[dict[str, Any]]:
        return [{"seq": s, "at": t, "actor": a, "event": e, "subject": x, "details": json.loads(d), "mac": m} for s, t, a, e, x, d, m in
                db.execute("SELECT seq, at, actor, event, subject, details, mac FROM audit WHERE tenant=? ORDER BY seq", (self._tenant,))]

    def verify_audit(self, *, head: str | None = None) -> dict[str, Any]:
        """Check every link of the chain. Entries cut off at the end are noticed only with a ``head`` noted earlier outside the file."""
        with closing(self._ws._db()) as db, db:
            self._allow(db, "auditor", "admin")
            last, seen, wrong = "", {""}, None
            for n, row in enumerate(db.execute("SELECT tenant, seq, at, actor, event, subject, details, mac FROM audit WHERE tenant=? ORDER BY seq", (self._tenant,)), 1):
                if wrong is None and (row[1] != n or not hmac.compare_digest(self._ws._mac("audit", self._tenant, _json([last, *row[:7]])), row[7])):
                    wrong = n
                last = row[7]
                seen.add(last)
        complete = None if head is None else head in seen
        return {"intact": wrong is None and complete is not False, "first_wrong_entry": wrong, "contains_head": complete, "head": last}

    def explain(self, run: str) -> dict[str, Any]:
        """What the audit record says about one run, also after its data was deleted: who, which version, results, decisions."""
        with closing(self._ws._db()) as db, db:
            self._allow(db)
            every = self._entries(db)
        events = [e for e in every if e["subject"] == run]
        begun = next((e for e in events if e["event"] == "run started"), None)
        if begun is None:
            raise ValidationError("the audit record has no such run")
        ended = next((e for e in events if e["event"] in ("run finished", "run failed")), None)
        asked = [e["subject"] for e in every if e["event"] == "change requested" and e["details"]["run"] == run]
        changes = [{"id": id, "events": [(e["event"], e["actor"], e["at"]) for e in every if e["subject"] == id]} for id in asked]
        d = begun["details"]
        return {"run": run, "actor": begun["actor"], "started": begun["at"], "finished": ended["at"] if ended else None, "function": d["function"], "version": d["version"], "package": d["package"], "input_digest": d["input_digest"], "options": d["options"],
                "outcome": ended["event"] if ended else "no end recorded", **({k: ended["details"][k] for k in ended["details"]} if ended else {}), "events": [(e["event"], e["actor"], e["at"]) for e in events], "changes": changes}

    # -------------------------------------------------------------- retention
    def deactivate(self, name: str) -> None:
        with closing(self._ws._db()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            self._allow(db, "admin")
            if not db.execute("UPDATE actors SET active=0 WHERE tenant=? AND name=? AND active=1", (self._tenant, name)).rowcount:
                raise ValidationError("there is no such active actor")
            self._log(db, "actor removed", name)

    def purge(self) -> dict[str, int]:
        """Delete every expired run of this tenant with its result, files and requests, and decided or expired requests past their date."""
        return self._delete("expires<=?", (time.time(),), "expired")

    def delete(self, run: str) -> dict[str, int]:
        """Delete one run and everything made from it now."""
        return self._delete("id=?", (run,), "requested")

    def _delete(self, where: str, args: tuple, why: str) -> dict[str, int]:
        with closing(self._ws._db()) as db:
            with db:
                db.execute("BEGIN IMMEDIATE")
                self._allow(db, "admin")
                runs = [r for r, in db.execute(f"SELECT id FROM runs WHERE tenant=? AND {where}", (self._tenant, *args))]
                count = {"runs": len(runs), "files": 0, "requests": 0}
                folder = self._ws.files / self._ws._mac("folder", self._tenant, "")[:32]
                for run in runs:  # all checks come first, because deleted files cannot be rolled back
                    if db.execute("SELECT 1 FROM requests WHERE tenant=? AND run=? AND state='writing'", (self._tenant, run)).fetchone():
                        raise JobStateError("a change made from one of these runs is being written; finish it with apply() first")
                for run in runs:
                    for f, in db.execute("SELECT id FROM files WHERE tenant=? AND run=?", (self._tenant, run)).fetchall():
                        path = folder / f
                        if path.exists():
                            with path.open("r+b") as h:  # best effort: file systems may keep older copies
                                h.write(b"\0" * path.stat().st_size)
                            path.unlink()
                        count["files"] += 1
                    db.execute("DELETE FROM files WHERE tenant=? AND run=?", (self._tenant, run))
                    count["requests"] += db.execute("DELETE FROM requests WHERE tenant=? AND run=?", (self._tenant, run)).rowcount
                    db.execute("DELETE FROM runs WHERE tenant=? AND id=?", (self._tenant, run))
                    self._log(db, "run deleted", run, why=why)
                if why == "expired":
                    count["requests"] += db.execute("DELETE FROM requests WHERE tenant=? AND kind='change' AND expires<=? AND state<>'writing'", (self._tenant, *args)).rowcount
                self._log(db, "retention applied", why, **count)
            db.execute("VACUUM")
            if folder.is_dir() and not any(folder.iterdir()):
                shutil.rmtree(folder)
        return count


__all__ = ["ROLES", "HIGH_STAKES", "REVIEW_FIELDS", "Target", "SqliteTarget", "FileTarget", "RedactingFilter", "Workspace", "Session"]
