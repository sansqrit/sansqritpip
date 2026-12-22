"""SQLite table adapter with a stored schema and verifiable provenance.

SQLite has no boolean or date type, so the declared type of each column is kept in a side table and
values come back exactly as written. Use :func:`sansqrit.data_flows.sqlite_batches` for ad-hoc queries.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any, Mapping, Sequence

from .errors import ResourceLimitExceeded, ValidationError

_META = "_sansqrit_tables"
_SQL = {"boolean": "INTEGER", "integer": "INTEGER", "number": "REAL", "text": "TEXT", "date": "TEXT", "datetime": "TEXT", "bytes": "BLOB"}


def _kind(v: Any) -> str:
    if isinstance(v, bool): return "boolean"
    if isinstance(v, int): return "integer"
    if isinstance(v, float): return "number"
    if isinstance(v, str): return "text"
    if isinstance(v, dt.datetime): return "datetime"
    if isinstance(v, dt.date): return "date"
    if isinstance(v, bytes): return "bytes"
    raise ValidationError(f"unsupported SQL value type {type(v).__name__}")


def table_schema(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Column names, types and nullability. Integers and floats in one column become ``number``."""
    if not rows:
        raise ValidationError("schema needs at least one row")
    names = list(rows[0])
    if not names or any(not isinstance(n, str) or not n or "\x00" in n for n in names) or len({n.lower() for n in names}) != len(names):
        raise ValidationError("column names must be nonempty text, unique ignoring case")
    if any(set(r) != set(names) for r in rows):
        raise ValidationError("every row needs the same columns")
    out = []
    for n in names:
        kinds = {_kind(r[n]) for r in rows if r[n] is not None}
        if kinds == {"integer", "number"}:
            kinds = {"number"}
        if len(kinds) > 1:
            raise ValidationError(f"column {n!r} mixes types {sorted(kinds)}")
        out.append({"name": n, "type": kinds.pop() if kinds else "text", "nullable": any(r[n] is None for r in rows)})
    return out


def _encode(v: Any, kind: str) -> Any:
    if v is None: return None
    if kind == "boolean": return int(v)
    if kind == "integer":
        if not -2 ** 63 <= v < 2 ** 63: raise ValidationError("integer exceeds SQLite's 64-bit range")
        return v
    if kind == "number":
        if not math.isfinite(v): raise ValidationError("non-finite numbers cannot be stored")
        if isinstance(v, int) and int(float(v)) != v: raise ValidationError("integer cannot be stored exactly as a number")
        return float(v)
    return v.isoformat() if kind in {"date", "datetime"} else v


def _decode(v: Any, kind: str) -> Any:
    if v is None: return None
    if kind == "boolean": return bool(v)
    if kind == "date": return dt.date.fromisoformat(v)
    if kind == "datetime": return dt.datetime.fromisoformat(v)
    return v


def _digest(schema: list[dict], encoded: Sequence[Sequence[Any]]) -> str:
    h = hashlib.sha256(json.dumps(schema, sort_keys=True).encode())
    for row in encoded:
        h.update(json.dumps([v.hex() if isinstance(v, bytes) else v for v in row], ensure_ascii=True).encode() + b"\n")
    return h.hexdigest()


def _quote(name: str) -> str:
    if not isinstance(name, str) or not name or "\x00" in name or name.lower().startswith(("sqlite_", "_sansqrit")):
        raise ValidationError("invalid table name")
    return '"' + name.replace('"', '""') + '"'


def write_sql(rows: Sequence[Mapping[str, Any]], path: str | Path, table: str, *, source: str, max_rows: int = 1_000_000) -> dict[str, Any]:
    """Create ``table`` in one transaction. An existing table is never overwritten."""
    if len(rows) > max_rows:
        raise ResourceLimitExceeded("SQL row budget")
    if not isinstance(source, str) or not source:
        raise ValidationError("source description required for provenance")
    schema, name = table_schema(rows), _quote(table)
    encoded = [tuple(_encode(r[f["name"]], f["type"]) for f in schema) for r in rows]
    record = {"table": table, "rows": len(rows), "schema": schema, "source": source, "sha256": _digest(schema, encoded)}
    cols = ", ".join('"' + f["name"].replace('"', '""') + '" ' + _SQL[f["type"]] + ("" if f["nullable"] else " NOT NULL") for f in schema)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        if db.execute("SELECT 1 FROM sqlite_master WHERE name=? COLLATE NOCASE", (table,)).fetchone():
            raise ValidationError(f"table {table!r} already exists")
        db.execute(f"CREATE TABLE IF NOT EXISTS {_META} (name TEXT PRIMARY KEY, record TEXT NOT NULL)")
        db.execute(f"CREATE TABLE {name} ({cols})")
        db.executemany(f"INSERT INTO {name} VALUES ({', '.join('?' * len(schema))})", encoded)
        db.execute(f"INSERT INTO {_META} VALUES (?, ?)", (table, json.dumps(record)))
    return record


def read_sql(path: str | Path, table: str, *, max_rows: int = 1_000_000) -> dict[str, Any]:
    """Return ``{"rows", "provenance"}``; raises if stored rows no longer match their recorded digest."""
    p = Path(path).resolve(strict=True)
    name = _quote(table)
    with closing(sqlite3.connect(p.as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("BEGIN")
        try:
            found = db.execute(f"SELECT record FROM {_META} WHERE name=?", (table,)).fetchone()
        except sqlite3.OperationalError:
            found = None
        if found is None:
            raise ValidationError(f"{table!r} was not written by write_sql; use sqlite_batches for other tables")
        record = json.loads(found[0])
        raw = db.execute(f"SELECT * FROM {name} ORDER BY rowid LIMIT ?", (max_rows + 1,)).fetchall()
    if len(raw) > max_rows:
        raise ResourceLimitExceeded("SQL row budget")
    if len(raw) != record["rows"] or _digest(record["schema"], raw) != record["sha256"]:
        raise ValidationError("table contents changed since they were recorded")
    rows = [{f["name"]: _decode(v, f["type"]) for f, v in zip(record["schema"], r)} for r in raw]
    return {"rows": rows, "provenance": {**record, "database": p.name}}


__all__ = ["table_schema", "write_sql", "read_sql"]
