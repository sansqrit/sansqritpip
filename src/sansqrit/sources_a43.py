"""Three data sources: versioned lakehouse tables, a graph database and free text (DATA-011, DATA-016, DATA-017).

    snap = read_delta("folder", version=3)                 # or read_iceberg(catalog, "ns.table", snapshot_id=...)
    again = read_delta("folder", version=snap["version"]);  again["checksum"] == snap["checksum"]

    graph = read_kuzu("graph.kuzu", nodes="Site", edges="Road", weight="km")     # node keys and weights as stored

    found = extract_fields(text, {"total": "number", "supplier": "text"})          # candidates and doubts
    row = confirm(found, {"total": 1200.0, "supplier": "Acme"})                    # nothing is used before this

Local files and databases only; no cloud account is used.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import zipfile
from datetime import date
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Mapping, Sequence
from xml.etree import ElementTree

from .errors import FeatureNotAvailableError, ResourceLimitExceeded, ValidationError, VerificationError

__all__ = ["confirm", "document_text", "extract_fields", "read_delta", "read_iceberg", "read_kuzu"]


def _module(name: str, what: str):
    import importlib
    try:
        return importlib.import_module(name)
    except ImportError:
        raise FeatureNotAvailableError(f"{what} needs the package {name.split('.')[0]}") from None


def _checksum(rows: list[dict[str, Any]]) -> str:
    """Independent of the order in which the files return the rows."""
    lines = sorted(json.dumps(r, sort_keys=True, default=str) for r in rows)
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def _snapshot(table, version, max_rows: int) -> dict[str, Any]:
    if table.num_rows > max_rows:
        raise ResourceLimitExceeded(f"more than {max_rows} rows; choose columns or filter at the source")
    rows = table.to_pylist()
    return {"version": version, "rows": rows, "schema": {f.name: str(f.type) for f in table.schema}, "checksum": _checksum(rows)}


def read_delta(path, *, version: int | None = None, columns: Sequence[str] | None = None, max_rows: int = 1_000_000) -> dict[str, Any]:
    """A Delta Lake table at one version. Without ``version`` the latest is read and reported."""
    deltalake = _module("deltalake", "reading Delta tables")
    if version is not None and (type(version) is not int or version < 0):
        raise ValidationError("a version is a whole number from 0")
    try:
        table = deltalake.DeltaTable(str(path), version=version)
        data = table.to_pyarrow_table(columns=None if columns is None else list(columns))
    except Exception as e:  # the library has its own error types
        raise ValidationError(f"the Delta table or version cannot be read: {e}") from e
    return _snapshot(data, table.version(), max_rows)


def read_iceberg(catalog, identifier: str, *, snapshot_id: int | None = None, columns: Sequence[str] | None = None,
                 max_rows: int = 1_000_000) -> dict[str, Any]:
    """An Iceberg table at one snapshot, through a pyiceberg catalog that you configured."""
    _module("pyiceberg.catalog", "reading Iceberg tables")
    table = catalog.load_table(identifier)
    current = table.current_snapshot()
    if current is None:
        raise ValidationError("the table has no snapshot yet")
    chosen = current.snapshot_id if snapshot_id is None else snapshot_id
    if table.snapshot_by_id(chosen) is None:
        raise ValidationError(f"there is no snapshot {chosen}")
    scan = table.scan(snapshot_id=chosen, selected_fields=tuple(columns) if columns else ("*",), limit=max_rows + 1)
    return _snapshot(scan.to_arrow(), chosen, max_rows)


def read_kuzu(path, *, nodes: str, edges: str, weight: str | None = None, key: str = "id", max_edges: int = 1_000_000) -> dict[str, Any]:
    """One node table and one relationship table of a Kuzu database, opened read-only."""
    kuzu = _module("kuzu", "reading a graph database")
    for name in (nodes, edges, key, *([weight] if weight else [])):
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z_]\w*", name):
            raise ValidationError(f"not a table or column name: {name!r}")
    try:
        database = kuzu.Database(str(path), read_only=True)
        connection = kuzu.Connection(database)
    except RuntimeError as e:
        raise ValidationError(f"the database cannot be opened: {e}") from e
    try:
        def query(text: str) -> list[list[Any]]:
            try:
                result = connection.execute(text)
            except RuntimeError as e:
                raise ValidationError(f"the query failed: {e}") from e
            out = []
            while result.has_next():
                out.append(result.get_next())
                if len(out) > max_edges:
                    raise ResourceLimitExceeded(f"more than {max_edges} rows")
            return out

        ids = [r[0] for r in query(f"MATCH (n:{nodes}) RETURN n.{key} ORDER BY n.{key}")]
        value = f", e.{weight}" if weight else ""
        found = query(f"MATCH (a:{nodes})-[e:{edges}]->(b:{nodes}) RETURN a.{key}, b.{key}{value} ORDER BY a.{key}, b.{key}")
    finally:
        connection.close()
        database.close()
    weights = []
    for row in found:
        w = row[2] if weight else 1.0
        if w is None or not isinstance(w, (int, float)) or not math.isfinite(w):
            raise ValidationError(f"the edge {row[0]} -> {row[1]} has no finite weight")
        weights.append((row[0], row[1], w))
    index = {k: n for n, k in enumerate(ids)}
    return {"nodes": ids, "edges": weights, "indexed_edges": [(index[a], index[b], w) for a, b, w in weights]}


# ---------------------------------------------------------------- free text
class _Text(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts: list[str] = []
        self.skip = 0

    def handle_starttag(self, tag, attrs):
        self.skip += tag in ("script", "style")
        if tag in ("p", "br", "tr", "li", "div", "h1", "h2", "h3"):
            self.parts.append("\n")
        if tag in ("td", "th"):
            self.parts.append(" : " if self.parts and self.parts[-1] != "\n" else "")

    def handle_endtag(self, tag):
        self.skip -= tag in ("script", "style") and self.skip > 0

    def handle_data(self, data):
        if not self.skip:
            self.parts.append(data.strip() and data or "")


def document_text(path, *, max_bytes: int = 5_000_000) -> str:
    """Plain text of a .txt, .md, .html or .docx file. PDF and images are not read."""
    path = Path(path)
    if path.stat().st_size > max_bytes:
        raise ResourceLimitExceeded(f"the file is larger than {max_bytes} bytes")
    suffix = path.suffix.lower()
    if suffix in (".txt", ".md"):
        return path.read_text(encoding="utf-8-sig")
    if suffix in (".html", ".htm"):
        parser = _Text()
        parser.feed(path.read_text(encoding="utf-8-sig"))
        return "".join(parser.parts)
    if suffix == ".docx":
        try:
            with zipfile.ZipFile(path) as z:
                info = z.getinfo("word/document.xml")
                if info.file_size > 4 * max_bytes:
                    raise ResourceLimitExceeded("the document unpacks to too much text")
                raw = z.read(info)
            if b"<!DOCTYPE" in raw or b"<!ENTITY" in raw:
                raise ValidationError("the document defines entities, which are not accepted")
            root = ElementTree.fromstring(raw)
        except (zipfile.BadZipFile, KeyError, ElementTree.ParseError) as e:
            raise ValidationError(f"not a readable Word document: {e}") from e
        w = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
        return "\n".join("".join(t.text or "" for t in p.iter(w + "t")) for p in root.iter(w + "p"))
    raise FeatureNotAvailableError("only .txt, .md, .html and .docx are read")


def _read_value(raw: str, kind: str) -> tuple[Any, list[str]]:
    doubts: list[str] = []
    text = raw.strip().rstrip(".;")
    if kind == "text":
        return text, doubts
    if kind == "date":
        m = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", text)
        if m:
            try:
                return date(*map(int, m.groups())).isoformat(), doubts
            except ValueError:
                return None, ["not a day of the calendar"]
        return None, ["only the form 2026-03-31 is read; other orders of day and month are ambiguous"]
    m = re.fullmatch(r"([^\d+-]*)([+-]?\d[\d.,' ]*)\s*(.*)", text)
    if not m:
        return None, ["no number"]
    before, number, after = m.group(1).strip(), m.group(2).replace(" ", "").replace("'", ""), m.group(3).strip()
    if before or after:
        doubts.append(f"unit or note next to the number: {(before + ' ' + after).strip()}")
    if "," in number and "." in number:
        decimal = "," if number.rfind(",") > number.rfind(".") else "."
        number = number.replace("." if decimal == "," else ",", "").replace(decimal, ".")
    elif "," in number:
        if re.fullmatch(r"[+-]?\d{1,3}(,\d{3})+", number):
            doubts.append("the comma may separate thousands or decimals")
            number = number.replace(",", "")
        else:
            doubts.append("a decimal comma was assumed")
            number = number.replace(",", ".")
    elif re.fullmatch(r"[+-]?\d{1,3}(\.\d{3})+", number):
        doubts.append("the point may separate thousands or decimals")
    try:
        value = float(number.rstrip(".,"))
    except ValueError:
        return None, ["the number cannot be read"]
    return value, doubts


def extract_fields(text: str, schema: Mapping[str, str], *, aliases: Mapping[str, Sequence[str]] | None = None,
                   max_characters: int = 1_000_000) -> dict[str, Any]:
    """Read ``label: value`` lines. Every field reports its candidates, the lines and why it is uncertain."""
    if not isinstance(text, str) or len(text) > max_characters:
        raise ResourceLimitExceeded(f"text of at most {max_characters} characters is needed")
    if not schema or set(schema.values()) - {"text", "number", "date"} or len(schema) > 200:
        raise ValidationError("the schema gives 'text', 'number' or 'date' for each field")
    aliases = aliases or {}
    fields: dict[str, Any] = {}
    lines = text.splitlines()
    for name, kind in schema.items():
        labels = [name, name.replace("_", " "), *aliases.get(name, ())]
        pattern = re.compile(r"^\s*(?:" + "|".join(re.escape(x) for x in labels) + r")\s*[:=]\s*(.+?)\s*$", re.I)
        candidates = []
        for number, line in enumerate(lines, 1):
            m = pattern.match(line)
            if m:
                value, doubts = _read_value(m.group(1), kind)
                candidates.append({"value": value, "raw": m.group(1), "line": number, "doubts": doubts})
        doubts = []
        if not candidates:
            doubts.append("not found")
        elif len({repr(c["value"]) for c in candidates}) > 1:
            doubts.append("different values on several lines")
        doubts += sorted({d for c in candidates for d in c["doubts"]})
        value = candidates[0]["value"] if candidates and not doubts else None
        fields[name] = {"type": kind, "proposed": value, "candidates": candidates, "doubts": doubts, "certain": not doubts}
    digest = hashlib.sha256((text + json.dumps(dict(schema), sort_keys=True)).encode()).hexdigest()
    return {"fields": fields, "uncertain": [n for n, f in fields.items() if not f["certain"]], "confirmed": False, "digest": digest}


def confirm(extraction: Mapping[str, Any], values: Mapping[str, Any], *, confirmed_by: str = "user") -> dict[str, Any]:
    """The person states every value of the schema; only this result should be used further."""
    fields = extraction["fields"]
    if set(values) != set(fields):
        raise VerificationError(f"state a value for every field: missing {sorted(set(fields) - set(values))}, unknown {sorted(set(values) - set(fields))}")
    row = {}
    for name, value in values.items():
        kind = fields[name]["type"]
        ok = (value is None or (isinstance(value, str) and kind == "text")
              or (kind == "number" and isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)))
        if not ok and kind == "date" and isinstance(value, str):
            ok = _read_value(value, "date")[0] == value
        if not ok:
            raise ValidationError(f"{name} is not a {kind}")
        row[name] = value
    changed = [n for n, v in row.items() if v != fields[n]["proposed"]]
    return {"row": row, "confirmed_by": confirmed_by, "changed_from_proposal": changed, "source_digest": extraction["digest"]}
