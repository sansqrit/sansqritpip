"""Business data layer: load, map, validate and snapshot tabular inputs (FP-15; gap G-19;
register DATA-001..DATA-005, DATA-018..DATA-025, GL-001, GL-003).

Inputs can be CSV/TSV, JSON/NDJSON, Excel (``openpyxl``), Parquet (``pyarrow`` or
pandas), a pandas DataFrame, a list of dicts or a dict of columns. Every loaded
table can be snapshotted to an immutable content hash with a quality report
before it reaches a solver. Malformed input raises ``ValidationError`` naming the
row and column.
"""
from __future__ import annotations

import csv
import io
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .contracts import stable_hash, utcnow
from .errors import SolverUnavailableError, ValidationError

Row = dict[str, Any]

_UNIT_FACTORS = {
    "distance": {"m": 1.0, "km": 1000.0, "mi": 1609.344, "ft": 0.3048},
    "time": {"s": 1.0, "min": 60.0, "h": 3600.0, "day": 86400.0},
    "mass": {"kg": 1.0, "g": 0.001, "t": 1000.0, "lb": 0.45359237},
    "power": {"w": 1.0, "kw": 1e3, "mw": 1e6},
}


def convert_units(value: float, from_unit: str, to_unit: str) -> float:
    """Convert between units of the same dimension (distance, time, mass, power)."""
    f, t = from_unit.lower(), to_unit.lower()
    for dim, table in _UNIT_FACTORS.items():
        if f in table and t in table:
            return float(value) * table[f] / table[t]
    raise ValidationError(f"cannot convert {from_unit!r} to {to_unit!r}: different or unknown dimensions",
                          code="SQ-250", remediation="Supported units: " + "; ".join(f"{d}: {', '.join(u)}" for d, u in _UNIT_FACTORS.items()))


def load_table(source: Any, *, sheet: str | int | None = None, sep: str | None = None,
               columns: Sequence[str] | None = None) -> list[Row]:
    """Load rows from a path, DataFrame, list of dicts or dict of columns.

    ``columns`` keeps only the named columns; for Parquet only those columns are read from disk.
    Malformed CSV rows (more or fewer fields than the header) raise ValidationError SQ-255 with the line number.
    """
    rows = _load_rows(source, sheet=sheet, sep=sep, columns=columns)
    if columns is not None:
        cols = list(columns)
        if rows:
            missing = [c for c in cols if c not in rows[0]]
            if missing:
                raise ValidationError(f"columns not found: {missing}; available: {list(rows[0])}", code="SQ-256")
        rows = [{c: r.get(c) for c in cols} for r in rows]
    return rows


def _read_csv(text: str, delim: str) -> list[Row]:
    reader = csv.reader(io.StringIO(text), delimiter=delim)
    try:
        header = next(reader)
    except StopIteration:
        return []
    header = [h.strip() for h in header]
    if len(set(header)) != len(header):
        dup = sorted({h for h in header if header.count(h) > 1})
        raise ValidationError(f"duplicate column names in header: {dup}", code="SQ-255")
    out: list[Row] = []
    for values in reader:
        if not values or (len(values) == 1 and not values[0].strip()):
            continue
        if len(values) != len(header):
            raise ValidationError(f"malformed row at line {reader.line_num}: {len(values)} field(s), header has "
                                  f"{len(header)}", code="SQ-255",
                                  remediation="Fix the row, or quote fields that contain the separator.",
                                  details={"line": reader.line_num, "fields": len(values), "expected": len(header)})
        out.append({k: _parse_scalar(v) for k, v in zip(header, values)})
    return out


def _load_rows(source: Any, *, sheet: str | int | None, sep: str | None, columns: Sequence[str] | None) -> list[Row]:
    if source is None:
        raise ValidationError("no input data given")
    if hasattr(source, "to_dict") and hasattr(source, "columns"):  # pandas DataFrame
        return [{str(k): _clean(v) for k, v in r.items()} for r in source.to_dict(orient="records")]
    if isinstance(source, Mapping):
        cols = list(source)
        lengths = {len(source[c]) for c in cols} if cols else {0}
        if len(lengths) != 1:
            raise ValidationError(f"columns have different lengths: { {c: len(source[c]) for c in cols} }")
        n = lengths.pop()
        return [{c: _clean(source[c][i]) for c in cols} for i in range(n)]
    if isinstance(source, (list, tuple)):
        if source and not isinstance(source[0], Mapping):
            raise ValidationError("a list input must contain dicts (one per row)")
        return [{str(k): _clean(v) for k, v in r.items()} for r in source]
    if isinstance(source, (str, Path)):
        from .security import safe_path
        p = safe_path(source)
        if not p.exists():
            raise ValidationError(f"input file {str(source)!r} not found", code="SQ-251")
        suffix = p.suffix.lower()
        if suffix in {".csv", ".tsv", ".txt"}:
            text = p.read_text(encoding="utf-8-sig")
            delim = sep or ("\t" if suffix == ".tsv" else _sniff(text))
            return _read_csv(text, delim)
        if suffix == ".json":
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, Mapping) and sheet is not None:
                data = data[sheet]
            return load_table(data)
        if suffix in {".ndjson", ".jsonl"}:
            return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
        if suffix in {".xlsx", ".xlsm"}:
            return _read_xlsx(p, sheet)
        if suffix == ".parquet":
            return _read_parquet(p, columns)
        raise ValidationError(f"unsupported file type {suffix!r}", code="SQ-252",
                              remediation="Use CSV, TSV, JSON, NDJSON, XLSX or Parquet.")
    raise ValidationError(f"cannot load data from {type(source).__name__}")


def load_workbook_sheets(path: str | Path) -> dict[str, list[Row]]:
    """All sheets of an Excel workbook as {sheet name: rows} (header row first)."""
    try:
        import openpyxl
    except ImportError:
        raise SolverUnavailableError("Excel input needs openpyxl: pip install 'sansqrit[data]'") from None
    from .security import safe_path
    wb = openpyxl.load_workbook(safe_path(path), read_only=True, data_only=True)
    return {ws.title: _sheet_rows(ws) for ws in wb.worksheets}


def _read_xlsx(p: Path, sheet: str | int | None) -> list[Row]:
    try:
        import openpyxl
    except ImportError:
        raise SolverUnavailableError("Excel input needs openpyxl: pip install 'sansqrit[data]'") from None
    wb = openpyxl.load_workbook(p, read_only=True, data_only=True)
    if sheet is None:
        ws = wb.worksheets[0]
    elif isinstance(sheet, int):
        ws = wb.worksheets[sheet]
    else:
        if sheet not in wb.sheetnames:
            raise ValidationError(f"sheet {sheet!r} not found; sheets: {wb.sheetnames}")
        ws = wb[sheet]
    return _sheet_rows(ws)


def _sheet_rows(ws: Any) -> list[Row]:
    rows = list(ws.iter_rows(values_only=True))
    if not rows:
        return []
    header = [str(h).strip() if h is not None else f"col{i}" for i, h in enumerate(rows[0])]
    out = []
    for r in rows[1:]:
        if r is None or all(v is None for v in r):
            continue
        out.append({header[i]: _clean(v) for i, v in enumerate(r) if i < len(header)})
    return out


def _read_parquet(p: Path, columns: Sequence[str] | None = None) -> list[Row]:
    cols = list(columns) if columns is not None else None
    try:
        import pyarrow.parquet as pq
    except ImportError:
        try:
            import pandas as pd
            return load_table(pd.read_parquet(p, columns=cols))
        except ImportError:
            raise SolverUnavailableError("Parquet input needs pyarrow: pip install 'sansqrit[data]'") from None
    try:
        table = pq.read_table(p, columns=cols)
    except (KeyError, ValueError) as e:
        raise ValidationError(f"Parquet column selection failed: {e}", code="SQ-256") from None
    return [{k: _clean(v) for k, v in r.items()} for r in table.to_pylist()]


def _sniff(text: str) -> str:
    try:
        return csv.Sniffer().sniff(text[:4096], delimiters=",;\t|").delimiter
    except csv.Error:
        return ","


def _parse_scalar(v: Any) -> Any:
    if v is None:
        return None
    s = str(v).strip()
    if s == "" or s.lower() in {"na", "n/a", "null", "none", "nan"}:
        return None
    try:
        if s.lower() in {"true", "false"}:
            return s.lower() == "true"
        i = int(s)
        return i
    except ValueError:
        pass
    try:
        return float(s.replace(",", "")) if s.replace(",", "").replace(".", "", 1).lstrip("-").isdigit() else float(s)
    except ValueError:
        return s


def _clean(v: Any) -> Any:
    if v is None:
        return None
    try:
        import numpy as np
        if isinstance(v, np.generic):
            v = v.item()
    except ImportError:  # pragma: no cover
        pass
    if isinstance(v, float) and math.isnan(v):
        return None
    if isinstance(v, str):
        return _parse_scalar(v)
    return v


# ------------------------------------------------------------------- schema
@dataclass
class Field:
    name: str
    type: str = "float"        # float | int | str | bool | list
    required: bool = True
    default: Any = None
    aliases: tuple[str, ...] = ()
    minimum: float | None = None
    maximum: float | None = None
    unit: str | None = None
    description: str = ""


@dataclass
class Schema:
    name: str
    fields: list[Field]

    def field_names(self) -> list[str]:
        return [f.name for f in self.fields]

    def describe(self) -> list[dict[str, Any]]:
        return [{"name": f.name, "type": f.type, "required": f.required, "unit": f.unit, "aliases": list(f.aliases),
                 "description": f.description} for f in self.fields]


@dataclass
class QualityReport:
    schema: str
    rows: int
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    missing: dict[str, int] = field(default_factory=dict)
    duplicates: int = 0
    snapshot_id: str = ""
    quarantined: list[dict[str, Any]] = field(default_factory=list)
    imputed: dict[str, list[int]] = field(default_factory=dict)
    created_at: str = field(default_factory=utcnow)

    @property
    def ok(self) -> bool:
        return not self.errors

    def to_dict(self) -> dict[str, Any]:
        return {"schema": self.schema, "rows": self.rows, "ok": self.ok, "errors": self.errors, "warnings": self.warnings,
                "missing": self.missing, "duplicates": self.duplicates, "snapshot_id": self.snapshot_id,
                "quarantined": self.quarantined, "imputed": self.imputed,
                "created_at": self.created_at}


def infer_schema(rows: Sequence[Row], name: str = "inferred") -> Schema:
    """Guess column types from values (DATA-018)."""
    cols: dict[str, set[str]] = {}
    texts: dict[str, list[str]] = {}
    for r in rows:
        for k, v in r.items():
            if isinstance(v, str):
                texts.setdefault(k, []).append(v.strip())
                v = _parse_scalar(v)
            t = "none" if v is None else ("bool" if isinstance(v, bool) else "int" if isinstance(v, int) else
                                          "float" if isinstance(v, float) else "list" if isinstance(v, list) else "str")
            cols.setdefault(k, set()).add(t)
    for k, vals in texts.items():
        _check_ambiguous_text(k, [x for x in vals if x])
    fields = []
    for k, ts in cols.items():
        ts.discard("none")
        t = "str" if "str" in ts else "float" if "float" in ts else "int" if "int" in ts else "bool" if "bool" in ts else "str"
        fields.append(Field(k, t, required=False))
    return Schema(name, fields)


_CURRENCY = "$€£¥₹"


def _check_ambiguous_text(col: str, vals: list[str]) -> None:
    """Refuse to guess date order or currency (DATA-018): dd/mm vs mm/dd, or mixed currency symbols."""
    import re
    dates = [v for v in vals if re.fullmatch(r"\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}", v)]
    if dates and len(dates) == len(vals):
        firsts = [int(re.split(r"[/.-]", d)[0]) for d in dates]
        seconds = [int(re.split(r"[/.-]", d)[1]) for d in dates]
        if max(firsts) <= 12 and max(seconds) <= 12:
            raise ValidationError(f"column {col!r}: dates like {dates[0]!r} could be day/month or month/day",
                                  code="SQ-257", remediation="Use ISO dates (YYYY-MM-DD) or give the column a schema.")
    symbols = {v[0] for v in vals if v and v[0] in _CURRENCY} | {v[-1] for v in vals if v and v[-1] in _CURRENCY}
    if symbols and (len(symbols) > 1 or any(not (v[0] in _CURRENCY or v[-1] in _CURRENCY) for v in vals)):
        raise ValidationError(f"column {col!r} mixes currencies or plain numbers: {sorted(symbols)}", code="SQ-257",
                              remediation="Convert to one currency first; Sansqrit does not guess exchange rates.")
    if symbols:
        raise ValidationError(f"column {col!r} holds currency amounts ({symbols.pop()})", code="SQ-257",
                              remediation="Strip the symbol and declare the currency in a schema Field(unit=...).")


def apply_schema(rows: Sequence[Row], schema: Schema, *, mapping: Mapping[str, str] | None = None,
                 strict: bool = True) -> tuple[list[Row], QualityReport]:
    """Map columns (explicit mapping, then aliases, then case-insensitive name), coerce types, check ranges."""
    mapping = dict(mapping or {})
    rep = QualityReport(schema.name, len(rows))
    if not rows:
        rep.errors.append("no rows")
        if strict:
            raise ValidationError(f"{schema.name}: input has no rows", code="SQ-253")
        return [], rep
    # 2.0.0a2 fix: use the columns of every row, not only the first (a column missing from row 1 was ignored)
    available = list(dict.fromkeys(k for r in rows for k in r))
    lower = {c.lower().strip(): c for c in available}
    resolved: dict[str, str | None] = {}
    for f in schema.fields:
        src = mapping.get(f.name)
        if src is None:
            for cand in (f.name, *f.aliases):
                if cand in available:
                    src = cand; break
                if cand.lower() in lower:
                    src = lower[cand.lower()]; break
        resolved[f.name] = src
        if src is not None and mapping.get(f.name) is None:
            rivals = [g.name for g in schema.fields if g is not f and mapping.get(g.name) is None
                      and any(c == src or c.lower() == src.lower() for c in (g.name, *g.aliases))]
            if rivals:
                rep.errors.append(f"column {src!r} matches both {f.name!r} and {rivals}; pass mapping= to choose")
        if src is None and f.required and f.default is None:
            rep.errors.append(f"missing required column {f.name!r} (aliases {list(f.aliases)}); columns found: {available}")
    out: list[Row] = []
    seen: set[str] = set()
    schema_errors = list(rep.errors)
    for i, r in enumerate(rows, start=1):
        o: Row = {}
        row_errors: list[str] = []
        for f in schema.fields:
            src = resolved[f.name]
            v = r.get(src) if src else None
            if v is None:
                if f.default is not None:
                    v = f.default
                    rep.imputed.setdefault(f.name, []).append(i)
                elif f.required:
                    rep.missing[f.name] = rep.missing.get(f.name, 0) + 1
                    row_errors.append(f"row {i}: {f.name} is empty")
                    continue
                else:
                    rep.missing[f.name] = rep.missing.get(f.name, 0) + 1
                    o[f.name] = None
                    continue
            try:
                v = _coerce(v, f.type)
            except (TypeError, ValueError):
                row_errors.append(f"row {i}: {f.name}={v!r} is not a valid {f.type}")
                continue
            if f.minimum is not None and isinstance(v, (int, float)) and v < f.minimum:
                row_errors.append(f"row {i}: {f.name}={v} below minimum {f.minimum}")
            if f.maximum is not None and isinstance(v, (int, float)) and v > f.maximum:
                row_errors.append(f"row {i}: {f.name}={v} above maximum {f.maximum}")
            o[f.name] = v
        if row_errors:
            if len(rep.errors) < 50:
                rep.errors.extend(row_errors)
            rep.quarantined.append({"row": i, "errors": row_errors, "data": dict(r)})
            continue
        key = stable_hash(o)
        if key in seen:
            rep.duplicates += 1
        seen.add(key)
        out.append(o)
    if rep.duplicates:
        rep.warnings.append(f"{rep.duplicates} duplicate row(s)")
    extra = set(available) - {v for v in resolved.values() if v}
    if extra:
        rep.warnings.append(f"ignored columns: {sorted(extra)}")
    rep.snapshot_id = snapshot_id(out)
    if rep.imputed:
        rep.warnings.append("defaults used: " + ", ".join(f"{k} in {len(v)} row(s)" for k, v in rep.imputed.items()))
    if schema_errors and not strict:
        raise ValidationError(f"{schema.name}: " + "; ".join(schema_errors), code="SQ-254", details=rep.to_dict(),
                              remediation="Pass mapping={'field': 'your column'}.")
    if strict and rep.errors:
        raise ValidationError(f"{schema.name}: {len(rep.errors)} data problem(s): " + "; ".join(rep.errors[:5]),
                              code="SQ-254", details=rep.to_dict(),
                              remediation="Fix the listed rows or pass mapping={'field': 'your column'}.")
    return out, rep


def _coerce(v: Any, t: str) -> Any:
    if t == "float":
        return float(v)
    if t == "int":
        f = float(v)
        if abs(f - round(f)) > 1e-9:
            raise ValueError("not an integer")
        return int(round(f))
    if t == "bool":
        if isinstance(v, str):
            return v.strip().lower() in {"1", "true", "yes", "y"}
        return bool(v)
    if t == "list":
        if isinstance(v, str):
            return [x.strip() for x in v.replace(";", ",").split(",") if x.strip()]
        return list(v) if isinstance(v, (list, tuple)) else [v]
    return str(v)


def snapshot_id(rows: Iterable[Row]) -> str:
    """Immutable content hash of a dataset snapshot (DATA-025 lineage)."""
    return stable_hash(list(rows))


def profile(rows: Sequence[Row]) -> dict[str, Any]:
    """Per-column counts, missing values and numeric ranges (DATA-022)."""
    cols: dict[str, dict[str, Any]] = {}
    for r in rows:
        for k, v in r.items():
            c = cols.setdefault(k, {"count": 0, "missing": 0, "min": None, "max": None, "distinct": set()})
            c["count"] += 1
            if v is None:
                c["missing"] += 1
                continue
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                c["min"] = v if c["min"] is None else min(c["min"], v)
                c["max"] = v if c["max"] is None else max(c["max"], v)
            if len(c["distinct"]) < 1000:
                c["distinct"].add(json.dumps(v, default=str))
    return {k: {**{kk: vv for kk, vv in c.items() if kk != "distinct"}, "distinct": len(c["distinct"])} for k, c in cols.items()}


def write_table(rows: Sequence[Row], path: str | Path) -> str:
    """Write rows to CSV, JSON, XLSX or Parquet (output connector, DATA-057)."""
    from .security import safe_path
    p = safe_path(path, write=True)
    rows = list(rows)
    suffix = p.suffix.lower()
    fields = list(dict.fromkeys(k for r in rows for k in r))
    if suffix == ".csv":
        with p.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for r in rows:
                w.writerow({k: json.dumps(v) if isinstance(v, (list, dict)) else v for k, v in r.items()})
    elif suffix == ".json":
        p.write_text(json.dumps(rows, indent=2, default=str), encoding="utf-8")
    elif suffix == ".xlsx":
        try:
            import openpyxl
        except ImportError:
            raise SolverUnavailableError("Excel output needs openpyxl: pip install 'sansqrit[data]'") from None
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.append(fields)
        for r in rows:
            ws.append([json.dumps(r.get(k)) if isinstance(r.get(k), (list, dict)) else r.get(k) for k in fields])
        wb.save(p)
    elif suffix == ".parquet":
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
        except ImportError:
            raise SolverUnavailableError("Parquet output needs pyarrow: pip install 'sansqrit[data]'") from None
        cols = {k: [json.dumps(r.get(k)) if isinstance(r.get(k), (list, dict)) else r.get(k) for r in rows] for k in fields}
        pq.write_table(pa.table(cols), p)
    else:
        raise ValidationError(f"unsupported output type {suffix!r}", remediation="Use .csv, .json, .xlsx or .parquet.")
    return str(p)
