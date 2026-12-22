"""Searchable catalog of every unified register row and architecture gap, with its package status.

>>> import sansqrit as sq
>>> sq.catalog.summary()["rows"]
1353
>>> sq.catalog.get("IND-065")["status"]
'available'
>>> sq.catalog.require("AR-001")   # raises FeatureNotAvailableError for rows that are not implemented

Status values are explained in :mod:`sansqrit.catalog.status_map`. Rows that are not
implemented are never simulated with fake results.
"""
from __future__ import annotations

import gzip
import json
import re
from collections import Counter
from functools import lru_cache
from importlib import resources
from typing import Any

from ..errors import FeatureNotAvailableError, ValidationError
from .status_map import GAPS, STATUS

AVAILABLE_STATES = {"available", "available_0_3"}


@lru_cache(maxsize=1)
def _data() -> dict[str, Any]:
    with resources.files("sansqrit").joinpath("catalog/register.json.gz").open("rb") as f:
        return json.loads(gzip.decompress(f.read()).decode("utf-8"))


def _decorate(row: dict[str, Any], table: dict[str, tuple[str, list[str], str]], kind: str) -> dict[str, Any]:
    status, apis, note = table.get(row["id"], ("not_available", [], ""))
    out = dict(row)
    out["kind"] = kind
    out["status"] = status
    out["apis"] = list(apis)
    out["note"] = note
    if status == "not_available":
        pr = row.get("priority", "")
        out["note"] = note or ("research backlog; promoted one item at a time with a user and a benchmark" if pr == "P3"
                               else f"planned for {row.get('release') or 'a later release'}")
    return out


@lru_cache(maxsize=1)
def _rows() -> list[dict[str, Any]]:
    d = _data()
    rows = [_decorate(r, STATUS, "register") for r in d["rows"]]
    rows += [_decorate({"id": g["id"], "feature": g["feature"], "layer": "architecture gap", "priority": "",
                        "release": g["release"], "acceptance": g["fix"], "state": g["kind"], "sheet": "Gap register",
                        "workstream": "Architecture", "source": "Architecture", "track": "", "fp": "", "call": ""},
                       GAPS, "gap") for g in d["gaps"]]
    return rows


def rows(*, status: str | None = None, priority: str | None = None, layer: str | None = None,
         kind: str | None = None) -> list[dict[str, Any]]:
    """All catalog rows, optionally filtered."""
    out = _rows()
    if status:
        out = [r for r in out if r["status"] == status]
    if priority:
        out = [r for r in out if r.get("priority") == priority]
    if layer:
        out = [r for r in out if layer.lower() in (r.get("layer") or "").lower()]
    if kind:
        out = [r for r in out if r["kind"] == kind]
    return out


def get(row_id: str) -> dict[str, Any]:
    for r in _rows():
        if r["id"] == row_id:
            return r
    raise ValidationError(f"no catalog row {row_id!r}")


def search(query: str, *, limit: int = 25, status: str | None = None) -> list[dict[str, Any]]:
    """Keyword search over id, feature, acceptance, layer and sheet."""
    words = set(re.findall(r"[a-z0-9]+", query.lower()))
    scored = []
    for r in rows(status=status):
        hay = " ".join(str(r.get(k, "")) for k in ("id", "feature", "acceptance", "layer", "sheet", "workstream", "call")).lower()
        toks = set(re.findall(r"[a-z0-9]+", hay))
        from ..registry import _overlap
        s = _overlap(words, toks) + (5 if query.lower() == r["id"].lower() else 0) + (2 if query.lower() in hay else 0)
        if s:
            scored.append((s, r))
    scored.sort(key=lambda t: (-t[0], t[1]["id"]))
    return [{k: r[k] for k in ("id", "feature", "status", "priority", "release", "apis", "note")} for _, r in scored[:limit]]


def require(row_id: str) -> dict[str, Any]:
    """Return the row if it is available; otherwise raise FeatureNotAvailableError (never a fake result)."""
    r = get(row_id)
    if r["status"] not in AVAILABLE_STATES | {"partial", "partial_0_3"}:
        raise FeatureNotAvailableError(f"{row_id} ({r['feature']}) is not available in this release: {r['note']}",
                                       details={"row": row_id, "priority": r.get("priority"), "release": r.get("release")})
    return r


def summary() -> dict[str, Any]:
    reg = rows(kind="register")
    by_status = Counter(r["status"] for r in reg)
    by_priority: dict[str, Counter] = {}
    for r in reg:
        by_priority.setdefault(r.get("priority") or "-", Counter())[r["status"]] += 1
    gaps = rows(kind="gap")
    return {"rows": len(reg), "by_status": dict(by_status),
            "by_priority": {k: dict(v) for k, v in sorted(by_priority.items())},
            "gaps": len(gaps), "gaps_by_status": dict(Counter(r["status"] for r in gaps))}


def capability_counts() -> dict[str, Any]:
    """Numbers for README and website, computed from the code (NEW-006)."""
    from .. import __version__
    from ..registry import REGISTRY
    from ..solvers import list_solvers
    import inspect
    from .. import quantum
    s = summary()
    fns = REGISTRY.manifests()
    return {"version": __version__, "registered_functions": len(fns),
            "available_functions": sum(1 for m in fns if m.available),
            "catalogued_unavailable_functions": sum(1 for m in fns if not m.available),
            "solvers": len(list_solvers()), "solvers_available_here": sum(1 for x in list_solvers() if x["available"]),
            "quantum_api_names": len([n for n in dir(quantum) if not n.startswith("_") and callable(getattr(quantum, n)) and not inspect.ismodule(getattr(quantum, n))]),
            "register_rows": s["rows"], "register_rows_by_status": s["by_status"], "gaps": s["gaps_by_status"]}


def capability_matrix() -> list[dict[str, Any]]:
    """Cross-engine and solver compatibility matrix (V2-177)."""
    from ..solvers import list_solvers
    engines = [
        {"name":"tensor-selected","kind":"selected output","exact":True,"limits":"individual tensor elements and tensor count, not total RSS","supports":"measurement-free unitary amplitude; bounded local Pauli light cone"},
        {"name": "matrix-dd", "kind": "typed simulator", "exact": True, "limits": "bounded weighted nodes and work; up to 500 logical wires", "supports": "static one-to-five-wire blocks within MatrixEngine budget; terminal sampling"},
        {"name": "matrix-factor", "kind": "typed simulator", "exact": True, "limits": "500 wires in independent bounded entangled blocks", "supports": "static gates; terminal sampling; per-block growth guard"},
        {"name": "matrix-product", "kind": "typed simulator", "exact": True, "limits": "500 separable wires; sampling work bound", "supports": "single-wire unitary gates and SWAP; terminal sampling"},
        {"name": "matrix-sparse", "kind": "typed simulator", "exact": True, "limits": "support and local block budgets", "supports": "local gate transitions and structured controlled gates"},
        {"name": "statevector-reference", "kind": "simulator", "exact": True, "limits": "26 qubits (memory guard)",
         "supports": "all CircuitIR gates, unitaries, mid-circuit measurement, reset, single-bit conditions"},
        {"name": "sparse", "kind": "simulator (0.3)", "exact": True, "limits": "nonzero amplitudes", "supports": "legacy gate set"},
        {"name": "mps", "kind": "simulator (0.3)", "exact": False, "limits": "bond dimension", "supports": "1- and 2-qubit gates"},
        {"name": "stabilizer", "kind": "simulator (0.3)", "exact": True, "limits": "Clifford gates only", "supports": "H, S, CNOT, Pauli"},
        {"name": "density", "kind": "simulator (0.3)", "exact": True, "limits": "small registers", "supports": "noise channels"},
        {"name": "hierarchical", "kind": "simulator (0.3)", "exact": True, "limits": "independent blocks", "supports": "legacy gate set"},
    ]
    return engines + [{**x, "kind": f"solver ({x['kind']})"} for x in list_solvers()]


def export(path: str) -> str:
    """Write the catalog with statuses to CSV, JSON or XLSX."""
    from ..data_io import write_table
    return write_table([{k: v for k, v in r.items()} for r in _rows()], path)


__all__ = ["rows", "get", "search", "require", "summary", "capability_counts", "capability_matrix", "export"]
