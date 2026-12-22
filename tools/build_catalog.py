"""Rebuild src/sansqrit/catalog/register.json.gz from the unified register export.

usage: python tools/build_catalog.py <unified_register.json> <gaps.json>
"""
import gzip
import json
import sys
from pathlib import Path

KEEP = ["id", "source", "sheet", "workstream", "feature", "layer", "state", "priority", "release", "track",
        "fp", "acceptance", "call"]  # internal evidence and rationale columns are not shipped

rows = json.load(open(sys.argv[1], encoding="utf-8"))
gaps = json.load(open(sys.argv[2], encoding="utf-8"))
out = {"schema": "sansqrit.catalog/1", "source": "Sansqrit V2 Unified Master Specification register (21 Dec 2026)",
       "rows": [{k: r.get(k, "") for k in KEEP} for r in rows],
       "gaps": [{"id": g[0], "feature": g[1], "kind": g[2], "fix": g[3], "release": g[4]} for g in gaps]}
dest = Path(__file__).resolve().parents[1] / "src" / "sansqrit" / "catalog" / "register.json.gz"
dest.write_bytes(gzip.compress(json.dumps(out, ensure_ascii=False, separators=(",", ":")).encode("utf-8")))
print(f"wrote {dest} with {len(out['rows'])} rows and {len(out['gaps'])} gaps")
