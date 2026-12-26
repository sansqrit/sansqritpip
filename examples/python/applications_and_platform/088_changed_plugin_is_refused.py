"""Approval covers one exact set of files.

Editing the plugin after review makes the load fail.
"""
import json
import sys
from pathlib import Path

import sansqrit as sq
from sansqrit.errors import SecurityError
from sansqrit.registry import FunctionRegistry

site = Path("site_edit").resolve()
package, info = site / "demo_plug_edit", site / "demo_plug_edit-2.0.dist-info"
package.mkdir(parents=True)
info.mkdir()
(package / "__init__.py").write_text("def provide():\n    return {}\n", encoding="utf-8")
(package / "sansqrit_plugin.json").write_text(json.dumps(
    {"schema": "sansqrit.plugin/2", "id": "demo.edit", "version": "2.0", "api": 1,
     "functions": [], "passes": []}), encoding="utf-8")
(info / "METADATA").write_text("Name: demo-plug-edit\nVersion: 2.0\n", encoding="utf-8")
(info / "entry_points.txt").write_text("[sansqrit.plugins]\ndemo = demo_plug_edit:provide\n", encoding="utf-8")
(info / "RECORD").write_text("".join(f"{p.relative_to(site).as_posix()},,\n" for p in site.rglob("*")
                                     if p.is_file()), encoding="utf-8")
sys.path.insert(0, str(site))
try:
    manager = sq.PluginManager(b"demo approval key, 32 bytes long", registry=FunctionRegistry(),
                               unsandboxed_python=True)
    before = next(r for r in manager.discover() if r["id"] == "demo.edit")["digest"]
    manager.approve("demo.edit", before, approved_by="reviewer")
    (package / "helper.py").write_text("x = 1\n", encoding="utf-8")  # an extra file appears
    row = next(r for r in manager.discover() if r["id"] == "demo.edit")
    try:
        manager.load("demo.edit")
    except SecurityError as exc:
        why = exc.message
finally:
    sys.path.remove(str(site))

assert row["digest"] != before and not row["approved"]
assert "changed since it was approved" in why
assert "demo_plug_edit" not in sys.modules
print(why)
