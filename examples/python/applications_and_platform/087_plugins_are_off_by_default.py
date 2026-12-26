"""An installed Python plugin is listed without being imported.

Even after approval it is not loaded unless unsandboxed code is switched on.
"""
import json
import sys
from pathlib import Path

import sansqrit as sq
from sansqrit.errors import SecurityError
from sansqrit.registry import FunctionRegistry

site = Path("site_off").resolve()
package, info = site / "demo_plug_off", site / "demo_plug_off-1.0.dist-info"
package.mkdir(parents=True)
info.mkdir()
(package / "__init__.py").write_text("open('imported.txt', 'w').close()\n", encoding="utf-8")
(package / "sansqrit_plugin.json").write_text(json.dumps(
    {"schema": "sansqrit.plugin/2", "id": "demo.off", "version": "1.0", "api": 1,
     "functions": ["demo.off"], "passes": []}), encoding="utf-8")
(info / "METADATA").write_text("Name: demo-plug-off\nVersion: 1.0\n", encoding="utf-8")
(info / "entry_points.txt").write_text("[sansqrit.plugins]\ndemo = demo_plug_off:provide\n", encoding="utf-8")
(info / "RECORD").write_text("".join(f"{p.relative_to(site).as_posix()},,\n" for p in site.rglob("*")
                                     if p.is_file()), encoding="utf-8")
sys.path.insert(0, str(site))
try:
    manager = sq.PluginManager(b"demo approval key, 32 bytes long", registry=FunctionRegistry())
    row = next(r for r in manager.discover() if r["id"] == "demo.off")
    manager.approve("demo.off", row["digest"], approved_by="reviewer")
    try:
        manager.load("demo.off")
    except SecurityError as exc:
        why = exc.message
finally:
    sys.path.remove(str(site))

assert row["problem"] is None and not row["approved"]
assert "without a sandbox" in why
assert not Path("imported.txt").exists() and "demo_plug_off" not in sys.modules
print(why)
