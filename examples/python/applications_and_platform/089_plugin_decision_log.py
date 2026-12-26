"""Loading a reviewed plugin and replaying the log of decisions.

An altered log entry is refused.
"""
import json
import sys
from pathlib import Path

import sansqrit as sq
from sansqrit.errors import SecurityError
from sansqrit.registry import FunctionRegistry

site = Path("site_log").resolve()
package, info = site / "demo_plug_log", site / "demo_plug_log-1.5.dist-info"
package.mkdir(parents=True)
info.mkdir()
(package / "__init__.py").write_text("def provide():\n    return {'functions': [], 'passes': []}\n",
                                     encoding="utf-8")
(package / "sansqrit_plugin.json").write_text(json.dumps(
    {"schema": "sansqrit.plugin/2", "id": "demo.log", "version": "1.5", "api": 1,
     "functions": [], "passes": []}), encoding="utf-8")
(info / "METADATA").write_text("Name: demo-plug-log\nVersion: 1.5\n", encoding="utf-8")
(info / "entry_points.txt").write_text("[sansqrit.plugins]\ndemo = demo_plug_log:provide\n", encoding="utf-8")
(info / "RECORD").write_text("".join(f"{p.relative_to(site).as_posix()},,\n" for p in site.rglob("*")
                                     if p.is_file()), encoding="utf-8")
sys.path.insert(0, str(site))
try:
    manager = sq.PluginManager(b"demo approval key, 32 bytes long", registry=FunctionRegistry(),
                               unsandboxed_python=True)
    digest = next(r for r in manager.discover() if r["id"] == "demo.log")["digest"]
    manager.approve("demo.log", digest, approved_by="reviewer")
    manager.load("demo.log")
    manager.revoke("demo.log")
    state = manager.replay()
finally:
    sys.path.remove(str(site))
    sys.modules.pop("demo_plug_log", None)

forged = [dict(e) for e in manager.log]
forged[0]["by"] = "somebody else"
try:
    manager.replay(forged)
except SecurityError as exc:
    why = exc.message
assert state["approved"] == {} and state["loaded"] == {"demo.log": digest}
assert state["entries"] == 3 and state["last_hash"] == manager.log[-1]["hash"]
assert "entry 0" in why
print(why)
