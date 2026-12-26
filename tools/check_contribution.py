"""The documented checks of an installed plugin: python tools/check_contribution.py <plugin id> (see CONTRIBUTING.md)."""
import secrets
import sys
from importlib import metadata

from sansqrit.plugins_a23 import GROUP, PluginManager


def check(plugin_id: str) -> list[str]:
    """Problems found; an empty list means the plugin passes. This tests behaviour, it is not a review of the code."""
    manager = PluginManager(secrets.token_bytes(32), unsandboxed_python=True)  # the check runs the plugin: use it on code you trust
    rows = [r for r in manager.discover() if r.get("id") == plugin_id]
    if not rows:
        return [f"no installed plugin {plugin_id!r}"]
    row, problems = rows[0], []
    if row.get("problem"):
        return [row["problem"]]
    for ep in metadata.entry_points(group=GROUP):
        dist = ep.dist
        if dist is not None and ep.value.split(":")[0].split(".")[0] in {p.parts[0] for p in dist.files or []}:
            meta = dist.metadata
            if not (meta.get("License") or meta.get("License-Expression")):
                problems.append(f"{meta.get('Name')} declares no licence")
    manager.approve(plugin_id, row["digest"], approved_by="contribution check (not a review)")
    manager.load(plugin_id)
    report = manager.conformance(plugin_id)
    problems += [f"{c['name']}: {c['problem']}" for c in report["checks"] if not c["ok"]]
    if not report["conforms"] and not problems:
        problems.append("not everything the plugin declares has a contract")
    return problems


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python tools/check_contribution.py <plugin id>")
    found = check(sys.argv[1])
    print("\n".join(found) or "passes")
    raise SystemExit(1 if found else 0)
