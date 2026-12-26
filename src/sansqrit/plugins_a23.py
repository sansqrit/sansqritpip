"""Third-party Python plugins: found without importing them, loaded only after a signed approval.

A plugin is an installed distribution with an entry point in the group ``sansqrit.plugins`` and a static file
``sansqrit_plugin.json`` inside its package::

    {"schema": "sansqrit.plugin/2", "id": "acme.tools", "version": "1.0", "api": 1,
     "functions": ["acme.double"], "passes": ["acme.drop_identity"]}

The entry point names a function that returns ``{"functions": [DecisionFunction, ...], "passes": [CompilerPass, ...]}``.

An optional ``contracts`` entry holds a test case for each name; ``PluginManager.conformance`` runs them.

What is guaranteed: an unapproved, changed or incompatible plugin is never imported, so none of its code runs and it cannot
read the environment of the caller. What is not: an approved plugin is ordinary Python with the full rights of the process.
That is why loading is off unless the manager is made with ``unsandboxed_python=True``. Sandboxed plugins are in ``wasm_a46``.
Approve only code you have reviewed. The approval key is a shared secret kept by the caller.
"""
from __future__ import annotations

import hashlib
import hmac
import importlib
import importlib.util
import json
import sys
import time
from importlib import metadata
from pathlib import Path

import numpy as np

from .compiler_passes import CompilerPass, PassManager
from .contracts import to_jsonable
from .errors import ResourceLimitExceeded, SecurityError, ValidationError
from .formats_a23 import CONSTRUCTS, same_circuit
from .quantum import CircuitIR
from .registry import REGISTRY, DecisionFunction

GROUP = "sansqrit.plugins"
SCHEMA = "sansqrit.plugin/2"
API_VERSION = 1
_IGNORED = {"RECORD", "INSTALLER", "REQUESTED", "direct_url.json"}


def _files(dist) -> dict[str, Path]:
    """Every file the plugin could run: those it lists, and any others lying in the same package folders."""
    listed = {}
    for f in dist.files or ():
        path = Path(dist.locate_file(f)).resolve()
        if path.is_file():
            listed[path] = f
    if not listed:
        raise SecurityError("the distribution does not list its files")
    base = Path(dist.locate_file("")).resolve()
    folders = {base / p.relative_to(base).parts[0] for p in listed if p.is_relative_to(base) and len(p.relative_to(base).parts) > 1}
    found = dict.fromkeys(listed)
    for folder in folders:
        if not folder.name.endswith(".dist-info"):
            found.update(dict.fromkeys(p.resolve() for p in folder.rglob("*") if p.is_file()))
    out = {}
    for path in found:
        if "__pycache__" in path.parts or path.name in _IGNORED:
            continue
        out[path.relative_to(base).as_posix() if path.is_relative_to(base) else str(path)] = path
    if len(out) > 5000 or sum(p.stat().st_size for p in out.values()) > 200 << 20:
        raise ResourceLimitExceeded("plugin distributions are limited to 5000 files and 200 MiB")
    return out


def distribution_digest(dist) -> str:
    """SHA-256 over the names and contents of the plugin's files as they are on disk now."""
    total = hashlib.sha256()
    for name, path in sorted(_files(dist).items()):
        total.update(f"{len(name)}:{name}:{hashlib.sha256(path.read_bytes()).hexdigest()}\n".encode())
    return total.hexdigest()


def _names(value, what: str) -> list[str]:
    if not isinstance(value, list) or len(value) > 200 or any(not isinstance(x, str) or not 1 <= len(x) <= 200 for x in value) or len(set(value)) != len(value):
        raise ValidationError(f"plugin manifest: {what} must be a list of distinct names")
    return value


def _read_manifest(dist, module: str) -> dict:
    wanted = module.split(".")[0] + "/sansqrit_plugin.json"
    path = _files(dist).get(wanted)
    if path is None or path.stat().st_size > 1 << 18:
        raise ValidationError(f"the plugin has no readable {wanted}")
    try:
        m = json.loads(path.read_text(encoding="utf-8"))
        if m["schema"] != SCHEMA or m["api"] != API_VERSION:
            raise ValidationError(f"plugin needs schema {m['schema']!r}, API {m['api']!r}; this release offers {SCHEMA!r}, API {API_VERSION}")
        if not isinstance(m["id"], str) or not 1 <= len(m["id"]) <= 100 or m["version"] != dist.version:
            raise ValidationError("the manifest id is invalid or its version differs from the installed version")
        _names(m["functions"], "functions"); _names(m["passes"], "passes")
        if not isinstance(m.get("contracts", {}), dict):
            raise ValidationError("plugin manifest: contracts must be an object")
    except (KeyError, TypeError, ValueError) as exc:
        if isinstance(exc, ValidationError):
            raise
        raise ValidationError(f"unreadable plugin manifest: {exc}") from exc
    return m


def _random_circuit(seed: int) -> CircuitIR:
    """Clifford gates only, so that every pass has to cope with it whatever else it claims."""
    rng, c = np.random.default_rng(seed), CircuitIR(3)
    for _ in range(12):
        a, b = (int(q) for q in rng.permutation(3)[:2])
        [lambda: c.h(a), lambda: c.s(a), lambda: c.x(a), lambda: c.cx(a, b), lambda: c.append("I", [a])][int(rng.integers(5))]()
    return c


class PluginManager:
    """Finds, approves and loads plugins, and keeps a hash-chained log of every decision."""

    def __init__(self, key: bytes, *, registry=None, approvals=(), unsandboxed_python: bool = False):
        """``unsandboxed_python`` must be True before an approved plugin is imported: a Python plugin is not contained in any way."""
        if not isinstance(key, bytes) or len(key) < 32:
            raise ValidationError("the approval key must be at least 32 secret bytes")
        self._key, self.registry = key, registry if registry is not None else REGISTRY
        if type(unsandboxed_python) is not bool:
            raise ValidationError("unsandboxed_python is True or False")
        self.unsandboxed_python = unsandboxed_python
        self.approvals = {}
        for record in approvals:
            self._check(record)
            self.approvals[record["id"]] = dict(record)
        self.loaded: dict[str, dict] = {}
        self.passes: dict[str, CompilerPass] = {}
        self.log: list[dict] = []

    # ---- approvals
    def _sign(self, record) -> str:
        body = json.dumps({k: record[k] for k in ("id", "version", "digest", "approved_by", "approved_at")}, sort_keys=True).encode()
        return hmac.new(self._key, b"sansqrit plugin approval\n" + body, hashlib.sha256).hexdigest()

    def _check(self, record) -> None:
        try:
            good = hmac.compare_digest(self._sign(record), record["signature"])
        except (KeyError, TypeError):
            good = False
        if not good:
            raise SecurityError("plugin approval has a missing or wrong signature")

    def approve(self, plugin_id: str, digest: str, *, approved_by: str) -> dict:
        """Sign one exact version of a plugin. ``digest`` must be the value the reviewer looked at."""
        row = self._find(plugin_id)
        if not hmac.compare_digest(row["digest"], digest):
            raise SecurityError("the installed plugin is not the one that was reviewed")
        if not isinstance(approved_by, str) or not approved_by.strip():
            raise ValidationError("an approver is required")
        record = {"id": plugin_id, "version": row["version"], "digest": digest, "approved_by": approved_by, "approved_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        record["signature"] = self._sign(record)
        self.approvals[plugin_id] = record
        self._record("approve", plugin_id, digest, "ok", approved_by)
        return dict(record)

    def revoke(self, plugin_id: str) -> None:
        """Remove an approval. Code already loaded stays in this process until it ends."""
        if self.approvals.pop(plugin_id, None) is None:
            raise ValidationError(f"no approval for {plugin_id!r}")
        self._record("revoke", plugin_id, "", "ok")

    # ---- discovery
    def discover(self) -> list[dict]:
        """All installed plugins with their manifest, digest and status. Nothing is imported."""
        rows, count = [], {}
        for ep in metadata.entry_points(group=GROUP):
            row = {"entry_point": ep.name, "target": ep.value, "distribution": ep.dist.name if ep.dist else None, "id": None, "problem": None, "_ep": ep}
            try:
                if ep.dist is None:
                    raise ValidationError("the entry point belongs to no distribution")
                m = _read_manifest(ep.dist, ep.module)
                row.update(id=m["id"], version=m["version"], digest=distribution_digest(ep.dist), functions=m["functions"], passes=m["passes"], contracts=m.get("contracts", {}))
                count[m["id"]] = count.get(m["id"], 0) + 1
            except (ValidationError, SecurityError, ResourceLimitExceeded, OSError) as exc:
                row["problem"] = str(exc)
            rows.append(row)
        for row in rows:
            if row["id"] and count[row["id"]] > 1:
                row["problem"] = f"plugin id {row['id']!r} is claimed by {count[row['id']]} distributions"
            a = self.approvals.get(row["id"])
            row["approved"] = bool(a and not row["problem"] and a["digest"] == row["digest"] and a["version"] == row["version"])
        return rows

    def _find(self, plugin_id: str) -> dict:
        rows = [r for r in self.discover() if r["id"] == plugin_id]
        if not rows:
            raise ValidationError(f"no installed plugin {plugin_id!r}")
        if rows[0]["problem"]:
            raise ValidationError(rows[0]["problem"])
        return rows[0]

    # ---- loading
    def load(self, plugin_id: str) -> dict:
        """Import an approved plugin and register what its manifest declares, or refuse without running any of it."""
        digest = ""
        try:
            if plugin_id in self.loaded:
                raise ValidationError(f"{plugin_id} is already loaded")
            row = self._find(plugin_id)
            digest, ep = row["digest"], row["_ep"]
            approval = self.approvals.get(plugin_id)
            if approval is None:
                raise SecurityError(f"{plugin_id} is not approved")
            self._check(approval)
            if approval["digest"] != digest or approval["version"] != row["version"]:
                raise SecurityError(f"{plugin_id} has changed since it was approved")
            taken = [n for n in row["functions"] if n in self.registry.names(include_unavailable=True)] + [n for n in row["passes"] if n in self.passes]
            if taken:
                raise ValidationError(f"{plugin_id} declares names that already exist: {taken}")
            top = ep.module.split(".")[0]
            spec = importlib.util.find_spec(top) if top not in sys.modules else None
            if spec is None or spec.origin is None or Path(spec.origin).resolve() not in _files(ep.dist).values():
                raise SecurityError(f"importing {top!r} would not load the approved files")
            if not self.unsandboxed_python:
                raise SecurityError(f"{plugin_id} is Python code, which runs without a sandbox; this is off unless the manager is made with unsandboxed_python=True",
                                    remediation="Use a sandboxed WebAssembly plugin (sansqrit.wasm_a46), or turn unsandboxed Python on if you trust this code as your own.")
            provided = ep.load()()
            functions, passes = list(provided.get("functions", ())), list(provided.get("passes", ()))
            if any(not isinstance(f, DecisionFunction) for f in functions) or any(not isinstance(p, CompilerPass) for p in passes):
                raise ValidationError("the plugin returned objects of the wrong type")
            if sorted(f.manifest.name for f in functions) != sorted(row["functions"]) or sorted(p.name for p in passes) != sorted(row["passes"]):
                raise ValidationError("the plugin does not provide exactly what its manifest declares")
        except Exception as exc:
            self._record("load", plugin_id, digest, f"refused: {type(exc).__name__}: {exc}"[:300])
            raise
        for f in functions:
            self.registry.register(f)
        for p in passes:
            self.passes[p.name] = p
        info = {"id": plugin_id, "version": row["version"], "digest": digest, "functions": row["functions"], "passes": row["passes"], "approved_by": approval["approved_by"], "contracts": row["contracts"]}
        self.loaded[plugin_id] = info
        self._record("load", plugin_id, digest, "ok", approval["approved_by"])
        return dict(info)

    # ---- contract tests
    def conformance(self, plugin_id: str) -> dict:
        """Run the contract tests of a loaded plugin; ``conforms`` is true only if everything it claims is confirmed.

        The manifest needs an entry in ``contracts`` for each name it declares. For a function: ``{"inputs": {...}, "solution": ...}``;
        it must return that solution twice in every mode its own manifest lists. For a pass: ``{"supports": [...]}`` with names
        from ``sansqrit.formats_a23.CONSTRUCTS``; the pass must keep the meaning of a circuit with each of them, and of random ones.
        """
        if plugin_id not in self.loaded:
            raise ValidationError(f"{plugin_id!r} is not loaded")
        info = self.loaded[plugin_id]
        contracts = info["contracts"]
        checks = []

        def check(name, what, call):
            try:
                problem = call()
            except Exception as exc:  # a plugin may raise anything
                problem = f"{type(exc).__name__}: {exc}"[:300]
            checks.append({"name": name, "check": what, "ok": problem is None, "problem": problem})

        def function(name, contract, mode):
            answers = [self.registry.run(name, mode=mode, **contract["inputs"]) for _ in range(2)]
            for r in answers:
                if json.dumps(to_jsonable(r.solution), sort_keys=True) != json.dumps(contract["solution"], sort_keys=True):
                    return f"returned {r.solution!r}, the contract says {contract['solution']!r}"[:300]
                if r.passport is not None and mode not in str(r.passport.executed_mode):
                    return f"claims mode {mode} but executed {r.passport.executed_mode}"

        def keeps(name, circuit):
            out, _ = PassManager([self.passes[name]]).run(circuit)
            return None if same_circuit(circuit, out) else "changed the meaning of the circuit"

        for name in [*info["functions"], *info["passes"]]:
            contract = contracts.get(name)
            wanted = {"inputs", "solution"} if name in info["functions"] else {"supports"}
            if not isinstance(contract, dict) or set(contract) != wanted:
                check(name, "contract", lambda: f"the manifest needs a contract with {' and '.join(sorted(wanted))}")
            elif name in info["functions"]:
                for mode in self.registry.describe(name)["modes"]:
                    check(name, f"mode {mode}", lambda: function(name, contract, mode))
            else:
                claims = contract["supports"]
                if not isinstance(claims, list) or not claims:
                    check(name, "contract", lambda: "supports must be a list with at least one construct")
                    continue
                for claim in claims:
                    check(name, f"supports {claim}", lambda: keeps(name, CONSTRUCTS[claim]()) if claim in CONSTRUCTS else "no such construct")
                check(name, "random circuits", lambda: next((x for x in (keeps(name, _random_circuit(k)) for k in range(20)) if x), None))
        report = {"id": plugin_id, "version": info["version"], "digest": info["digest"], "conforms": all(c["ok"] for c in checks), "checks": checks}
        self._record("conformance", plugin_id, info["digest"], "ok" if report["conforms"] else "failed")
        return report

    # ---- log
    def _record(self, action, plugin_id, digest, result, who="") -> None:
        entry = {"n": len(self.log), "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "action": action, "id": plugin_id, "digest": digest, "result": result,
                 "by": who, "previous": self.log[-1]["hash"] if self.log else ""}
        entry["hash"] = self._chain(entry)
        self.log.append(entry)

    def _chain(self, entry) -> str:
        return hmac.new(self._key, json.dumps({k: v for k, v in entry.items() if k != "hash"}, sort_keys=True).encode(), hashlib.sha256).hexdigest()

    def replay(self, log=None) -> dict:
        """Check a log against the key and rebuild from it which plugins were approved and loaded.

        A cut-off end cannot be noticed from the log alone; keep the last hash somewhere else to detect that.
        """
        previous, approved, loaded = "", {}, {}
        for n, e in enumerate(self.log if log is None else log):
            if e.get("n") != n or e.get("previous") != previous or not hmac.compare_digest(self._chain(e), str(e.get("hash"))):
                raise SecurityError(f"plugin log entry {n} was changed, removed or reordered")
            previous = e["hash"]
            if e["result"] == "ok":
                if e["action"] == "approve":
                    approved[e["id"]] = e["digest"]
                elif e["action"] == "revoke":
                    approved.pop(e["id"], None)
                elif e["action"] == "load":
                    loaded[e["id"]] = e["digest"]
        return {"approved": approved, "loaded": loaded, "entries": n + 1 if previous else 0, "last_hash": previous}


__all__ = ["GROUP", "SCHEMA", "API_VERSION", "distribution_digest", "PluginManager"]
