"""Software bill of materials with transitive dependencies, a license rule, and a replayable audit (roadmap GL-084).

    bom = build_sbom("sansqrit")                       # CycloneDX 1.5
    report = license_report(bom)                       # allowed, excluded and unknown
    audit_sbom(bom)                                    # raises VerificationError if the installed files or the list changed

The list comes from the metadata of the packages installed here: what they declare, not what a lawyer would find. A package
with no or an unrecognised license is "unknown" and is not treated as allowed. The digests show that something changed; they
are not signatures, and no vulnerability database is asked.
"""
from __future__ import annotations

import hashlib
import json
import re
from importlib import metadata
from typing import Any, Iterable, Mapping

from .errors import ResourceLimitExceeded, ValidationError, VerificationError

__all__ = ["audit_sbom", "build_sbom", "license_report"]

PERMISSIVE = ("MIT", "MIT-0", "BSD-2-Clause", "BSD-3-Clause", "0BSD", "Apache-2.0", "ISC", "PSF-2.0", "Zlib", "Unlicense", "CC0-1.0")
_ALIASES = {"mit license": "MIT", "mit": "MIT", "apache software license": "Apache-2.0", "apache 2.0": "Apache-2.0", "apache-2.0": "Apache-2.0",
            "apache license 2.0": "Apache-2.0", "apache license, version 2.0": "Apache-2.0", "bsd-3-clause": "BSD-3-Clause", "bsd 3-clause": "BSD-3-Clause",
            "3-clause bsd license": "BSD-3-Clause", "bsd-2-clause": "BSD-2-Clause", "isc license (iscl)": "ISC", "isc": "ISC",
            "python software foundation license": "PSF-2.0", "psf-2.0": "PSF-2.0"}


def _name(text: str) -> str:
    return re.sub(r"[-_.]+", "-", text).lower()


def _licenses(dist) -> str:
    m = dist.metadata
    declared = (m.get("License-Expression") or "").strip()
    if declared:
        return declared
    text = (m.get("License") or "").strip()
    if text.lower() in _ALIASES:
        return _ALIASES[text.lower()]
    names = [c.split("::")[-1].strip() for c in m.get_all("Classifier", []) if c.startswith("License ::")]
    found = [_ALIASES.get(n.lower(), n) for n in names if n != "OSI Approved"]
    if found:
        return " AND ".join(sorted(set(found)))
    return text.splitlines()[0][:80] if text else "UNKNOWN"


def _component(dist) -> dict[str, Any]:
    files = sorted((str(f), f.hash.value if f.hash else "") for f in (dist.files or []) if str(f).endswith((".py", ".pyd", ".so", ".json")))
    changed = []
    for f in dist.files or []:
        if f.hash and str(f).endswith((".py", ".pyd", ".so")):
            try:
                raw = f.locate().read_bytes()
            except OSError:
                changed.append(str(f))
                continue
            import base64
            if base64.urlsafe_b64encode(hashlib.new(f.hash.mode, raw).digest()).decode().rstrip("=") != f.hash.value:
                changed.append(str(f))
    name = dist.metadata["Name"]
    return {"type": "library", "name": name, "version": dist.version, "purl": f"pkg:pypi/{_name(name)}@{dist.version}",
            "licenses": [{"expression": _licenses(dist)}], "hashes": [{"alg": "SHA-256", "content": hashlib.sha256(json.dumps(files).encode()).hexdigest()}],
            "properties": [{"name": "sansqrit:changed-files", "value": str(len(changed))}]}


def _digest(components, dependencies) -> str:
    return hashlib.sha256(json.dumps([components, dependencies], sort_keys=True).encode()).hexdigest()


def build_sbom(root: str = "sansqrit", *, extras: Iterable[str] = (), max_components: int = 500) -> dict[str, Any]:
    """The package and everything it needs, and what that needs. Requirements that do not apply to this computer are left out."""
    try:
        from packaging.requirements import Requirement
    except ImportError:
        raise ValidationError("this needs the package 'packaging'") from None
    queue, seen, edges, components, missing = [(root, frozenset(extras))], {}, {}, [], []
    while queue:
        name, wanted = queue.pop(0)
        key = _name(name)
        if key in seen and wanted <= seen[key]:
            continue
        first = key not in seen
        seen[key] = seen.get(key, frozenset()) | wanted
        try:
            dist = metadata.distribution(name)
        except metadata.PackageNotFoundError:
            if key == _name(root):
                raise ValidationError(f"the package {root} is not installed") from None
            missing.append(key)
            continue
        if first:
            components.append(_component(dist))
        if len(components) > max_components:
            raise ResourceLimitExceeded(f"more than {max_components} packages")
        for line in dist.requires or []:
            need = Requirement(line)
            if need.marker and not any(need.marker.evaluate({"extra": e}) for e in (seen[key] or {""})):
                continue
            edges.setdefault(key, set()).add(_name(need.name))
            queue.append((need.name, frozenset(need.extras)))
    components.sort(key=lambda c: c["purl"])
    dependencies = [{"ref": k, "dependsOn": sorted(v)} for k, v in sorted(edges.items())]
    return {"bomFormat": "CycloneDX", "specVersion": "1.5", "version": 1, "metadata": {"component": {"type": "library", "name": root}},
            "components": components, "dependencies": dependencies,
            "properties": [{"name": "sansqrit:digest", "value": _digest(components, dependencies)}, {"name": "sansqrit:not-installed", "value": ",".join(sorted(set(missing)))},
                           {"name": "sansqrit:extras", "value": ",".join(sorted(extras))}]}


def _property(bom: Mapping[str, Any], name: str) -> str:
    return next((p["value"] for p in bom.get("properties", []) if p["name"] == name), "")


def license_report(bom: Mapping[str, Any], *, allowed: Iterable[str] = PERMISSIVE, datasets: Iterable[Mapping[str, Any]] = ()) -> dict[str, Any]:
    """Which packages and datasets the rule admits. ``OR`` needs one admitted side, ``AND`` needs both."""
    allowed = set(allowed)
    out: dict[str, Any] = {"allowed": [], "excluded": [], "unknown": []}

    def judge(expression: str) -> str:
        parts = [p.strip(" ()") for p in re.split(r"\s+OR\s+", expression)]
        sides = [[x.strip(" ()") for x in re.split(r"\s+AND\s+", p)] for p in parts]
        if any(all(x in allowed for x in side) for side in sides):
            return "allowed"
        known = set(allowed) | {"GPL-2.0-only", "GPL-3.0-only", "GPL-3.0-or-later", "AGPL-3.0-only", "AGPL-3.0-or-later", "LGPL-3.0-only", "MPL-2.0", "CC-BY-NC-4.0"}
        return "excluded" if all(x in known for side in sides for x in side) else "unknown"

    for c in bom.get("components", []):
        expression = c.get("licenses", [{}])[0].get("expression", "UNKNOWN")
        out[judge(expression)].append({"name": c["name"], "version": c["version"], "license": expression})
    for d in datasets:
        name, source, license_ = str(d.get("name", "")), str(d.get("source", "")), str(d.get("license", ""))
        if not name:
            raise ValidationError("a dataset has a name, a source and a license")
        out[judge(license_) if source and license_ else "unknown"].append({"name": name, "version": "", "license": license_ or "UNKNOWN", "source": source})
    out["passes"] = not out["excluded"] and not out["unknown"]
    return out


def audit_sbom(bom: Mapping[str, Any]) -> dict[str, Any]:
    """Build the list again here and compare: the digest of the file, the versions, the files and the dependencies."""
    if not isinstance(bom, Mapping) or bom.get("bomFormat") != "CycloneDX":
        raise ValidationError("this is not a CycloneDX list")
    components, dependencies = bom.get("components"), bom.get("dependencies")
    if not isinstance(components, list) or _digest(components, dependencies) != _property(bom, "sansqrit:digest"):
        raise VerificationError("the list was changed after it was made")
    fresh = build_sbom(bom["metadata"]["component"]["name"], extras=[e for e in _property(bom, "sansqrit:extras").split(",") if e])
    old = {c["name"]: c for c in components}
    new = {c["name"]: c for c in fresh["components"]}
    differences = [f"{n}: not installed now" for n in old.keys() - new.keys()] + [f"{n}: new since the list" for n in new.keys() - old.keys()]
    for n in old.keys() & new.keys():
        for field in ("version", "hashes", "licenses", "properties"):
            if old[n].get(field) != new[n].get(field):
                differences.append(f"{n}: {field} differs")
    if dependencies != fresh["dependencies"]:
        differences.append("the dependency graph differs")
    if differences:
        raise VerificationError("; ".join(sorted(differences)[:20]))
    return {"matches": True, "components": len(components)}
