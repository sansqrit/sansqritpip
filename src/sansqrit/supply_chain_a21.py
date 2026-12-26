"""Transitive SBOM with licence exceptions, and a repository scan for secrets and build artifacts."""
from __future__ import annotations

import importlib.metadata as md
import re
from pathlib import Path
from typing import Any, Iterable

from .errors import FeatureNotAvailableError, ResourceLimitExceeded, ValidationError

PERMISSIVE = ("MIT", "BSD", "APACHE", "ISC", "PSF", "PYTHON SOFTWARE FOUNDATION", "ZLIB", "0BSD", "CC0", "UNLICENSE", "BSL-1.0")
_REVIEW = re.compile(r"\b(A?GPL|LGPL|SSPL|EUPL|CC-BY-NC|PROPRIETARY|COMMERCIAL)", re.I)


def _name(s: str) -> str:
    return re.sub(r"[-_.]+", "-", s).lower()


def _license(meta) -> str | None:
    text = meta.get("License-Expression")
    if text:
        return text
    classifiers = [c.split(" :: ")[-1] for c in meta.get_all("Classifier", []) if c.startswith("License ::")]
    if classifiers:
        return "; ".join(classifiers)
    text = (meta.get("License") or "").strip()
    return text.splitlines()[0][:200] if text else None


def transitive_sbom(root: str = "sansqrit", *, extras: Iterable[str] = (), max_packages: int = 500) -> dict[str, Any]:
    """CycloneDX 1.5 SBOM of ``root`` and everything it requires in this environment.

    ``exceptions`` lists what a person must look at: missing packages, unknown licences and licences
    that are not clearly permissive. It is an inventory, not a vulnerability scan or legal advice.
    """
    try:
        from packaging.requirements import Requirement
    except ImportError as exc:
        raise FeatureNotAvailableError("SBOM generation needs 'packaging' (pip install packaging)") from exc
    components: dict[str, dict] = {}
    edges: dict[str, set[str]] = {}
    exceptions: list[dict[str, str]] = []
    walked: dict[str, set[str]] = {}
    todo = [(_name(root), frozenset(extras))]
    while todo:
        name, wanted = todo.pop()
        new = (set(wanted) | {""}) - walked.get(name, set())
        if not new:
            continue
        walked.setdefault(name, set()).update(new)
        if len(walked) > max_packages:
            raise ResourceLimitExceeded("SBOM package budget")
        try:
            dist = md.distribution(name)
        except md.PackageNotFoundError:
            exceptions.append({"package": name, "reason": "required but not installed"})
            continue
        if name not in components:
            lic = _license(dist.metadata)
            components[name] = {"type": "library", "bom-ref": f"pkg:pypi/{name}@{dist.version}", "name": name, "version": dist.version,
                                "purl": f"pkg:pypi/{name}@{dist.version}", **({"licenses": [{"license": {"name": lic}}]} if lic else {})}
            if not lic:
                exceptions.append({"package": name, "reason": "no licence metadata"})
            elif _REVIEW.search(lic) or not any(p in lic.upper() for p in PERMISSIVE):
                exceptions.append({"package": name, "reason": f"licence needs review: {lic}"})
        for text in dist.requires or []:
            req = Requirement(text)
            if req.marker is None or any(req.marker.evaluate({"extra": e}) for e in new):
                edges.setdefault(name, set()).add(_name(req.name))
                todo.append((_name(req.name), frozenset(req.extras)))
    if _name(root) not in components:
        raise ValidationError(f"{root} is not installed")
    ref = {n: c["bom-ref"] for n, c in components.items()}
    main = components.pop(_name(root))
    return {"bomFormat": "CycloneDX", "specVersion": "1.5", "version": 1, "metadata": {"component": main},
            "components": [components[n] for n in sorted(components)],
            "dependencies": [{"ref": ref[n], "dependsOn": sorted(ref[d] for d in edges.get(n, ()) if d in ref)} for n in sorted(ref)],
            "exceptions": sorted(exceptions, key=lambda e: (e["package"], e["reason"]))}


_SECRETS = {
    "AWS access key": re.compile(rb"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    "GitHub token": re.compile(rb"\b(?:gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{60,})\b"),
    "PyPI token": re.compile(rb"\bpypi-AgE[A-Za-z0-9_-]{50,}"),
    "private key": re.compile(rb"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----"),
    "Slack token": re.compile(rb"\bxox[abprs]-[A-Za-z0-9-]{20,}"),
    "API secret": re.compile(rb"\bsk-[A-Za-z0-9_-]{32,}"),
}
_ARTIFACT_DIRS = {"__pycache__", ".pytest_cache", ".hypothesis", ".ipynb_checkpoints", "dist", "build", ".venv", "venv"}
_ARTIFACT_SUFFIXES = (".pyc", ".pyd", ".so", ".whl", ".tar.gz", ".db", ".sqlite", ".sqlite3", ".bak", ".zip")


def scan_tree(root: str | Path, files: Iterable[str] | None = None, *, max_bytes: int = 5 << 20) -> dict[str, Any]:
    """Check files for credentials, build or cache artifacts and oversized files.

    Pass the output of ``git ls-files`` as ``files`` to check exactly what is committed. Secret values
    are never included in the report.
    """
    root = Path(root).resolve(strict=True)
    paths = [root / f for f in files] if files is not None else [p for p in root.rglob("*") if p.is_file() and ".git" not in p.relative_to(root).parts]
    findings = []
    for p in sorted(paths):
        rel = p.relative_to(root)
        if set(rel.parts[:-1]) & _ARTIFACT_DIRS or any(x.endswith(".egg-info") for x in rel.parts) or p.name.endswith(_ARTIFACT_SUFFIXES):
            findings.append({"file": rel.as_posix(), "problem": "build or cache artifact"})
            continue
        size = p.stat().st_size
        if size > max_bytes:
            findings.append({"file": rel.as_posix(), "problem": f"file is {size:,} bytes"})
            continue
        data = p.read_bytes()
        findings += [{"file": rel.as_posix(), "problem": f"possible {label}"} for label, pat in _SECRETS.items() if pat.search(data)]
    return {"files": len(paths), "clean": not findings, "findings": findings,
            "scope": "pattern scan; a clean result does not prove that no secret is present"}


__all__ = ["transitive_sbom", "scan_tree"]
