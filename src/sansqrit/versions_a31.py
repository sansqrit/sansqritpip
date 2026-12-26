"""Optional packages: what each extra needs, what is installed, and which versions were tested.

    for row in version_table(): print(row["extra"], row["package"], row["installed"], row["state"])
    need("qiskit")                 # returns nothing, or raises an error with the command that installs it

``data/tested_versions.json`` lists for each group an old and a new set of versions. CI installs both and runs the tests of the group;
``tools/tested_versions.py`` is the bridge between that file and CI. "Tested" here means exactly these versions, nothing in between.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from importlib import metadata, resources
from typing import Any

from .errors import FeatureNotAvailableError, ValidationError

ENDS = ("oldest", "newest")
_NEED = re.compile(r"\s*([A-Za-z0-9][A-Za-z0-9._-]*)\s*(?:\[[^\]]*\])?\s*\(?([^;)]*)\)?\s*(?:;\s*(.*))?")


@lru_cache(maxsize=1)
def tested_versions() -> dict[str, Any]:
    """The file with the tested versions, checked for its form."""
    data = json.loads(resources.files("sansqrit").joinpath("data/tested_versions.json").read_text(encoding="utf-8"))
    if data.get("schema") != "sansqrit.tested-versions/1":
        raise ValidationError("the list of tested versions has an unknown form")
    for name, group in data["groups"].items():
        if any(not re.fullmatch(r"[A-Za-z0-9._-]+==[0-9][A-Za-z0-9.]*", x) for end in ENDS for x in group[end]["packages"]):
            raise ValidationError(f"{name}: every tested package needs one exact version")
    return data


def _plain(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _numbers(version: str) -> tuple[int, ...]:
    m = re.match(r"\d+(?:\.\d+)*", version)
    parts = [int(x) for x in m[0].split(".")] if m else [0]
    while len(parts) > 1 and parts[-1] == 0:
        parts.pop()
    return tuple(parts)


def _fits(version: str, limits: str) -> bool:
    v = _numbers(version)
    for limit in filter(None, (x.strip() for x in limits.split(","))):
        op, want = re.match(r"(>=|<=|==|!=|~=|<|>)?\s*(.*)", limit).groups()  # type: ignore[union-attr]
        w = _numbers(want)
        if not {">=": v >= w, "<=": v <= w, "<": v < w, ">": v > w, "!=": v != w, "~=": v >= w and v[:max(1, len(w) - 1)] == w[:max(1, len(w) - 1)]}.get(op or "==", v == w):
            return False
    return True


def installed_version(package: str) -> str | None:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None


def _requirements() -> list[tuple[str, str, str]]:
    """(extra, package, limits) as declared by the installed Sansqrit."""
    out = []
    for text in metadata.requires("sansqrit") or []:
        m = _NEED.fullmatch(text)
        extra = re.search(r"extra\s*==\s*['\"]([^'\"]+)", (m[3] or "") if m else "")
        if m and extra:
            out.append((extra[1], m[1], m[2].strip()))
    return out


def version_table(extras: Any = None) -> list[dict[str, Any]]:
    """One row for each package of each extra. ``state`` is missing, does not fit, tested, or not tested with this version."""
    tested: dict[str, set[str]] = {}
    for group in tested_versions()["groups"].values():
        for end in ENDS:
            for x in group[end]["packages"]:
                name, version = x.split("==")
                tested.setdefault(_plain(name), set()).add(version)
    rows = _requirements()
    known = {e for e, _, _ in rows}
    wanted = known if extras is None else {extras} if isinstance(extras, str) else set(extras)
    if wanted - known:
        raise ValidationError(f"unknown extras {sorted(wanted - known)}; there are {', '.join(sorted(known))}")
    out = []
    for extra, package, limits in rows:
        if extra in wanted:
            have, versions = installed_version(package), sorted(tested.get(_plain(package), ()), key=_numbers)
            state = "missing" if have is None else "does not fit" if not _fits(have, limits) else "tested" if have in versions else "not tested with this version"
            out.append({"extra": extra, "package": package, "limits": limits, "installed": have, "state": state, "tested": versions, "install": f"pip install 'sansqrit[{extra}]'"})
    return out


def need(extra: str) -> None:
    """Raise an error with the install command unless every package of the extra is there in a version that fits."""
    rows = version_table(extra)
    wrong = [r for r in rows if r["state"] in {"missing", "does not fit"}]
    if wrong:
        what = "; ".join(f"{r['package']} is missing" if r["installed"] is None else f"{r['package']} {r['installed']} does not fit {r['limits']}" for r in wrong)
        raise FeatureNotAvailableError(f"{what}. Install with: {wrong[0]['install']}", details={"extra": extra, "packages": [r["package"] for r in wrong]})


__all__ = ["tested_versions", "installed_version", "version_table", "need"]
