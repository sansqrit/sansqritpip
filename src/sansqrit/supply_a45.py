"""Release review: dependencies, data files and what the wheel redistributes (V2-176, COM-036).

    review = release_review()                       # SBOM of the installed package, licences, data sources
    review_wheel("dist/sansqrit-....whl")            # every file is ours or declared third-party data with its notice
    python -m sansqrit.supply_a45 review out.json    # exit code 1 when something is not admitted

This reads what packages and files declare. It is not legal advice and asks no vulnerability database.
"""
from __future__ import annotations

import fnmatch
import json
import sys
import zipfile
from importlib import metadata
from pathlib import Path
from typing import Any, Iterable

from .errors import ValidationError, VerificationError
from .sbom_a42 import PERMISSIVE, build_sbom, license_report

__all__ = ["data_inventory", "release_review", "review_wheel"]

_PACKAGE = Path(__file__).parent


def _sources() -> list[dict[str, Any]]:
    return json.loads((_PACKAGE / "data" / "SOURCES.json").read_text(encoding="utf-8"))["files"]


def _entry(name: str, sources) -> dict[str, Any] | None:
    return next((s for s in sources if fnmatch.fnmatchcase(name, s["pattern"])), None)


def data_inventory(root: str | Path | None = None) -> dict[str, Any]:
    """Every data file of the package with its declared source and licence; ``undeclared`` must be empty."""
    root, sources = _PACKAGE if root is None else Path(root), _sources()
    files, undeclared = [], []
    for folder in ("data", "catalog"):
        for path in sorted((root / folder).rglob("*")):
            if not path.is_file() or path.suffix in (".py", ".pyc"):
                continue
            name = path.relative_to(root).as_posix()
            entry = _entry(name, sources)
            if entry is None:
                undeclared.append(name)
            else:
                files.append({"name": name, "source": entry["source"], "license": entry["license"], "bytes": path.stat().st_size})
    return {"files": files, "undeclared": undeclared}


# What a licence file must say for a generic name such as "BSD License" to be read as one precise licence.
_TEXTS = (("BSD-3-Clause", ("Redistribution and use in source and binary forms", "Neither the name")),
          ("BSD-2-Clause", ("Redistribution and use in source and binary forms",)),
          ("MIT", ("Permission is hereby granted, free of charge",)),
          ("Apache-2.0", ("Apache License", "Version 2.0, January 2004")))


def _read_licence(name: str) -> tuple[str, str] | None:
    """For a package whose metadata only says "BSD License" or similar: what its own licence file says, and which file."""
    dist = metadata.distribution(name)
    for item in dist.files or []:
        if item.name.upper().startswith(("LICENSE", "LICENCE", "COPYING")):
            try:
                text = " ".join(item.locate().read_text(encoding="utf-8", errors="replace").split())
            except OSError:
                continue
            for licence, needed in _TEXTS:
                if all(part in text[:3000] for part in needed):  # the first licence of the file is the package's own
                    return licence, str(item)
    return None


def release_review(root: str = "sansqrit", *, extras: Iterable[str] = (), allowed: Iterable[str] = PERMISSIVE) -> dict[str, Any]:
    """The bill of materials of what is installed with the package, judged by the licence rule, plus its data files."""
    bom = build_sbom(root, extras=extras)
    bom["components"] = [c for c in bom["components"] if c["name"].lower() != root.lower()]
    read = []
    for c in bom["components"]:
        if c["licenses"][0]["expression"] in ("BSD License", "MIT License", "Apache Software License"):
            found = _read_licence(c["name"])
            if found:
                c["licenses"] = [{"expression": found[0]}]
                read.append({"name": c["name"], "license": found[0], "file": found[1]})
    data = data_inventory()
    report = license_report(bom, allowed=allowed, datasets=data["files"])
    report["undeclared_data"] = data["undeclared"]
    report["passes"] = report["passes"] and not data["undeclared"]
    return {"root": root, "extras": sorted(extras), "components": [c["purl"] for c in bom["components"]], "data_files": len(data["files"]),
            "read_from_licence_files": read,
            "report": report}


def review_wheel(path: str | Path) -> dict[str, Any]:
    """Every member of the wheel is under ``sansqrit/`` or its metadata, is not a binary, and data is declared."""
    sources = _sources()
    problems: list[str] = []
    third_party: list[str] = []
    with zipfile.ZipFile(path) as wheel:
        names = [n for n in wheel.namelist() if not n.endswith("/")]
        if not names:
            raise ValidationError("the wheel is empty")
        for name in names:
            top = name.split("/")[0]
            if top.startswith("sansqrit-") and top.endswith(".dist-info"):
                continue
            if top != "sansqrit" or ".." in name.split("/"):
                problems.append(f"{name}: not part of this package")
                continue
            inside = name[len("sansqrit/"):]
            if inside.endswith((".so", ".pyd", ".dll", ".exe", ".dylib")):
                problems.append(f"{name}: a compiled binary")
            if inside.startswith(("data/", "catalog/")) and not inside.endswith(".py"):
                entry = _entry(inside, sources)
                if entry is None:
                    problems.append(f"{name}: no declared source and licence")
                elif entry.get("third_party"):
                    text = wheel.read(name).decode("utf-8", "replace")
                    if entry["notice"] not in text:
                        problems.append(f"{name}: the licence notice of {entry['source']} is missing")
                    third_party.append(inside)
    if not any(n.endswith(("/LICENSE", ".dist-info/licenses/LICENSE")) for n in names):
        problems.append("the wheel carries no LICENSE file")
    return {"files": len(names), "third_party_data": third_party, "problems": problems, "passes": not problems}


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) >= 1 and argv[0] == "review":
        review = release_review()
        text = json.dumps(review, indent=1, sort_keys=True)
        if len(argv) == 2:
            Path(argv[1]).write_text(text, encoding="utf-8")
        else:
            print(text)
        return 0 if review["report"]["passes"] else 1
    if len(argv) == 2 and argv[0] == "wheel":
        result = review_wheel(argv[1])
        print(json.dumps(result, indent=1))
        if not result["passes"]:
            raise VerificationError("; ".join(result["problems"][:5]))
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
