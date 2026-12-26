"""Write a CycloneDX SBOM for the installed sansqrit package and print artifact checksums.

    python tools/release_inventory.py sbom.json dist/*.whl dist/*.tar.gz > SHA256SUMS.txt
    python tools/release_inventory.py --scan FILE_LIST

The SBOM lists every required package in the current environment, not optional extras. It is not a
vulnerability scan. ``--scan`` reads file names (from ``git ls-files``) and fails on credentials or build output.
"""
import hashlib
import json
import sys
from pathlib import Path

from sansqrit.supply_chain_a21 import scan_tree, transitive_sbom


def main(argv):
    if argv[:1] == ["--scan"]:
        files = Path(argv[1]).read_text(encoding="utf-8").splitlines()
        report = scan_tree(".", [f for f in files if f])
        print(json.dumps(report, indent=2))
        return 0 if report["clean"] else 1
    Path(argv[0]).write_text(json.dumps(transitive_sbom("sansqrit"), indent=2) + "\n", encoding="utf-8")
    for p in map(Path, argv[1:]):
        print(hashlib.sha256(p.read_bytes()).hexdigest(), p.name)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
