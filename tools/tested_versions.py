"""Use the list of tested versions in CI and on your own computer.

    python tools/tested_versions.py packages qiskit oldest     # arguments for pip
    python tools/tested_versions.py tests qiskit               # test files of the group
    python tools/tested_versions.py check qiskit oldest        # fail unless exactly these versions are installed
"""
import argparse
import json
import sys
from importlib import metadata
from pathlib import Path

FILE = Path(__file__).resolve().parents[1] / "src/sansqrit/data/tested_versions.json"


def main(argv=None) -> int:
    groups = json.loads(FILE.read_text(encoding="utf-8"))["groups"]
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["packages", "tests", "check"])
    p.add_argument("group", choices=sorted(groups))
    p.add_argument("end", nargs="?", choices=["oldest", "newest"])
    a = p.parse_args(argv)
    g = groups[a.group]
    if a.what == "tests":
        print(" ".join(g["tests"]))
        return 0
    if a.end is None:
        p.error("name oldest or newest")
    if a.what == "packages":
        print(" ".join(g[a.end]["packages"]))
        return 0
    wrong = []
    for x in g[a.end]["packages"]:
        name, version = x.split("==")
        try:
            have = metadata.version(name)
        except metadata.PackageNotFoundError:
            have = "nothing"
        print(f"{name}: {have}")
        if have != version:
            wrong.append(f"{name} {version} is wanted, {have} is installed")
    print("\n".join(wrong), file=sys.stderr)
    return 1 if wrong else 0


if __name__ == "__main__":
    raise SystemExit(main())
